#!/usr/bin/env python3
"""Greedy n-gram speculative decoding checks (--spec).

Covers:
  * CLI greedy text with spec on equals spec off (exact on CPU and on CUDA for
    copy-heavy prompts; near-tie tolerance on CUDA prose),
  * verification near the context boundary (falls back to single-token decode),
  * bench speedup on repetitive/copy-heavy prompts (bench -p ... --spec 8),
  * serve with --spec: text equals CLI, and the server prefix cache still works
    after a speculative request.
Usage: python tests/spec_decode.py
"""
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
LL = ROOT.parent / "work" / "runtime" / "unsloth_b13656"
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"

PROMPTS = {
    "code": "def add(a, b):\n    return a + b\n\ndef add(a, b):\n    return a + b\n\ndef add(a, b):\n    return",
    "numbers": "1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5,",
    "prose": "The capital of France is",
}


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + str(LL) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML)
    return e


def nyala(args, timeout=240):
    cmd = [str(NYALA), "--ggml-dir", str(GGML)] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def gen_text(dev, prompt, n, extra, ctx=1024):
    rc, out, err = nyala(["--device", dev, "-t", "6", "-c", str(ctx), "generate", "-m", str(QWEN), "-p", prompt, "-n", str(n), "--temp", "0"] + extra)
    spec = next((l for l in err.splitlines() if l.startswith("[spec]")), "")
    # The CLI appends exactly one newline after the generated text; keep any
    # newlines that are part of the generated text itself.
    if out.endswith("\n"):
        out = out[:-1]
    if out.endswith("\r"):
        out = out[:-1]
    return rc, out, err, spec


def bench(dev, prompt, n, spec):
    rc, out, err = nyala(["--device", dev, "-t", "6", "-c", "1024", "bench", "-m", str(QWEN), "-p", prompt, "-n", str(n),
                          "--temp", "0", "--spec", str(spec), "--json"])
    for l in out.splitlines():
        if l.startswith("{"):
            return json.loads(l)
    return None


def prefix_len(a, b):
    i = 0
    while i < len(a) and i < len(b) and a[i] == b[i]:
        i += 1
    return i


def main():
    ok = True
    # 1) CLI text equality on CPU (exact, including ctx boundary)
    for name in ("code", "numbers", "prose"):
        rc0, base, _, _ = gen_text("cpu", PROMPTS[name], 64, [])
        for spec_args in (["--spec", "8"], ["--spec", "4", "--spec-min-match", "2"]):
            rc1, got, err, sp = gen_text("cpu", PROMPTS[name], 64, spec_args)
            exact = rc1 == 0 and got == base
            pl = prefix_len(got, base)
            has_stats = "drafts=" in sp and "accepted=" in sp
            # Copy-heavy prompts must match exactly. Prose can hit a near tie
            # because the verify batch has a different shape (tiny rounding).
            good = has_stats and (exact if name != "prose" else (rc1 == 0 and pl >= 32))
            print(f"{'PASS' if good else 'FAIL'} cpu {name} {' '.join(spec_args)}: exact={exact} prefix_chars={pl} {sp}")
            ok &= good
    # context boundary: prompt + n close to ctx; near the end verify batch no longer fits
    rc0, base, _, _ = gen_text("cpu", PROMPTS["code"], 200, [], ctx=256)
    rc1, got, err, sp = gen_text("cpu", PROMPTS["code"], 200, ["--spec", "8"], ctx=256)
    b_ok = rc1 == 0 and got == base and "context full" not in err
    print(f"{'PASS' if b_ok else 'FAIL'} cpu context-boundary c=256 n=200: exact={got == base} rc={rc1} {sp}")
    ok &= b_ok

    # 2) CUDA: exact for copy-heavy prompts, near-tie tolerance for prose
    for name in ("code", "numbers"):
        rc0, base, _, _ = gen_text("cuda", PROMPTS[name], 64, [])
        rc1, got, err, sp = gen_text("cuda", PROMPTS[name], 64, ["--spec", "8"])
        same = rc1 == 0 and got == base
        print(f"{'PASS' if same else 'FAIL'} cuda {name} --spec 8: exact={same} {sp}")
        ok &= same
    rc0, base, _, _ = gen_text("cuda", PROMPTS["prose"], 64, [])
    rc1, got, err, sp = gen_text("cuda", PROMPTS["prose"], 64, ["--spec", "8"])
    pl = prefix_len(got, base)
    prose_ok = rc1 == 0 and pl >= 32
    print(f"{'PASS' if prose_ok else 'FAIL'} cuda prose --spec 8: prefix_chars={pl} (near-tie allowed) {sp}")
    ok &= prose_ok

    # 3) Bench speedup on a copy-heavy prompt (numbers) on CPU and CUDA
    for dev, need in (("cpu", 1.25), ("cuda", 1.25)):
        a = bench(dev, PROMPTS["numbers"], 96, 0)
        b = bench(dev, PROMPTS["numbers"], 96, 8)
        if not a or not b:
            print(f"FAIL bench {dev}: no JSON"); ok = False; continue
        ratio = b["decode_tps"] / a["decode_tps"]
        good = ratio >= need and b["spec_accepted"] > 0 and b["gen_tokens"] == 96
        print(f"{'PASS' if good else 'FAIL'} bench {dev} numbers: tg {a['decode_tps']:.1f} -> {b['decode_tps']:.1f} ({ratio:.2f}x) "
              f"drafts={b['spec_drafts']} accepted={b['spec_accepted']} steps={b['spec_steps']}")
        ok &= good

    # 4) Serve with --spec 8 on CPU: outputs equal CLI baseline, prefix cache still works
    rc_base, base, _, _ = gen_text("cpu", PROMPTS["code"], 64, [])
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    logpath = ROOT / "logs" / "spec_serve.log"
    log = open(logpath, "w")
    proc = subprocess.Popen([str(NYALA), "--ggml-dir", str(GGML), "--device", "cpu", "-t", "6", "-c", "1024", "--spec", "8", "serve",
                             "-m", str(QWEN), "--port", str(port)], env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(200):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True; break
            except Exception:
                if proc.poll() is not None: break
                time.sleep(0.25)
        if not ready:
            print("FAIL serve spec: server did not start"); ok = False
        else:
            texts = []
            cached = []
            for _ in range(2):
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
                                             data=json.dumps({"prompt": PROMPTS["code"], "max_tokens": 64, "temperature": 0.0, "seed": 1}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    j = json.loads(r.read().decode())
                texts.append(j["choices"][0]["text"])
                cached.append(j["usage"]["prompt_tokens_details"]["cached_tokens"])
            s_ok = rc_base == 0 and texts[0] == base and texts[1] == base and cached[0] == 0 and cached[1] > 0
            print(f"{'PASS' if s_ok else 'FAIL'} serve --spec 8 + prefix cache: exact0={texts[0] == base} exact1={texts[1] == base} cached={cached}")
            ok &= s_ok
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        log.close()
    sl = logpath.read_text(errors="replace")
    sspec = sum(1 for l in sl.splitlines() if l.startswith("[spec]"))
    sok = sspec >= 1
    print(f"{'PASS' if sok else 'FAIL'} serve --spec 8 logged [spec] lines={sspec}")
    ok &= sok
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
