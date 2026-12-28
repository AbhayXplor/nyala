#!/usr/bin/env python3
"""Greedy speculative decoding checks (--spec, n-gram and --spec-model draft).

Covers:
  * CLI greedy text with spec on equals spec off (exact on CPU and on CUDA for
    copy-heavy prompts; near-tie tolerance on CUDA prose),
  * verification near the context boundary (falls back to single-token decode),
  * bench speedup on repetitive/copy-heavy prompts (bench -p ... --spec 8),
  * serve with --spec: text equals CLI, and the server prefix cache still works
    after a speculative request,
  * draft-model speculation with --spec-model (Qwen3-4B target + Qwen3-0.6B
    draft): exact text on a copy-heavy prompt, prose bench speedup, and clean
    rejection of a draft model with a different vocabulary.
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
LL = pathlib.Path(os.environ.get("NYALA_LLAMA_DIR", str(ROOT / "runtime" / "llama")))
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
QWEN_Q8 = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"
QWEN4B = ROOT / "models" / "qwen3-4b" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
LLAMA = ROOT / "models" / "llama-3.2-1b" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
DRAFT_PROSE = "Explain why the sky is blue in two sentences."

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


def gen_text(dev, prompt, n, extra, ctx=1024, model=None):
    rc, out, err = nyala(["--device", dev, "-t", "6", "-c", str(ctx), "generate", "-m", str(model or QWEN), "-p", prompt, "-n", str(n), "--temp", "0"] + extra)
    spec = next((l for l in err.splitlines() if l.startswith("[spec]") and "drafts=" in l), "")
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


def bench_model(dev, model, prompt, n, spec, draft):
    args = ["--device", dev, "-t", "6", "-c", "1024", "bench", "-m", str(model), "-p", prompt, "-n", str(n), "--temp", "0", "--spec", str(spec), "--json"]
    if draft:
        args += ["--spec-model", str(draft)]
    rc, out, err = nyala(args)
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

    # 4b) Serve without --spec: automatic greedy n-gram speculation (CPU)
    def run_serve(extra, logname, fn):
        sock = socket.socket(); sock.bind(("127.0.0.1", 0)); srv_port = sock.getsockname()[1]; sock.close()
        lp = ROOT / "logs" / logname
        lf = open(lp, "w")
        p = subprocess.Popen([str(NYALA), "--ggml-dir", str(GGML), "--device", "cpu", "-t", "6", "-c", "1024"] + extra +
                             ["serve", "-m", str(QWEN), "--port", str(srv_port)], env=env(), stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        ready = False
        try:
            for _ in range(240):
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{srv_port}/health", timeout=1) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.25)
            res = fn(f"http://127.0.0.1:{srv_port}") if ready else None
            return res, lp.read_text(errors="replace")
        finally:
            p.terminate()
            try: p.wait(timeout=10)
            except Exception: p.kill()
            lf.close()

    def auto_fn(base_url):
        with urllib.request.urlopen(base_url + "/v1/system", timeout=10) as r:
            sysj = json.loads(r.read().decode())
        def post(path, body):
            req = urllib.request.Request(base_url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            return urllib.request.urlopen(req, timeout=90)
        with post("/v1/completions", {"prompt": PROMPTS["code"], "max_tokens": 64, "temperature": 0.0, "seed": 1}) as r:
            txt = json.loads(r.read().decode())["choices"][0]["text"]
        chat = {"messages": [{"role": "user", "content": "def add(a, b):\n    return a + b\n\ndef add(a, b):\n    return"}],
                "max_tokens": 48, "temperature": 0.0, "seed": 1}
        with post("/v1/chat/completions", chat) as r:
            plain = json.loads(r.read().decode())["choices"][0]["message"].get("content", "")
        parts = []
        with post("/v1/chat/completions", dict(chat, stream=True)) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                parts.append((j["choices"][0].get("delta") or {}).get("content", ""))
        return sysj, txt, plain, "".join(parts)

    res, atxt = run_serve([], "auto_spec_serve1.log", auto_fn)
    if res:
        sysj, txt, plain_chat, stream_chat = res
        spj = sysj.get("speculation", {})
        good = spj.get("enabled") is True and spj.get("automatic") is True and spj.get("draft_tokens") == 8 and spj.get("kind") == "ngram" and \
            spj.get("min_match") == 5 and \
            rc_base == 0 and txt == base and plain_chat != "" and plain_chat == stream_chat and \
            "[serve] greedy speculation: automatic n-gram drafter, 8 draft tokens, suffix match 5" in atxt and "[spec]" in atxt
        print(f"{'PASS' if good else 'FAIL'} serve auto speculation (no --spec): exact={txt == base} chat_stream_equal={plain_chat == stream_chat} system={spj}")
        ok &= good
    else:
        print("FAIL serve auto speculation: server did not start"); ok = False

    def off_fn(base_url):
        with urllib.request.urlopen(base_url + "/v1/system", timeout=10) as r:
            sysj = json.loads(r.read().decode())
        req = urllib.request.Request(base_url + "/v1/completions", data=json.dumps({"prompt": PROMPTS["code"], "max_tokens": 64, "temperature": 0.0, "seed": 1}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as r:
            txt = json.loads(r.read().decode())["choices"][0]["text"]
        return sysj, txt

    res, otxt = run_serve(["--spec", "0"], "auto_spec_serve0.log", off_fn)
    if res:
        sysj, txt = res
        spj = sysj.get("speculation", {})
        good = spj.get("enabled") is False and spj.get("automatic") is False and spj.get("draft_tokens") == 0 and rc_base == 0 and txt == base and \
            "[serve] greedy speculation: off (--spec 0)" in otxt and "[spec]" not in otxt
        print(f"{'PASS' if good else 'FAIL'} serve --spec 0 disables speculation: exact={txt == base} system={spj}")
        ok &= good
    else:
        print("FAIL serve --spec 0: server did not start"); ok = False

    # 5) Draft-model speculation (--spec-model) on CUDA: Qwen3-4B target + Qwen3-0.6B draft
    if QWEN4B.exists():
        rc0, base, _, _ = gen_text("cuda", PROMPTS["code"], 48, [], model=QWEN4B)
        rc1, got, err, sp = gen_text("cuda", PROMPTS["code"], 48, ["--spec", "4", "--spec-model", str(QWEN)], model=QWEN4B)
        has_draft = any(l.startswith("[spec] draft model") for l in err.splitlines())
        exact = rc0 == 0 and rc1 == 0 and got == base
        good = exact and has_draft and "drafts=" in sp
        print(f"{'PASS' if good else 'FAIL'} draft-model cuda code exact={exact} draft_log={has_draft} {sp}")
        ok &= good
        dr = QWEN_Q8 if QWEN_Q8.exists() else QWEN
        a = bench_model("cuda", QWEN4B, DRAFT_PROSE, 96, 0, None)
        b = bench_model("cuda", QWEN4B, DRAFT_PROSE, 96, 2, dr)
        if a and b:
            ratio = b["decode_tps"] / a["decode_tps"]
            good = ratio >= 1.1 and b["spec_accepted"] > 0 and b["gen_tokens"] == 96
            print(f"{'PASS' if good else 'FAIL'} draft-model cuda prose bench: tg {a['decode_tps']:.1f} -> {b['decode_tps']:.1f} ({ratio:.2f}x) "
                  f"drafts={b['spec_drafts']} accepted={b['spec_accepted']} steps={b['spec_steps']}")
            ok &= good
        else:
            print("FAIL draft-model bench: no JSON"); ok = False
    if QWEN4B.exists() and LLAMA.exists():
        rc, out, err = nyala(["--device", "cuda", "-t", "6", "-c", "1024", "generate", "-m", str(QWEN4B), "-p", "Hi", "-n", "4",
                              "--temp", "0", "--spec", "4", "--spec-model", str(LLAMA)])
        bad = rc != 0 and "same vocabulary" in err
        print(f"{'PASS' if bad else 'FAIL'} draft-model wrong vocabulary rejected: rc={rc} msg={'same vocabulary' in err}")
        ok &= bad

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
