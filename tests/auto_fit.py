#!/usr/bin/env python3
"""Auto-fit planner checks: --fit picks fitting GPU plans, estimates match reality.

Runs nyala with --fit for several models/caps, checks that estimated GPU weight
and KV bytes stay inside the budget and match the engine's reported allocation,
and that a --fit run produces the same greedy text as an explicit run with the
chosen flags.
Usage: python tests/auto_fit.py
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
GRANITE = ROOT / "models" / "granite-3.1-3b-a800m" / "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf"
LLAMA = ROOT / "models" / "llama-3.2-1b" / "Llama-3.2-1B-Instruct-Q4_K_M.gguf"
QWEN2 = ROOT / "models" / "qwen2-0.5b" / "Qwen2-0.5B-Instruct-Q4_K_M.gguf"
MOE = ROOT / "models" / "qwen3-30b-a3b" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
PROMPT = "The capital of France is"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + str(LL) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML)
    return e


def nyala(args, timeout=240):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "-t", "6"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def gen(model, dev, extra, n=12):
    rc, out, err = nyala(["--device", dev] + extra + ["generate", "-m", str(model), "-p", PROMPT, "-n", str(n), "--temp", "0", "--json"])
    js = None
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                js = json.loads(line)
            except Exception:
                pass
    fit = next((l for l in err.splitlines() if l.startswith("[fit]")), "")
    return rc, js, fit, out, err


def parse_fit(line):
    m = {}
    for k in ("free", "cap", "allowed", "margin", "weights", "gpu_layers", "n_cpu_moe"):
        r = re.search(rf"\b{k}[= ](\d+)", line)
        if r:
            m[k] = int(r.group(1))
    r = re.search(r"est gpu_weights=(\d+) MiB gpu_kv=(\d+) MiB spare=(\d+) MiB", line)
    if r:
        m["est_gw"], m["est_kv"], m["spare"] = int(r.group(1)), int(r.group(2)), int(r.group(3))
    r = re.search(r"kv=(\w+)/(\w+)", line)
    if r:
        m["kv_k"], m["kv_v"] = r.group(1), r.group(2)
    r = re.search(r"ctx=(\d+)", line)
    if r:
        m["ctx"] = int(r.group(1))
    return m


def check_plan(tag, rc, js, fitline, expect):
    ok = True
    if rc != 0 or not js:
        print(f"FAIL {tag}: rc={rc} no JSON; fit={fitline}")
        return False
    p = parse_fit(fitline)
    if "est_gw" not in p or "allowed" not in p:
        print(f"FAIL {tag}: cannot parse fit line: {fitline}")
        return False
    if p["est_gw"] + p["est_kv"] > p["allowed"] + 1:
        print(f"FAIL {tag}: estimate {p['est_gw']}+{p['est_kv']} > allowed {p['allowed']}")
        ok = False
    if abs(js["gpu_weights_mib"] - p["est_gw"]) > 3.0:
        print(f"FAIL {tag}: gpu weights est {p['est_gw']} vs actual {js['gpu_weights_mib']:.1f}")
        ok = False
    if abs(js["kv_gpu_mib"] - p["est_kv"]) > 2.0:
        print(f"FAIL {tag}: gpu kv est {p['est_kv']} vs actual {js['kv_gpu_mib']:.1f}")
        ok = False
    if js["gpu_layers"] != p["gpu_layers"] or js["n_cpu_moe"] != p["n_cpu_moe"] or js["context"] != p["ctx"]:
        print(f"FAIL {tag}: plan fields differ: json layers={js['gpu_layers']} ncmoe={js['n_cpu_moe']} ctx={js['context']} vs fit {p}")
        ok = False
    for k, v in expect.items():
        if js.get(k) != v:
            print(f"FAIL {tag}: expected {k}={v}, got {js.get(k)}")
            ok = False
    print(f"{'PASS' if ok else 'FAIL'} {tag}: layers={js['gpu_layers']} ncmoe={js['n_cpu_moe']} kv={js['kv_k']}/{js['kv_v']} rot={js['kv_rot']} ctx={js['context']} "
          f"gpu={js['gpu_weights_mib']:.1f}MiB kv_gpu={js['kv_gpu_mib']:.1f}MiB (est {p['est_gw']}+{p['est_kv']}<=allowed {p['allowed']})")
    return ok


def main():
    ok = True
    # 1. Full GPU defaults
    rc, js, fit, _, _ = gen(QWEN, "cuda", ["--fit"])
    ok &= check_plan("qwen3 full fit", rc, js, fit, {"gpu_layers": 29, "n_cpu_moe": 0, "kv_k": "f16", "context": 4096})
    # 2. -c 0 grows the context into spare budget
    rc, js, fit, _, _ = gen(QWEN, "cuda", ["--fit", "-c", "0"])
    ok &= check_plan("qwen3 fit -c 0", rc, js, fit, {"gpu_layers": 29, "kv_k": "f16", "context": parse_fit(fit).get("ctx")})
    if js and js["context"] <= 4096:
        print(f"FAIL qwen3 fit -c 0: context did not grow: {js['context']}")
        ok = False
    # 3. Small cap on dense model: reduces layers and/or KV type, stays in budget
    rc, js, fit, out_fit, _ = gen(QWEN, "cuda", ["--fit", "--max-vram-mib", "800"])
    ok &= check_plan("qwen3 fit cap 800", rc, js, fit, {"kv_k": "q8_0", "context": 4096})
    if js:
        extra = ["-ngl", str(js["gpu_layers"]), "--n-cpu-moe", str(js["n_cpu_moe"]), "-c", str(js["context"]), "--kv-type", js["kv_k"]]
        rc2, js2, _, out_explicit, _ = gen(QWEN, "cuda", extra)
        same = rc2 == 0 and out_fit.splitlines()[0] == out_explicit.splitlines()[0]
        print(f"{'PASS' if same else 'FAIL'} qwen3 cap 800 explicit flags match: {extra}")
        ok &= same
    # 4. Granite full GPU
    rc, js, fit, _, _ = gen(GRANITE, "cuda", ["--fit"], n=8)
    ok &= check_plan("granite full fit", rc, js, fit, {"gpu_layers": 33, "n_cpu_moe": 0, "kv_k": "f16", "context": 4096})
    # 5. Granite small caps: keep f16 KV, offload experts; 900 needs q8_0 KV and almost all experts CPU
    rc, js, fit, out_fit, _ = gen(GRANITE, "cuda", ["--fit", "--max-vram-mib", "1200"], n=8)
    ok &= check_plan("granite fit cap 1200", rc, js, fit, {"gpu_layers": 33, "kv_k": "f16", "context": 4096})
    if js and js["n_cpu_moe"] <= 0:
        print("FAIL granite cap 1200: expected some experts on CPU, got", js["n_cpu_moe"]); ok = False
    if js:
        extra = ["-ngl", str(js["gpu_layers"]), "--n-cpu-moe", str(js["n_cpu_moe"]), "-c", str(js["context"]), "--kv-type", js["kv_k"]]
        rc2, js2, _, out_explicit, _ = gen(GRANITE, "cuda", extra, n=8)
        same = rc2 == 0 and out_fit.splitlines()[0] == out_explicit.splitlines()[0]
        print(f"{'PASS' if same else 'FAIL'} granite cap 1200 explicit flags match: {extra}")
        ok &= same
    rc, js, fit, _, _ = gen(GRANITE, "cuda", ["--fit", "--max-vram-mib", "900"], n=8)
    ok &= check_plan("granite fit cap 900", rc, js, fit, {"gpu_layers": 33, "kv_k": "q8_0", "context": 4096})
    if js and js["n_cpu_moe"] < 30:
        print("FAIL granite cap 900: expected almost all experts on CPU, got", js["n_cpu_moe"]); ok = False
    # 5b. Extra architectures: llama (tied head, rope_freqs), qwen2 (attention biases), qwen3moe (128 experts)
    if LLAMA.exists():
        rc, js, fit, _, _ = gen(LLAMA, "cuda", ["--fit"], n=8)
        ok &= check_plan("llama-3.2-1b full fit", rc, js, fit, {"gpu_layers": 17, "n_cpu_moe": 0, "kv_k": "f16", "context": 4096})
    if QWEN2.exists():
        rc, js, fit, _, _ = gen(QWEN2, "cuda", ["--fit"], n=8)
        ok &= check_plan("qwen2-0.5b full fit", rc, js, fit, {"gpu_layers": 25, "n_cpu_moe": 0, "kv_k": "f16", "context": 4096})
    if MOE.exists():
        rc, js, fit, _, _ = gen(MOE, "cuda", ["--fit", "--max-vram-mib", "4000"], n=1)
        ok &= check_plan("qwen3-30b-a3b fit cap 4000", rc, js, fit, {"gpu_layers": 49, "n_cpu_moe": 43, "kv_k": "f16", "context": 4096})
    # 6. Explicit cuda with an impossible cap must fail cleanly; auto falls back to CPU
    rc, js, fit, out, err = gen(GRANITE, "cuda", ["--fit", "--max-vram-mib", "100"], n=1)
    fail_ok = rc != 0 and "error: --fit" in err
    print(f"{'PASS' if fail_ok else 'FAIL'} granite cuda cap 100 rejected: rc={rc} err={err.strip().splitlines()[-1] if err.strip() else ''}")
    ok &= fail_ok
    rc, js, fit, out, err = gen(GRANITE, "auto", ["--fit", "--max-vram-mib", "100"], n=1)
    fb_ok = rc == 0 and js is not None and js["device"] == "CPU"
    print(f"{'PASS' if fb_ok else 'FAIL'} granite auto cap 100 falls back to CPU: rc={rc} device={js.get('device') if js else None}")
    ok &= fb_ok
    # 7. CPU device --fit is a no-op with a clear log
    rc, js, fit, _, _ = gen(GRANITE, "cpu", ["--fit"], n=1)
    cpu_ok = rc == 0 and js is not None and "no GPU placement" in fit and js["gpu_layers"] == 0
    print(f"{'PASS' if cpu_ok else 'FAIL'} granite cpu fit: {fit[:90]}")
    ok &= cpu_ok
    # 8. serve --fit starts and serves with the planned placement
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    log = open(ROOT / "logs" / "auto_fit_serve.log", "w")
    proc = subprocess.Popen([str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "--fit", "--max-vram-mib", "1200", "serve",
                             "-m", str(GRANITE), "--port", str(port)], env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    serve_ok = False
    try:
        for _ in range(200):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        serve_ok = True
                        break
            except Exception:
                if proc.poll() is not None:
                    break
                time.sleep(0.25)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        log.close()
    logtxt = (ROOT / "logs" / "auto_fit_serve.log").read_text(errors="replace")
    sfit = any(l.startswith("[fit]") and "n_cpu_moe=" in l for l in logtxt.splitlines())
    print(f"{'PASS' if serve_ok and sfit else 'FAIL'} serve --fit cap 1200: health={serve_ok} fit_log={sfit}")
    ok &= serve_ok and sfit
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
