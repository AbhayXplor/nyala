#!/usr/bin/env python3
"""Automatic planning checks: zero-config defaults, explicit overrides, fallback.

Runs `nyala plan` and `nyala generate` without placement flags and checks the
plan, the chosen flags, the greedy text against an explicit run, the CPU
fallback and the plan shown by GET /v1/system.
Usage: python tests/auto_plan.py
"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
GRANITE = ROOT / "models" / "granite-3.1-3b-a800m" / "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf"
MOE = ROOT / "models" / "qwen3-30b-a3b" / "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
PROMPT = "The capital of France is"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def nyala(args, timeout=240):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "-t", "6"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def plan(model, dev, extra):
    rc, out, err = nyala(["--device", dev] + extra + ["plan", "-m", str(model), "--json"])
    try:
        js = json.loads(out.strip().splitlines()[-1])
    except Exception:
        js = None
    return rc, js, err


def gen(model, dev, extra, n=8):
    rc, out, err = nyala(["--device", dev] + extra + ["generate", "-m", str(model), "-p", PROMPT, "-n", str(n), "--temp", "0", "--json"])
    js = None
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                js = json.loads(line)
            except Exception:
                pass
    text = out.splitlines()[0] if out.splitlines() else ""
    return rc, js, text, out, err


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


# 1. CUDA plan without flags: full GPU, f16 KV, default context grows to 8192 when safe
rc, js, err = plan(QWEN, "cuda", [])
p = js["plan"] if js else {}
check("plan cuda qwen auto", rc == 0 and p.get("mode") == "auto" and p.get("gpu") is True and p.get("gpu_layers") == 29 and p.get("n_cpu_moe") == 0
      and p.get("kv_k") == "f16" and p.get("context") >= 4096 and "fits fully" in p.get("reason", ""),
      f"mode={p.get('mode')} layers={p.get('gpu_layers')} ctx={p.get('context')} kv={p.get('kv_k')} reason={p.get('reason')}")

# 2. Cap forces a smaller plan with q8_0 KV
rc, js, err = plan(QWEN, "cuda", ["--max-vram-mib", "800"])
p = js["plan"] if js else {}
check("plan cuda cap 800", rc == 0 and p.get("gpu_layers", 99) < 29 and p.get("kv_k") == "q8_0"
      and p.get("est_gpu_weights_mib", 1e9) + p.get("est_gpu_kv_mib", 1e9) <= 800 - 512 + 2,
      f"layers={p.get('gpu_layers')} kv={p.get('kv_k')} est={p.get('est_gpu_weights_mib')}+{p.get('est_gpu_kv_mib')}")

# 3. generate without placement flags uses the auto plan (same greedy text as explicit flags)
rc, js, text, out, err = gen(QWEN, "cuda", ["-c", "1024"])
has_auto = any(l.startswith("[auto]") for l in err.splitlines())
rc_p, pj, _ = plan(QWEN, "cuda", ["-c", "1024"])
p = pj["plan"] if pj else {}
check("generate auto matches plan", rc == 0 and js is not None and has_auto and "mode=auto" not in err and p.get("mode") == "auto"
      and js["gpu_layers"] == p.get("gpu_layers") and js["context"] == p.get("context") and js["kv_k"] == p.get("kv_k"),
      f"layers={js.get('gpu_layers') if js else None} ctx={js.get('context') if js else None} auto_log={has_auto}")
if js:
    extra = ["-c", "1024", "-ngl", str(js["gpu_layers"]), "--n-cpu-moe", str(js["n_cpu_moe"]), "--kv-type", js["kv_k"]]
    rc2, js2, text2, _, err2 = gen(QWEN, "cuda", extra)
    explicit_auto = any(l.startswith("[auto]") for l in err2.splitlines())
    check("auto text equals explicit run", rc2 == 0 and text == text2 and not explicit_auto, f"text={text!r} explicit={text2!r} auto_log={explicit_auto}")

# 4. --no-auto restores the manual default (no planner line)
rc, js, text, out, err = gen(QWEN, "cuda", ["--no-auto", "-c", "1024"])
check("--no-auto skips planner", rc == 0 and not any(l.startswith("[auto]") or l.startswith("[fit]") for l in err.splitlines()),
      f"rc={rc}")

# 5. CPU device plan is CPU only
rc, js, err = plan(QWEN, "cpu", [])
p = js["plan"] if js else {}
check("plan cpu", rc == 0 and p.get("gpu") is False and p.get("mode") == "auto" and p.get("context") >= 256, f"{p.get('reason')}")

# 6. Hybrid MoE plan without flags: experts split to CPU, reason says hybrid
if MOE.exists():
    rc, js, err = plan(MOE, "cuda", [])
    p = js["plan"] if js else {}
    check("plan moe hybrid", rc == 0 and p.get("gpu") is True and p.get("n_cpu_moe", 0) > 0 and p.get("gpu_layers") == p.get("units")
          and "expert layers on CPU" in p.get("reason", ""),
          f"layers={p.get('gpu_layers')}/{p.get('units')} ncmoe={p.get('n_cpu_moe')}/{p.get('layers')} ctx={p.get('context')} reason={p.get('reason')}")

# 7. --device auto with an impossible budget falls back to CPU and still generates
rc, js, text, out, err = gen(GRANITE, "auto", ["--max-vram-mib", "100"], n=1)
check("auto cpu fallback", rc == 0 and js is not None and js["device"] == "CPU" and any("using CPU" in l for l in err.splitlines()),
      f"device={js.get('device') if js else None}")

# 8. serve without --fit plans automatically and reports the plan in /v1/system
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
logpath = ROOT / "logs" / "auto_plan_serve.log"
log = open(logpath, "w")
proc = subprocess.Popen([str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "serve",
                         "-m", str(QWEN), "--port", str(port)], env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
sysjs = None
chat = None
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/system", timeout=1) as r:
                sysjs = json.loads(r.read().decode())
                break
        except Exception:
            if proc.poll() is not None:
                break
            time.sleep(0.25)
    if sysjs:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps({"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=60) as r:
            chat = json.loads(r.read().decode())
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    log.close()
sp = sysjs.get("plan", {}) if sysjs else {}
check("serve auto plan", sysjs is not None and sp.get("mode") == "auto" and sp.get("gpu") is True and sp.get("gpu_layers") == 29
      and sysjs.get("context") == 1024 and chat is not None and chat.get("choices"),
      f"plan={sp.get('mode')}/{sp.get('gpu_layers')} ctx={sysjs.get('context') if sysjs else None} chat={chat is not None}")

print("RESULT:", "PASS" if not fails else "FAIL")
sys.exit(0 if not fails else 1)
