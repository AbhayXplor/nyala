#!/usr/bin/env python3
"""Text fallback checks: built-in engine, managed llama.cpp fallback, proxying.

1. Automatic fallback: LFM2-350M (arch lfm2) is not supported by the built-in
   engine, so `serve` must start llama-server.exe and proxy text requests.
2. Forced fallback: --text-backend llama with a supported model (Qwen3-0.6B).
3. --text-backend nyala on LFM2 fails with the built-in error (no fallback).
4. Missing --llama-server path fails with a hint.
Usage: python tests/fallback.py
"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
LFM = ROOT / "models" / "LFM2-350M-GGUF" / "LFM2-350M-Q4_K_M.gguf"
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"


def find_llama_server():
    if os.environ.get("NYALA_LLAMA_DIR"):
        p = pathlib.Path(os.environ["NYALA_LLAMA_DIR"]) / "llama-server.exe"
        if p.exists():
            return p
    p = ROOT / "runtime" / "llama" / "llama-server.exe"
    return p if p.exists() else None


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def request(base, method, path, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode("utf-8", "replace")


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def start_serve(model, extra, logname, ready_timeout=120):
    port = free_port()
    logpath = ROOT / "logs" / logname
    log = open(logpath, "w")
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024"] + extra + ["serve", "-m", str(model), "--port", str(port)]
    proc = subprocess.Popen(cmd, env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    ok = False
    for _ in range(int(ready_timeout / 0.25)):
        if proc.poll() is not None:
            break
        try:
            st, _, _ = request(base, "GET", "/health", timeout=1)
            if st == 200:
                ok = True
                break
        except Exception:
            pass
        time.sleep(0.25)
    return proc, log, base, ok, logpath


def stop(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    log.close()


def sse_text(raw):
    chunks, done, finish = [], False, None
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        d = line[5:].strip()
        if d == "[DONE]":
            done = True
            continue
        try:
            j = json.loads(d)
        except Exception:
            continue
        ch = (j.get("choices") or [{}])[0]
        if (ch.get("delta") or {}).get("content"):
            chunks.append(ch["delta"]["content"])
        elif ch.get("text"):
            chunks.append(ch["text"])
        if ch.get("finish_reason"):
            finish = ch["finish_reason"]
    return "".join(chunks), done, finish


def main():
    exe = find_llama_server()
    if exe is None:
        print("SKIP: llama-server.exe not found (put it in runtime/llama or set NYALA_LLAMA_DIR)")
        return 0
    print(f"llama-server: {exe}")

    # 1. Automatic fallback on an unsupported architecture (LFM2).
    if not LFM.exists():
        print("SKIP auto fallback: LFM2-350M model not found (run: nyala pull hf://LiquidAI/LFM2-350M-GGUF:Q4_K_M)")
    else:
        proc, log, base, ready, logpath = start_serve(LFM, ["--llama-server", str(exe)], "fallback_auto.log")
        try:
            check("auto fallback server ready", ready, f"log={logpath.name}")
            if ready:
                st, _, body = request(base, "GET", "/v1/system")
                sj = json.loads(body) if st == 200 else {}
                check("system reports llama.cpp fallback", sj.get("text_backend") == "llama.cpp" and "lfm2" in sj.get("fallback_reason", "")
                      and sj.get("plan", {}).get("fallback") is True, f"backend={sj.get('text_backend')} reason={sj.get('fallback_reason')}")
                st, _, body = request(base, "POST", "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 6, "temperature": 0})
                plain = json.loads(body)["choices"][0]["message"]["content"] if st == 200 else None
                check("fallback chat (non-stream)", st == 200 and bool(plain), f"text={plain!r}")
                st, ct, raw = request(base, "POST", "/v1/chat/completions",
                                      {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 6, "temperature": 0, "stream": True})
                s_text, done, finish = sse_text(raw)
                check("fallback chat (SSE stream)", st == 200 and "text/event-stream" in ct and done and finish in ("stop", "length") and len(s_text) > 0,
                      f"text={s_text!r} finish={finish}")
                st, _, body = request(base, "POST", "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 6, "temperature": 0})
                check("fallback completions", st == 200 and "choices" in body, f"status={st}")
                st, _, html = request(base, "GET", "/")
                check("fallback keeps UI + local models", st == 200 and "<title>Nyala</title>" in html
                      and request(base, "GET", "/v1/models/local")[0] == 200, "")
                check("fallback log written", (ROOT / "models" / ".cache" / "llama-server.log").exists(), "")
            logtxt = logpath.read_text(errors="replace")
            check("fallback log lines", "built-in engine unavailable" in logtxt and "llama.cpp fallback" in logtxt, "")
        finally:
            stop(proc, log)
            time.sleep(0.5)

    # 2. Forced backend: --text-backend llama with a model the built-in engine supports.
    proc, log, base, ready, logpath = start_serve(QWEN, ["--text-backend", "llama", "--llama-server", str(exe)], "fallback_forced.log")
    try:
        check("forced llama backend ready", ready, "")
        if ready:
            st, _, body = request(base, "GET", "/v1/system")
            sj = json.loads(body) if st == 200 else {}
            check("forced backend system", sj.get("text_backend") == "llama.cpp" and "text-backend llama" in sj.get("fallback_reason", ""),
                  f"backend={sj.get('text_backend')} reason={sj.get('fallback_reason')}")
            body = {"prompt": "The capital of France is", "max_tokens": 6, "temperature": 0}
            st, _, b = request(base, "POST", "/v1/completions", body)
            plain = json.loads(b)["choices"][0]["text"] if st == 200 else None
            st2, ct, raw = request(base, "POST", "/v1/completions", dict(body, stream=True))
            s_text, done, _ = sse_text(raw)
            check("forced completions match stream", st == 200 and st2 == 200 and "text/event-stream" in ct and done and bool(plain) and plain == s_text,
                  f"plain={plain!r} stream={s_text!r}")
            st, _, body = request(base, "POST", "/v1/chat/completions",
                                  {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0})
            check("forced chat returns completion", st == 200 and "choices" in body, f"status={st}")
    finally:
        stop(proc, log)

    # 3. Built-in only: unsupported arch fails cleanly without starting the fallback.
    port = free_port()
    p = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "--text-backend", "nyala", "serve",
                        "-m", str(LFM), "--port", str(port)], env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, stdin=subprocess.DEVNULL)
    err = p.stderr + p.stdout
    check("--text-backend nyala rejects unsupported arch", p.returncode != 0 and "unsupported architecture 'lfm2'" in err and "llama.cpp fallback" not in err,
          f"rc={p.returncode} tail={err.strip().splitlines()[-1] if err.strip() else ''}")

    # 4. Missing llama-server path gives a clear hint.
    port = free_port()
    p = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "--llama-server", str(ROOT / "no-such-llama-server.exe"), "serve",
                        "-m", str(LFM), "--port", str(port)], env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60, stdin=subprocess.DEVNULL)
    err = p.stderr + p.stdout
    check("missing fallback binary hint", p.returncode != 0 and "hint: automatic fallback to llama.cpp needs llama-server.exe" in err,
          f"rc={p.returncode}")

    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
