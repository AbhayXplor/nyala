#!/usr/bin/env python3
"""External engine test: serve an installed Ollama model through Nyala.

Ollama is optional on the test machine. When it is not reachable, the test
prints SKIP and exits 0. When it is reachable, it checks discovery, native
benchmark, OpenAI request proxying (non-stream, stream, completions), model
rewriting, the experience cache, and clear errors for forced backends.
"""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
OLLAMA_URL = os.environ.get("NYALA_TEST_OLLAMA_URL", "http://127.0.0.1:11434")

passed = 0
failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"PASS {name}" + (f" {detail}" if detail else ""))
    else:
        failed += 1
        print(f"FAIL {name} {detail}")


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def post_json(url, data, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8"), dict(r.headers)


def wait_ready(port, proc, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            st, j = get_json(f"http://127.0.0.1:{port}/health", timeout=1)
            if st == 200 and j.get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.3)
    return False


def start_serve(models_dir, model, port, extra=None):
    log_path = Path(models_dir) / f"serve_{port}.log"
    logf = open(log_path, "wb")
    args = [str(NYALA), "--ggml-dir", str(GGML), "--models-dir", str(models_dir), "serve", "-m", model, "--port", str(port)] + (extra or [])
    proc = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(ROOT), env=env())
    ready = wait_ready(port, proc)
    return proc, logf, log_path, ready


def stop_serve(proc, logf):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    if logf:
        logf.close()


def main():
    # Discover Ollama; skip cleanly when it is not installed/running.
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as r:
            tags = json.loads(r.read().decode("utf-8"))
        models = [m.get("name") for m in tags.get("models", []) if m.get("name")]
    except Exception as e:
        print(f"SKIP Ollama not reachable at {OLLAMA_URL}: {e}")
        print("RESULT: PASS")
        return 0
    if not models:
        print("SKIP Ollama has no installed models")
        print("RESULT: PASS")
        return 0
    model = "qwen2.5:3b" if "qwen2.5:3b" in models else models[0]
    print(f"ollama model: {model} (installed: {len(models)})")

    # 1. `nyala engines --json` lists the external engine and its models.
    r = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "engines", "--json"], capture_output=True, text=True, timeout=30, env=env())
    try:
        ej = json.loads(r.stdout)
    except Exception:
        ej = {}
    ol = ej.get("text", {}).get("ollama", {})
    check("engines lists Ollama", r.returncode == 0 and ol.get("reachable") is True and model in ol.get("models", []),
          f"rc={r.returncode} url={ol.get('url')} models={len(ol.get('models', []))} version={ol.get('version')}")

    tmp = tempfile.mkdtemp(prefix="nyala_ollama_")
    try:
        port = free_port()
        proc, logf, log_path, ready = start_serve(tmp, model, port)
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        check("serve starts with Ollama model", ready, f"port={port} rc={proc.poll()} log={log[-160:]!r}")
        if not ready:
            stop_serve(proc, logf)
            print("RESULT: FAIL")
            return 1

        st, sj = get_json(f"http://127.0.0.1:{port}/v1/system")
        es = sj.get("engine_selection", {})
        osc = es.get("ollama", {})
        check("system reports external Ollama backend",
              st == 200 and sj.get("text_backend") == "ollama" and sj.get("device") == "ollama"
              and sj.get("ollama", {}).get("model") == model and bool(sj.get("ollama", {}).get("url")),
              f"backend={sj.get('text_backend')} device={sj.get('device')} ollama={sj.get('ollama')}")
        check("fresh selection probes Ollama natively",
              es.get("engine") == "ollama" and es.get("basis") == "external" and es.get("source") == "external"
              and osc.get("ok") is True and osc.get("prefill_tps", 0) > 0 and osc.get("decode_tps", 0) > 0
              and "benchmark" in es.get("reason", "") and "probe 103 tokens" in es.get("reason", ""),
              f"engine={es.get('engine')} source={es.get('source')} score={osc.get('score')} reason={es.get('reason', '')[:110]}")
        check("speculation disabled for external engine",
              sj.get("speculation", {}).get("enabled") is False and sj.get("speculation", {}).get("kind") == "none",
              f"spec={sj.get('speculation')}")
        check("startup log reports ollama", "[auto] engine ollama (external)" in log and "backend=ollama" in log, "")

        # Non-stream chat with a different model name must be rewritten to the served model.
        st, body, hdr = post_json(f"http://127.0.0.1:{port}/v1/chat/completions",
                                  {"model": "wrong-model-name", "messages": [{"role": "user", "content": "Say hi in one word."}],
                                   "max_tokens": 8, "temperature": 0})
        cj = json.loads(body) if st == 200 else {}
        content = cj.get("choices", [{}])[0].get("message", {}).get("content", "") if cj else ""
        check("chat non-stream proxied and model rewritten",
              st == 200 and content.strip() != "" and cj.get("model") == model,
              f"status={st} model={cj.get('model')} content={content[:30]!r}")

        # Streaming chat: SSE chunks with content, ending with [DONE].
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        conn.request("POST", "/v1/chat/completions",
                     json.dumps({"model": model, "messages": [{"role": "user", "content": "Count from one to four."}],
                                 "max_tokens": 16, "temperature": 0, "stream": True}),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        ctype = resp.getheader("Content-Type", "")
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        pieces = []
        done = False
        for line in raw.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                continue
            try:
                o = json.loads(data)
                d = o.get("choices", [{}])[0].get("delta", {})
                pieces.append(d.get("content", "") or "")
            except Exception:
                pass
        stream_text = "".join(pieces).strip()
        check("chat stream SSE", resp.status == 200 and "text/event-stream" in ctype and done and len(raw.splitlines()) >= 4 and stream_text != "",
              f"status={resp.status} done={done} chunks={len(pieces)} text={stream_text[:40]!r}")

        # Text completions endpoint.
        st, body, hdr = post_json(f"http://127.0.0.1:{port}/v1/completions",
                                  {"model": model, "prompt": "Hello", "max_tokens": 4, "temperature": 0})
        comp = json.loads(body) if st == 200 else {}
        ctext = comp.get("choices", [{}])[0].get("text", "") if comp else ""
        check("completions proxied", st == 200 and ctext.strip() != "", f"status={st} text={ctext[:30]!r}")

        st, mj = get_json(f"http://127.0.0.1:{port}/v1/models")
        ids = [m.get("id") for m in mj.get("data", [])]
        check("model listing includes Ollama model", st == 200 and model in ids, f"ids={ids[:4]}")
        stop_serve(proc, logf)

        # 2. Restart with the same store: cached decision is reused without a new probe.
        port2 = free_port()
        proc2, logf2, log_path2, ready2 = start_serve(tmp, model, port2)
        log2 = log_path2.read_text(errors="replace") if log_path2.exists() else ""
        check("serve restarts from cache", ready2 and "[auto] engine ollama (cache" in log2, f"ready={ready2} log={log2[-160:]!r}")
        if ready2:
            st, sj2 = get_json(f"http://127.0.0.1:{port2}/v1/system")
            es2 = sj2.get("engine_selection", {})
            check("cached selection has scores and reason",
                  es2.get("engine") == "ollama" and es2.get("source") == "cache" and es2.get("basis") == "external"
                  and es2.get("ollama", {}).get("ok") is True and bool(es2.get("ollama", {}).get("score"))
                  and "external Ollama" in es2.get("reason", ""),
                  f"source={es2.get('source')} score={es2.get('ollama', {}).get('score')} reason={es2.get('reason', '')[:80]}")
            st, body, _ = post_json(f"http://127.0.0.1:{port2}/v1/chat/completions",
                                    {"model": model, "messages": [{"role": "user", "content": "Say yes."}], "max_tokens": 4, "temperature": 0})
            check("cached Ollama still serves requests", st == 200 and bool(json.loads(body).get("choices")), f"status={st}")
        stop_serve(proc2, logf2)

        # 3. Explicit --text-backend ollama with a missing model fails clearly and fast.
        port3 = free_port()
        proc3, logf3, log_path3, ready3 = start_serve(tmp, "nyala-no-such-model:0b", port3, ["--text-backend", "ollama"])
        log3 = log_path3.read_text(errors="replace") if log_path3.exists() else ""
        if proc3.poll() is None:
            time.sleep(1)
        rc3 = proc3.poll()
        stop_serve(proc3, logf3)
        check("forced ollama missing model errors clearly",
              not ready3 and rc3 not in (None, 0) and "has no model" in log3, f"rc={rc3} log={log3.strip()[-140:]!r}")

        # 4. Forced local backend with an Ollama name errors with a file hint.
        r4 = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "--models-dir", tmp, "serve", "-m", "nyala-no-such-model:0b", "--port", str(free_port()), "--text-backend", "nyala"],
                            capture_output=True, text=True, timeout=20, env=env())
        check("forced local backend needs a file", r4.returncode != 0 and "model file not found" in (r4.stdout + r4.stderr),
              f"rc={r4.returncode} out={(r4.stdout + r4.stderr).strip()[-120:]!r}")

        # 5. Forced ollama with a local GGUF path pairs it with a matching
        # installed Ollama model (same architecture, shape and quantization).
        local_gguf = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
        if local_gguf.exists() and "qwen3:0.6b" in models:
            port5 = free_port()
            proc5, logf5, log_path5, ready5 = start_serve(tmp, str(local_gguf), port5, ["--text-backend", "ollama"])
            if ready5:
                st5, sj5 = get_json(f"http://127.0.0.1:{port5}/v1/system")
                check("forced ollama pairs local GGUF with matching model",
                      st5 == 200 and sj5.get("text_backend") == "ollama" and sj5.get("text_model") == local_gguf.name
                      and sj5.get("ollama", {}).get("model") == "qwen3:0.6b"
                      and sj5.get("engine_selection", {}).get("engine") == "ollama"
                      and sj5.get("engine_selection", {}).get("ollama", {}).get("ok") is True,
                      f"backend={sj5.get('text_backend')} model={sj5.get('ollama', {}).get('model')} reason={sj5.get('engine_selection', {}).get('reason', '')[:100]}")
            else:
                log5 = log_path5.read_text(errors="replace") if log_path5.exists() else ""
                check("forced ollama pairs local GGUF with matching model", False, f"serve not ready: {log5[-140:]!r}")
            stop_serve(proc5, logf5)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"RESULT: {'PASS' if failed == 0 else 'FAIL'} ({passed} passed, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
