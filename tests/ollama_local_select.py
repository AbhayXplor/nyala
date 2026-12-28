#!/usr/bin/env python3
"""Same-model Ollama selection test with a local mock Ollama server.

A local GGUF can be paired with an installed Ollama model when /api/show
reports the same architecture, shape and quantization (or by explicit
--ollama-model). The test checks auto-match, three-engine tune selection,
request model rewriting, cached restart, runtime fallback to the local engine
after Ollama stops, and clear errors for unmatched forced Ollama.
"""
import http.server
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
MODELS = ROOT / "models"
LOCAL = MODELS / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
Q8 = MODELS / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"
MOCK_MODEL = "mock-qwen3:0.6b"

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


def post_json(url, data, timeout=120):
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


class MockState:
    def __init__(self):
        self.lock = threading.Lock()
        self.generate_calls = 0
        self.show_calls = 0
        self.chat_models = []
        self.prompts = []

    def record_generate(self, prompt):
        with self.lock:
            self.generate_calls += 1
            self.prompts.append(prompt)
            return self.generate_calls

    def record_chat(self, model):
        with self.lock:
            self.chat_models.append(model)


def make_handler(state):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def send_json(self, obj, status=200):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def read_json(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_GET(self):
            if self.path == "/api/tags":
                self.send_json({"models": [{"name": "unrelated:latest"}, {"name": MOCK_MODEL}]})
            elif self.path == "/api/version":
                self.send_json({"version": "9.9.9-mock"})
            elif self.path == "/api/ps":
                self.send_json({"models": []})
            else:
                self.send_json({"error": "not found"}, 404)

        def do_POST(self):
            body = self.read_json()
            if self.path == "/api/show":
                with state.lock:
                    state.show_calls += 1
                if body.get("model") == MOCK_MODEL:
                    self.send_json({
                        "model_info": {
                            "general.architecture": "qwen3",
                            "general.file_type": 15,
                            "qwen3.block_count": 28,
                            "qwen3.embedding_length": 1024,
                            "qwen3.feed_forward_length": 3072,
                            "qwen3.attention.head_count": 16,
                            "qwen3.attention.head_count_kv": 8,
                            "qwen3.attention.key_length": 128,
                            "qwen3.attention.value_length": 128,
                            "qwen3.context_length": 40960,
                        },
                        "details": {"quantization_level": "Q4_K_M"},
                    })
                else:
                    self.send_json({"model_info": {"general.architecture": "llama", "llama.block_count": 22, "general.file_type": 2}})
            elif self.path == "/api/generate":
                state.record_generate(body.get("prompt", ""))
                self.send_json({
                    "model": body.get("model", MOCK_MODEL),
                    "response": "mock ok",
                    "done": True,
                    "prompt_eval_count": 103,
                    "eval_count": 12,
                    # 103 tokens / 0.01 s = 10300 tok/s, 12 tokens / 0.004 s = 3000 tok/s
                    "prompt_eval_duration": 10_000_000,
                    "eval_duration": 4_000_000,
                    "total_duration": 14_000_000,
                })
            elif self.path in ("/v1/chat/completions", "/v1/completions"):
                state.record_chat(body.get("model"))
                model = body.get("model", MOCK_MODEL)
                if self.path == "/v1/chat/completions":
                    self.send_json({
                        "id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()), "model": model,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "mock-ollama"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                    })
                else:
                    self.send_json({
                        "id": "cmpl-mock", "object": "text_completion", "created": int(time.time()), "model": model,
                        "choices": [{"index": 0, "text": "mock-ollama", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                    })
            else:
                self.send_json({"error": "not found"}, 404)

    return Handler


def main():
    if not LOCAL.exists():
        print(f"SKIP local GGUF not found: {LOCAL}")
        print("RESULT: PASS")
        return 0
    state = MockState()
    port = free_port()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    mock_url = f"http://127.0.0.1:{port}"
    tmp = tempfile.mkdtemp(prefix="nyala_olsel_")
    try:
        # 1. tune: metadata auto-match finds the mock model and it wins by score.
        r = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "--models-dir", tmp, "tune", "-m", str(LOCAL), "--ollama-url", mock_url, "--json"],
                           capture_output=True, text=True, timeout=180, env=env())
        log_text = r.stdout + r.stderr
        try:
            tj = json.loads(r.stdout)
        except Exception:
            tj = {}
        ol = tj.get("ollama") or {}
        check("tune auto-matches mock Ollama",
              r.returncode == 0 and ol.get("model") == MOCK_MODEL and "same architecture" in ol.get("match", ""),
              f"rc={r.returncode} ollama={ol.get('model')} match={ol.get('match', '')[:60]}")
        check("tune selects fastest compatible engine",
              tj.get("choice") == "ollama" and ol.get("result", {}).get("ok") is True and ol.get("result", {}).get("score", 0) > 0
              and "probe 103 tokens" in tj.get("reason", "") and "Ollama" in tj.get("reason", ""),
              f"choice={tj.get('choice')} score={ol.get('result', {}).get('score')} reason={tj.get('reason', '')[:100]}")
        check("mock /api/show used for matching", state.show_calls >= 2, f"show_calls={state.show_calls}")

        # 2. serve: auto selection picks Ollama for the local GGUF and rewrites the model.
        sp = free_port()
        proc, logf, log_path, ready = start_serve(tmp, str(LOCAL), sp, ["--ollama-url", mock_url])
        log = log_path.read_text(errors="replace") if log_path.exists() else ""
        check("serve starts local GGUF through matching Ollama", ready, f"port={sp} log={log[-200:]!r}")
        if not ready:
            stop_serve(proc, logf)
            print("RESULT: FAIL")
            return 1
        st, sj = get_json(f"http://127.0.0.1:{sp}/v1/system")
        es = sj.get("engine_selection", {})
        check("system reports matched Ollama engine for local model",
              st == 200 and sj.get("text_backend") == "ollama" and sj.get("text_model") == LOCAL.name
              and sj.get("ollama", {}).get("model") == MOCK_MODEL and sj.get("ollama", {}).get("url") == mock_url
              and es.get("engine") == "ollama" and es.get("ollama", {}).get("ok") is True
              and es.get("ollama", {}).get("score", 0) > 0 and "Ollama" in es.get("reason", ""),
              f"backend={sj.get('text_backend')} engine={es.get('engine')} source={es.get('source')} score={es.get('ollama', {}).get('score')} reason={es.get('reason', '')[:110]}")
        check("startup log reports ollama", "[auto] engine ollama" in log and "backend=ollama" in log, "")
        check("cached tune decision reused on serve", es.get("source") == "cache", f"source={es.get('source')}")

        st, body, _ = post_json(f"http://127.0.0.1:{sp}/v1/chat/completions",
                                {"model": "wrong-name", "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 4, "temperature": 0})
        cj = json.loads(body) if st == 200 else {}
        content = cj.get("choices", [{}])[0].get("message", {}).get("content", "") if cj else ""
        check("chat proxied to matched Ollama with rewritten model",
              st == 200 and content == "mock-ollama" and state.chat_models and state.chat_models[-1] == MOCK_MODEL,
              f"status={st} content={content!r} sent_model={state.chat_models[-1] if state.chat_models else None}")

        # 3. cached restart: no new native probe, still uses Ollama.
        stop_serve(proc, logf)
        gen_before = state.generate_calls
        sp2 = free_port()
        proc2, logf2, log_path2, ready2 = start_serve(tmp, str(LOCAL), sp2, ["--ollama-url", mock_url])
        if ready2:
            st2, sj2 = get_json(f"http://127.0.0.1:{sp2}/v1/system")
            es2 = sj2.get("engine_selection", {})
            check("cached restart uses Ollama without probing",
                  es2.get("engine") == "ollama" and es2.get("source") == "cache" and state.generate_calls == gen_before,
                  f"engine={es2.get('engine')} source={es2.get('source')} gen_delta={state.generate_calls - gen_before}")
        else:
            log2 = log_path2.read_text(errors="replace") if log_path2.exists() else ""
            check("cached restart uses Ollama without probing", False, f"not ready: {log2[-160:]!r}")

        # 4. unmatched local quantization must not pair with Ollama, even when forced.
        if Q8.exists():
            r5 = subprocess.run([str(NYALA), "--ggml-dir", str(GGML), "--models-dir", tmp, "serve", "-m", str(Q8),
                                 "--port", str(free_port()), "--text-backend", "ollama", "--ollama-url", mock_url],
                                capture_output=True, text=True, timeout=30, env=env())
            out5 = r5.stdout + r5.stderr
            check("unmatched quantization is rejected for forced Ollama",
                  r5.returncode != 0 and "cannot use Ollama for local model" in out5 and "no installed Ollama model matches" in out5,
                  f"rc={r5.returncode} out={out5.strip()[-140:]!r}")

        # 5. runtime fallback: stop the mock Ollama; the next request recovers to
        # the built-in local engine and retries.
        srv.shutdown()
        srv.server_close()
        th.join(timeout=3)
        st3, body3, _ = post_json(f"http://127.0.0.1:{sp2}/v1/chat/completions",
                                  {"model": "any", "messages": [{"role": "user", "content": "Say yes."}], "max_tokens": 4, "temperature": 0},
                                  timeout=120)
        lj = json.loads(body3) if st3 == 200 else {}
        lcontent = lj.get("choices", [{}])[0].get("message", {}).get("content", "") if lj else ""
        check("runtime fallback to local engine on Ollama failure",
              st3 == 200 and bool(lcontent) and lcontent != "mock-ollama",
              f"status={st3} content={lcontent[:40]!r}")
        st4, sj4 = get_json(f"http://127.0.0.1:{sp2}/v1/system")
        es4 = sj4.get("engine_selection", {})
        log2 = log_path2.read_text(errors="replace") if log_path2.exists() else ""
        check("fallback updates system and experience",
              st4 == 200 and sj4.get("text_backend") == "nyala" and es4.get("engine") == "nyala"
              and es4.get("source") == "recovered" and "Ollama" in es4.get("reason", "")
              and es4.get("fail_ollama", 0) >= 1 and "recovered: now using built-in engine" in log2,
              f"backend={sj4.get('text_backend')} engine={es4.get('engine')} source={es4.get('source')} fail_ollama={es4.get('fail_ollama')}")
        stop_serve(proc2, logf2)
    finally:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"RESULT: {'PASS' if failed == 0 else 'FAIL'} ({passed} passed, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
