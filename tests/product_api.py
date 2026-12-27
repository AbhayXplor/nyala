#!/usr/bin/env python3
"""Product API checks: built-in web UI, streaming chat, image job flow, models.

Starts `nyala serve` on a free port with Qwen3-0.6B (CUDA), then checks the
endpoints the UI uses: GET / (HTML), /v1/system, /v1/models/local, streaming
chat SSE, async image generation + job polling (when an image model is
installed), and basic error codes.
Usage: python tests/product_api.py
"""
import base64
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
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def request(base, method, path, body=None, timeout=60, raw_body=None):
    data = raw_body if raw_body is not None else (json.dumps(body).encode() if body is not None else None)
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


def main():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    base = f"http://127.0.0.1:{port}"
    logpath = ROOT / "logs" / "product_api_serve.log"
    log = open(logpath, "w")
    proc = subprocess.Popen([str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "serve",
                             "-m", str(QWEN), "--port", str(port), "--image-idle-ttl", "30"],
                            env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        ready = False
        for _ in range(160):
            try:
                st, _, _ = request(base, "GET", "/health", timeout=1)
                if st == 200:
                    ready = True
                    break
            except Exception:
                pass
            if proc.poll() is not None:
                break
            time.sleep(0.25)
        check("server starts", ready, f"port={port}")
        if not ready:
            return 1

        # 1. UI page is served at /, /ui and /index.html, self-contained.
        st, ct, html = request(base, "GET", "/")
        ui_ok = st == 200 and "text/html" in ct and "<title>Nyala</title>" in html and "/v1/chat/completions" in html \
            and "/v1/images/generations" in html and "/v1/system" in html and "/v1/models/local" in html
        self_contained = "src=\"http" not in html and "href=\"http" not in html and "<script src" not in html
        check("GET / serves UI", ui_ok, f"bytes={len(html)} content-type={ct}")
        check("UI is self-contained", self_contained, "")
        st_u, _, ui2 = request(base, "GET", "/ui")
        st_i, _, ui3 = request(base, "GET", "/index.html")
        st_f, _, _ = request(base, "GET", "/favicon.ico")
        check("UI aliases + favicon", st_u == 200 and st_i == 200 and ui2 == html and ui3 == html and st_f == 204, f"{st_u}/{st_i}/{st_f}")

        # 2. System + model listing endpoints used by the UI System tab.
        st, _, body = request(base, "GET", "/v1/system")
        sysjs = json.loads(body) if st == 200 else {}
        plan = sysjs.get("plan", {})
        check("GET /v1/system plan", st == 200 and plan.get("mode") == "auto" and plan.get("gpu") is True and sysjs.get("context") == 1024
              and sysjs.get("version") and "recipes" in sysjs.get("image", {}),
              f"mode={plan.get('mode')} layers={plan.get('gpu_layers')} ctx={sysjs.get('context')}")
        st, _, body = request(base, "GET", "/v1/models/local")
        local = json.loads(body) if st == 200 else {}
        ggufs = [m["path"].replace("\\", "/") for m in local.get("models", [])]
        recs = {r["id"]: r for r in local.get("image_recipes", [])}
        has_qwen = any(p.endswith("Qwen3-0.6B-Q4_K_M.gguf") for p in ggufs)
        cat = [c.get("id") for c in local.get("catalog", [])]
        check("GET /v1/models/local", st == 200 and has_qwen and "flux2-klein-4b" in recs and "qwen3-0.6b" in cat and "qwen3-4b" in cat,
              f"models={len(ggufs)} recipes={len(recs)} catalog={cat} flux2_ready={recs.get('flux2-klein-4b', {}).get('ready')}")

        # 3. Streaming chat SSE (the path the chat UI uses) matches non-stream greedy output.
        payload = {"messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 8, "temperature": 0, "stream": True}
        st, ct, raw = request(base, "POST", "/v1/chat/completions", payload, timeout=90)
        chunks = []
        done = False
        role_seen = False
        finish = None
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
            dl = ch.get("delta") or {}
            if dl.get("role") == "assistant":
                role_seen = True
            if dl.get("content"):
                chunks.append(dl["content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        streamed = "".join(chunks)
        st2, _, body2 = request(base, "POST", "/v1/chat/completions",
                                {"messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 8, "temperature": 0}, timeout=90)
        plain = json.loads(body2)["choices"][0]["message"]["content"] if st2 == 200 else None
        check("streaming chat SSE", st == 200 and "text/event-stream" in ct and role_seen and len(chunks) >= 2 and done and finish in ("stop", "length") and streamed == plain,
              f"chunks={len(chunks)} finish={finish} text={streamed!r} plain={plain!r}")

        # 4. Async image job flow (submit -> poll -> completed with PNG data), when installed.
        if recs.get("flux2-klein-4b", {}).get("ready"):
            st, _, body = request(base, "POST", "/v1/images/generations",
                                  {"prompt": "a small red cube on a white table", "size": "512x512", "steps": 4, "seed": 7, "async": True}, timeout=60)
            job = json.loads(body) if st in (200, 202) else {}
            jid = job.get("id")
            check("image async submit", st == 202 and jid and job.get("status_url", "").startswith("/v1/jobs/"), f"status={st} id={jid}")
            final = {}
            t0 = time.time()
            if jid:
                while time.time() - t0 < 180:
                    st2, _, b2 = request(base, "GET", job.get("status_url", "/v1/jobs/" + jid), timeout=30)
                    if st2 == 200:
                        final = json.loads(b2)
                        if final.get("status") in ("completed", "failed", "cancelled"):
                            break
                    time.sleep(0.15)
            data = (final.get("result") or {}).get("images") or final.get("data") or []
            b64 = data[0].get("b64_json", "") if data else ""
            png = False
            try:
                raw = base64.b64decode(b64.split("base64,")[-1])
                png = raw[:8] == b"\x89PNG\r\n\x1a\n"
            except Exception:
                pass
            check("image job completes with PNG", final.get("status") == "completed" and png, f"status={final.get('status')} {time.time() - t0:.1f}s err={final.get('error')}")
        else:
            print("SKIP image job flow: flux2-klein-4b is not installed")

        # 5. Error handling.
        st, _, _ = request(base, "POST", "/v1/chat/completions", raw_body=b"{bad json")
        check("bad JSON rejected", st == 400, f"status={st}")
        st, _, _ = request(base, "GET", "/v1/images/generations")
        check("wrong method rejected", st == 405, f"status={st}")
        st, _, body = request(base, "GET", "/v1/models")
        check("GET /v1/models", st == 200 and "Qwen3-0.6B-Q4_K_M.gguf" in body, "")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log.close()
    print("RESULT:", "PASS" if not fails else "FAIL")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
