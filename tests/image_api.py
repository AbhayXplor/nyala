"""End-to-end test: unified nyala serve API for text + image generation and edits.

Usage: python tests/image_api.py [base_url] [out_dir]
Needs a running `nyala serve` with a text model and the flux2-klein-4b recipe installed.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tests/results/image_api"
os.makedirs(OUT, exist_ok=True)
fails = []


def call(method, path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:  # connection errors
        return 0, str(e)


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def save_b64(data, name):
    raw = base64.b64decode(data)
    path = os.path.join(OUT, name)
    open(path, "wb").write(raw)
    return raw, path


# 1. health, models, system
st, body = call("GET", "/health")
check("health", st == 200 and '"ok"' in body)
st, body = call("GET", "/v1/models")
models = [m["id"] for m in json.loads(body).get("data", [])] if st == 200 else []
check("models lists text and image", any(k in m.lower() for m in models for k in ("qwen", "gemma", "llama")) and "flux2-klein-4b" in models, str(models))
st, body = call("GET", "/v1/system")
sysj = json.loads(body) if st == 200 else {}
check("system endpoint", st == 200 and sysj.get("image", {}).get("recipes"), str(sysj)[:200])

# 2. text still works alongside the image manager
t0 = time.time()
st, body = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello in one word."}], "max_tokens": 16, "temperature": 0})
ok = st == 200
txt = ""
if ok:
    txt = json.loads(body)["choices"][0]["message"]["content"]
check("chat completion", ok and len(txt.strip()) > 0, f"{txt.strip()!r} in {time.time()-t0:.2f}s")

# 3. sync image generation (OpenAI shape)
t0 = time.time()
st, body = call("POST", "/v1/images/generations", {"prompt": "a small ceramic teapot on a wooden table, studio photo", "size": "512x512", "n": 1, "seed": 5, "steps": 4})
ok = st == 200
data = []
if ok:
    j = json.loads(body)
    data = [d["b64_json"] for d in j.get("data", [])]
    raw, path = save_b64(data[0], "gen_teapot.png")
    ok = raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 20000
check("images/generations sync", ok, f"{time.time()-t0:.1f}s -> {path if data else ''}")

# 4. async job: submit, poll, finish
st, body = call("POST", "/v1/images/generations", {"prompt": "a red bicycle leaning on a brick wall, daylight photo", "size": "512x512", "seed": 9, "async": True})
ok = st == 202
j = json.loads(body) if ok else {}
check("images/generations async submit", ok and j.get("id") and j.get("status_url", "").startswith("/v1/jobs/"), str(j)[:200])
if ok:
    t0 = time.time()
    job = {}
    while time.time() - t0 < 300:
        st2, b2 = call("GET", j["status_url"])
        if st2 == 200:
            job = json.loads(b2)
            if job.get("status") in ("completed", "failed", "cancelled"):
                break
        time.sleep(0.3)
    imgs = (job.get("result") or {}).get("images") or []
    ok2 = job.get("status") == "completed" and len(imgs) == 1
    if ok2:
        raw, path = save_b64(imgs[0]["b64_json"], "gen_bicycle.png")
        ok2 = raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 20000
    check("job poll completes", ok2, f"{time.time()-t0:.1f}s status={job.get('status')} error={job.get('error')}")
    check("async job JSON has timing", job.get("started") is not None and job.get("completed") is not None, "")

# 5. edit: data URL input image -> edited output (reference edit)
src = base64.b64encode(open(os.path.join(OUT, "gen_teapot.png"), "rb").read()).decode()
t0 = time.time()
st, body = call("POST", "/v1/images/edits", {"prompt": "turn the teapot into bright red porcelain", "image": "data:image/png;base64," + src, "size": "512x512", "seed": 3})
ok = st == 200
if ok:
    j = json.loads(body)
    data = j.get("data", [])
    ok = bool(data)
    if ok:
        raw, path = save_b64(data[0]["b64_json"], "edit_teapot.png")
        ok = raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) > 20000
check("images/edits reference edit", ok, f"{time.time()-t0:.1f}s -> {path if ok else body[:200]}")

# 6. concurrency: a sync image request must not block text requests
import threading
res = {}


def _gen():
    res["r"] = call("POST", "/v1/images/generations", {"prompt": "a green glass bottle on a beach at sunset, photo", "size": "768x768", "seed": 13, "steps": 6})


th = threading.Thread(target=_gen)
t_img = time.time()
th.start()
time.sleep(0.4)
t0 = time.time()
st, body = call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Reply with just the word ok."}], "max_tokens": 8, "temperature": 0})
chat_dt = time.time() - t0
still_running = th.is_alive()
th.join(timeout=300)
img_dt = time.time() - t_img
st2, b2 = res.get("r", (0, ""))
ok = st == 200 and still_running and chat_dt < 1.5 and st2 == 200
if ok:
    raw, path = save_b64(json.loads(b2)["data"][0]["b64_json"], "gen_bottle_768.png")
    ok = raw[:8] == b"\x89PNG\r\n\x1a\n"
check("text served while image generates", ok, f"chat {chat_dt:.2f}s, image {img_dt:.1f}s, overlap={still_running}")

# 7. errors: bad model, missing prompt, unknown endpoint
st, body = call("POST", "/v1/images/generations", {"prompt": "x", "model": "no-such-model"})
check("unknown image model rejected", st == 400, f"status={st}")
st, body = call("POST", "/v1/images/generations", {"size": "512x512"})
check("missing prompt rejected", st == 400, f"status={st}")
st, body = call("GET", "/v1/jobs/job_does_not_exist")
check("unknown job 404", st == 404, f"status={st}")

print(f"\nSUMMARY: {len(fails)} failed" + (": " + ", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
