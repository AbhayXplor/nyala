"""Server concurrency check: control endpoints stay responsive during text generation.

Usage: python tests/serve_concurrent.py [base_url]
Starts nothing; needs a running `nyala serve` (small text model is enough).
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8091"
fails = []


def call(method, path, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


# 1. A long text generation must not block /health, /v1/models, /v1/system.
gen = {}


def long_gen():
    gen["r"] = call("POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Write a detailed paragraph about how mountains form."}],
        "max_tokens": 900, "temperature": 0})


th = threading.Thread(target=long_gen)
t0 = time.time()
th.start()
time.sleep(0.3)
still = th.is_alive()
lat = {}
for path in ("/health", "/v1/models", "/v1/system"):
    tt = time.time()
    st, body = call("GET", path)
    lat[path] = (st, time.time() - tt)
overlap = th.is_alive()
th.join(timeout=120)
gen_dt = time.time() - t0
st_gen, body_gen = gen.get("r", (0, ""))
text = ""
if st_gen == 200:
    text = json.loads(body_gen)["choices"][0]["message"]["content"]
check("control endpoints during text generation",
      still and overlap and all(v[0] == 200 and v[1] < 0.5 for v in lat.values()) and st_gen == 200 and len(text) > 50,
      f"gen {gen_dt:.2f}s; health {lat['/health'][1]*1000:.0f} ms, models {lat['/v1/models'][1]*1000:.0f} ms, system {lat['/v1/system'][1]*1000:.0f} ms; overlap={overlap}")

# 2. Two text requests at the same time are queued and both succeed.
res = []
t0 = time.time()


def short_gen(prompt):
    res.append(call("POST", "/v1/completions", {"prompt": prompt, "max_tokens": 32, "temperature": 0}))


t1 = threading.Thread(target=short_gen, args=("The capital of France is",))
t2 = threading.Thread(target=short_gen, args=("The largest planet is",))
t1.start(); t2.start()
t1.join(timeout=120); t2.join(timeout=120)
ok = len(res) == 2 and all(st == 200 and len(json.loads(b)["choices"][0]["text"].strip()) > 0 for st, b in res)
check("two concurrent text requests both succeed", ok, f"{time.time()-t0:.2f}s statuses={[r[0] for r in res]}")

print(f"\nSUMMARY: {len(fails)} failed" + (": " + ", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
