"""Direct probe of the stable-diffusion.cpp server (used to validate the image backend)."""
import base64, json, sys, time, urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8399"


def call(method, path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


payload = {
    "prompt": "a red fox sitting in snow, sharp photo, natural light",
    "width": 512,
    "height": 512,
    "seed": 42,
    "model": {
        "recipe": "flux2-klein-4b",
        "models": {
            "diffusion_model": "diffusion_models/flux-2-klein-4b-Q4_0.gguf",
            "llm": "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "vae": "vae/flux2-vae.safetensors",
        },
    },
    "sample_params": {"sample_method": "euler", "sample_steps": 4, "guidance": {"txt_cfg": 1.0}},
    "output_format": "png",
}
t0 = time.time()
st, body = call("POST", "/sdcpp/v1/img_gen", payload)
print("submit", st, body[:300])
if st not in (200, 202):
    sys.exit(1)
job_id = json.loads(body)["id"]
while True:
    st, body = call("GET", f"/sdcpp/v1/jobs/{job_id}")
    j = json.loads(body)
    if j.get("status") in ("completed", "failed", "cancelled"):
        break
    time.sleep(0.3)
print("status", j.get("status"), "wall", round(time.time() - t0, 1), "s", "error", j.get("error"))
imgs = (j.get("result") or {}).get("images") or []
if imgs:
    raw = base64.b64decode(imgs[0]["b64_json"])
    out = sys.argv[2] if len(sys.argv) > 2 else "logs/sd_probe.png"
    open(out, "wb").write(raw)
    print("saved", out, len(raw), "bytes", "started", j.get("started"), "completed", j.get("completed"))
