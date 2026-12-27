"""Fair image-engine benchmark on the same GPU, weights and sampling settings.

Compares:
  * nyala serve API          (unified endpoint, managed sd-server subprocess)
  * sd-server direct         (same sd.cpp binary, model loaded at startup, no proxy)
  * sd-server direct + model selection per request (same as nyala sends)
  * nyala image CLI          (cold: process start + server start + model load)
  * sd-cli one-shot          (same sd.cpp release, cold)

GPU memory is left free for the image engine: the nyala text model runs on CPU
during this benchmark (the image subprocess is independent of --device).
Peak VRAM is sampled from nvidia-smi (100 ms interval). Reports medians.

Usage: python bench/image_compete.py [--reps 3]
Writes bench/results/<stamp>_image_compete/ results.json and PNGs.
"""
import argparse
import base64
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ENG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ENG)
SD = "runtime/sd"
SD_SERVER = os.path.join(SD, "sd-server.exe")
SD_CLI = os.path.join(SD, "sd-cli.exe")
MODEL_DIR = "models/sd"
DIFF = "diffusion_models/flux-2-klein-4b-Q4_0.gguf"
LLM = "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
VAE = "vae/flux2-vae.safetensors"
PROMPT = "a red fox sitting in snow, sharp photo, natural light"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUTDIR = os.path.join("bench", "results", STAMP + "_image_compete")
os.makedirs(OUTDIR, exist_ok=True)


def nvidia_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], stderr=subprocess.DEVNULL, timeout=5
        ).decode()
        return int(out.strip().splitlines()[0].strip())
    except Exception:
        return -1


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev = threading.Event()
        self.peak = 0
        self.samples = 0

    def run(self):
        while not self.stop_ev.is_set():
            v = nvidia_used_mib()
            if v > self.peak:
                self.peak = v
            self.samples += 1
            self.stop_ev.wait(0.1)


def call_json(url, method="GET", body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def wait_http(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def kill_tree(p):
    if p is None:
        return
    try:
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass
    try:
        p.wait(timeout=10)
    except Exception:
        pass


def sd_direct_payload(prompt, width, height, seed, steps=4, with_model=False, ref_b64=None):
    p = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "seed": seed,
        "sample_params": {"sample_method": "euler", "sample_steps": steps, "guidance": {"txt_cfg": 1.0}},
        "output_format": "png",
        "preview": "none",
    }
    if with_model:
        p["model"] = {
            "recipe": "flux2-klein-4b",
            "models": {"diffusion_model": DIFF, "llm": LLM, "vae": VAE},
        }
    if ref_b64:
        p["ref_images"] = [ref_b64]
    return p


def sd_direct_run(base, prompt, width, height, seed, steps=4, with_model=False, ref_b64=None):
    """Submit + poll native job; return (wall_s, gen_s, png_bytes)."""
    t0 = time.time()
    st, body = call_json(base + "/sdcpp/v1/img_gen", "POST", sd_direct_payload(prompt, width, height, seed, steps, with_model, ref_b64))
    if st not in (200, 202):
        raise RuntimeError(f"submit failed {st}: {body[:200]}")
    jid = json.loads(body)["id"]
    while True:
        st, body = call_json(base + f"/sdcpp/v1/jobs/{jid}")
        j = json.loads(body)
        if j.get("status") in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.1)
    wall = time.time() - t0
    if j.get("status") != "completed":
        raise RuntimeError(f"job {j.get('status')}: {j.get('error')}")
    gen = (j.get("completed", 0) - j.get("started", 0)) / 1000.0
    img = (j.get("result") or {}).get("images", [{}])[0].get("b64_json", "")
    return wall, gen, base64.b64decode(img)


def nyala_run(base, prompt, width, height, seed, steps=4, edit_b64=None):
    """Call the unified Nyala API; return (wall_s, gen_s, png_bytes)."""
    body = {"prompt": prompt, "size": f"{width}x{height}", "seed": seed, "steps": steps}
    path = "/v1/images/generations"
    if edit_b64:
        body["image"] = edit_b64
        path = "/v1/images/edits"
    t0 = time.time()
    st, resp = call_json(base + path, "POST", body)
    wall = time.time() - t0
    if st != 200:
        raise RuntimeError(f"nyala {path} failed {st}: {resp[:200]}")
    j = json.loads(resp)
    gen = float(j.get("seconds", 0.0))
    img = base64.b64decode(j["data"][0]["b64_json"])
    return wall, gen, img


def summarize(name, rows):
    walls = [r[0] for r in rows]
    gens = [r[1] for r in rows]
    return {
        "name": name,
        "reps": len(rows),
        "wall_median_s": round(statistics.median(walls), 3),
        "gen_median_s": round(statistics.median(gens), 3) if all(g > 0 for g in gens) else None,
        "wall_all_s": [round(w, 3) for w in walls],
        "gen_all_s": [round(g, 3) for g in gens],
    }


def start_sd_server(port, startup_model, attn=None):
    args = [SD_SERVER, "--model-dir", MODEL_DIR, "--listen-ip", "127.0.0.1", "--listen-port", str(port),
            "--output-dir", os.path.join(MODEL_DIR, "outputs"), "--max-pending-jobs", "8"]
    if attn:
        args += ["--attn-type", attn]
    if startup_model:
        args += ["--diffusion-model", os.path.join(MODEL_DIR, DIFF), "--llm", os.path.join(MODEL_DIR, LLM), "--vae", os.path.join(MODEL_DIR, VAE)]
    log = open(os.path.join(OUTDIR, f"sd-server-{port}.log"), "wb")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=ENG)
    if not wait_http(f"http://127.0.0.1:{port}/sdcpp/v1/capabilities", 120):
        kill_tree(p)
        raise RuntimeError("sd-server did not start")
    return p, log


NYALA_EXE = os.path.join(ENG, "build", "nyala.exe")


def child_env(dll_dir):
    env = dict(os.environ)
    env["PATH"] = os.path.join(ENG, dll_dir) + os.pathsep + env.get("PATH", "")
    return env


def start_nyala_serve(port):
    log = open(os.path.join(OUTDIR, f"nyala-serve-{port}.log"), "wb")
    p = subprocess.Popen(
        [NYALA_EXE, "--ggml-dir", os.path.join(ENG, "runtime", "ggml"), "serve", "--device", "cpu", "-t", "2", "-c", "1024", "-b", "64",
         "-m", "models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf", "--port", str(port)],
        stdout=log, stderr=subprocess.STDOUT, cwd=ENG, env=child_env("runtime/ggml"),
    )
    if not wait_http(f"http://127.0.0.1:{port}/health", 120):
        kill_tree(p)
        raise RuntimeError("nyala serve did not start")
    return p, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    reps = args.reps
    results = []
    seeds = [100 + i for i in range(reps)]
    print(f"out: {OUTDIR}  reps={reps}  baseline vram: {nvidia_used_mib()} MiB")

    # ---------------- nyala serve API ----------------
    p_ny, log_ny = start_nyala_serve(8094)
    ny = "http://127.0.0.1:8094"
    try:
        # warmup (starts sd-server subprocess and loads the image model)
        w, g, png = nyala_run(ny, PROMPT, 512, 512, 1)
        open(os.path.join(OUTDIR, "nyala_512.png"), "wb").write(png)
        print(f"nyala warmup 512: wall {w:.2f}s gen {g:.2f}s")

        sampler = VramSampler(); sampler.start()
        rows = [nyala_run(ny, PROMPT, 512, 512, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("nyala_api_512", rows), "peak_vram_mib": sampler.peak})

        w, g, png = nyala_run(ny, PROMPT, 1024, 1024, 2)
        open(os.path.join(OUTDIR, "nyala_1024.png"), "wb").write(png)
        print(f"nyala warmup 1024: wall {w:.2f}s gen {g:.2f}s")
        sampler = VramSampler(); sampler.start()
        rows = [nyala_run(ny, PROMPT, 1024, 1024, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("nyala_api_1024", rows), "peak_vram_mib": sampler.peak})

        # reference edit 512x512 (use the generated image)
        ref_b64 = base64.b64encode(open(os.path.join(OUTDIR, "nyala_512.png"), "rb").read()).decode()
        w, g, png_e = nyala_run(ny, "make it a night scene with a full moon", 512, 512, 7, edit_b64=ref_b64)
        open(os.path.join(OUTDIR, "nyala_edit_512.png"), "wb").write(png_e)
        rows = [nyala_run(ny, "make it a night scene with a full moon", 512, 512, s, edit_b64=ref_b64)[:2] for s in seeds[:2]]
        results.append(summarize("nyala_api_edits_512", rows))

        # high resolution: 1536x1536 (default sage2++ attention)
        w, g, png = nyala_run(ny, PROMPT, 1536, 1536, 2)
        open(os.path.join(OUTDIR, "nyala_1536.png"), "wb").write(png)
        print(f"nyala warmup 1536: wall {w:.2f}s gen {g:.2f}s")
        sampler = VramSampler(); sampler.start()
        rows = [nyala_run(ny, PROMPT, 1536, 1536, s)[:2] for s in seeds[:2]]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("nyala_api_1536", rows), "peak_vram_mib": sampler.peak})
    finally:
        kill_tree(p_ny); log_ny.close()
    time.sleep(1.5)
    print("after nyala: vram", nvidia_used_mib(), "MiB")

    # ---------------- sd-server direct (startup model) ----------------
    p_sd, log_sd = start_sd_server(8095, startup_model=True)
    sd = "http://127.0.0.1:8095"
    try:
        w, g, png = sd_direct_run(sd, PROMPT, 512, 512, 1)
        open(os.path.join(OUTDIR, "sd_direct_512.png"), "wb").write(png)
        print(f"direct warmup 512: wall {w:.2f}s gen {g:.2f}s")
        sampler = VramSampler(); sampler.start()
        rows = [sd_direct_run(sd, PROMPT, 512, 512, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("sd_server_direct_512", rows), "peak_vram_mib": sampler.peak})

        sd_direct_run(sd, PROMPT, 1024, 1024, 2)
        sampler = VramSampler(); sampler.start()
        rows = [sd_direct_run(sd, PROMPT, 1024, 1024, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("sd_server_direct_1024", rows), "peak_vram_mib": sampler.peak})

        rows = [sd_direct_run(sd, PROMPT, 512, 512, s, with_model=True)[:2] for s in seeds]
        results.append(summarize("sd_server_direct_select_512", rows))

        ref_b64 = base64.b64encode(open(os.path.join(OUTDIR, "sd_direct_512.png"), "rb").read()).decode()
        sd_direct_run(sd, "make it a night scene with a full moon", 512, 512, 7, ref_b64=ref_b64)
        rows = [sd_direct_run(sd, "make it a night scene with a full moon", 512, 512, s, ref_b64=ref_b64)[:2] for s in seeds[:2]]
        results.append(summarize("sd_server_direct_edit_512", rows))
    finally:
        kill_tree(p_sd); log_sd.close()
    time.sleep(1.5)
    print("after direct: vram", nvidia_used_mib(), "MiB")

    # ---------------- sd-server direct with the same sage2++ kernel ----------------
    p_sg, log_sg = start_sd_server(8096, startup_model=True, attn="sage2++")
    sg = "http://127.0.0.1:8096"
    try:
        sd_direct_run(sg, PROMPT, 512, 512, 1)
        sampler = VramSampler(); sampler.start()
        rows = [sd_direct_run(sg, PROMPT, 512, 512, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("sd_server_direct_sage_512", rows), "peak_vram_mib": sampler.peak})
        sd_direct_run(sg, PROMPT, 1024, 1024, 2)
        sampler = VramSampler(); sampler.start()
        rows = [sd_direct_run(sg, PROMPT, 1024, 1024, s)[:2] for s in seeds]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("sd_server_direct_sage_1024", rows), "peak_vram_mib": sampler.peak})
        sd_direct_run(sg, PROMPT, 1536, 1536, 2)
        sampler = VramSampler(); sampler.start()
        rows = [sd_direct_run(sg, PROMPT, 1536, 1536, s)[:2] for s in seeds[:2]]
        sampler.stop_ev.set(); sampler.join()
        results.append({**summarize("sd_server_direct_sage_1536", rows), "peak_vram_mib": sampler.peak})
    finally:
        kill_tree(p_sg); log_sg.close()
    time.sleep(1.5)
    print("after direct sage: vram", nvidia_used_mib(), "MiB")

    # ---------------- cold one-shot: nyala image CLI vs sd-cli ----------------
    for mode in ("nyala_cli_cold_512", "sd_cli_cold_512", "sd_cli_cold_sage_512"):
        rows = []
        for i, s in enumerate(seeds[:2]):
            out = os.path.join(OUTDIR, f"{mode}_{i}.png")
            sampler = VramSampler(); sampler.start()
            t0 = time.time()
            env = child_env("runtime/ggml")
            if mode.startswith("nyala"):
                cmd = [NYALA_EXE, "--ggml-dir", os.path.join(ENG, "runtime", "ggml"), "image", "--recipe", "flux2-klein-4b", "-p", PROMPT,
                       "--width", "512", "--height", "512", "--seed", str(s), "-o", out]
            else:
                env = child_env(SD)
                cmd = [os.path.join(SD, "sd-cli.exe"), "--diffusion-model", os.path.join(MODEL_DIR, DIFF),
                       "--llm", os.path.join(MODEL_DIR, LLM), "--vae", os.path.join(MODEL_DIR, VAE),
                       "-p", PROMPT, "--cfg-scale", "1.0", "--steps", "4", "--sampling-method", "euler",
                       "-W", "512", "-H", "512", "-s", str(s), "-o", out, "--preview", "none"]
                if mode.endswith("sage_512"):
                    cmd += ["--attn-type", "sage2++"]
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=ENG, env=env, timeout=600)
            wall = time.time() - t0
            sampler.stop_ev.set(); sampler.join()
            if r.returncode != 0 or not os.path.exists(out):
                print(f"{mode} FAILED rc={r.returncode}: {r.stdout.decode(errors='replace')[-400:]}")
                continue
            rows.append((wall, 0.0))
            if i == 0:
                results.append({"name": mode + "_single", "wall_s": round(wall, 3), "peak_vram_mib": sampler.peak, "rc": r.returncode})
        if rows:
            results.append(summarize(mode, rows))
        time.sleep(1.5)
        print(f"{mode}: {[round(r[0],2) for r in rows]}s vram {nvidia_used_mib()} MiB")

    data = {"stamp": STAMP, "device": subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).decode().strip(),
            "reps": reps, "results": results}
    open(os.path.join(OUTDIR, "results.json"), "w").write(json.dumps(data, indent=2))
    print("\n=== summary (seconds, median) ===")
    for r in results:
        if "wall_median_s" in r:
            gen = f" gen={r['gen_median_s']:.3f}" if r.get("gen_median_s") else ""
            vram = f" peak_vram={r['peak_vram_mib']}MiB" if r.get("peak_vram_mib") else ""
            print(f"{r['name']:34s} wall={r['wall_median_s']:.3f}{gen}{vram}  reps={r['wall_all_s']}")
        else:
            print(f"{r['name']:34s} wall={r.get('wall_s')}s peak_vram={r.get('peak_vram_mib')}MiB")
    print("saved", os.path.join(OUTDIR, "results.json"))


if __name__ == "__main__":
    main()
