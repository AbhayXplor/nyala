#!/usr/bin/env python3
"""Image low-VRAM CPU offload checks.

Uses the real sd-server and flux2-klein-4b weights in a temporary model store
(junction to models/sd):
1. --image-low-vram on starts sd-server with --offload-to-cpu and
   --backend clip=cpu,vae=cpu; generation succeeds and logs the offload line.
2. --image-low-vram auto on this GPU does not offload when the recipe weights
   (+1 GiB overhead) fit the GPU's total VRAM.
3. A forced memory failure (small --image-max-vram) triggers the reactive
   retry sequence: VAE tiling, then CPU weight offload; a failed offload retry
   does not persist low_vram in the experience store.
4. Invalid --image-low-vram values are rejected.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
SD_SERVER = ROOT / "runtime" / "sd" / "sd-server.exe"
RECIPE = "flux2-klein-4b"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def nyala(args, timeout=180):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6"] + args
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr, time.time() - t0


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def main():
    if not SD_SERVER.exists():
        print("SKIP: runtime/sd/sd-server.exe not found")
        return 0
    if not (ROOT / "models" / "sd").exists():
        print("SKIP: models/sd image files not found")
        return 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="nyala_img_offload_"))
    sd_link = tmp / "sd"
    try:
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(sd_link), str(ROOT / "models" / "sd")], capture_output=True, text=True)
        if r.returncode != 0 or not sd_link.exists():
            print("SKIP: cannot create junction to models/sd:", r.stdout.strip(), r.stderr.strip())
            return 0
        base = ["--models-dir", str(tmp), "image", "--recipe", RECIPE, "-p", "a red fox in snow", "--width", "256", "--height", "256", "--steps", "2", "--seed", "1"]

        # 0. invalid mode is rejected by the CLI parser.
        rc, out, err, _ = nyala(base + ["--image-low-vram", "bogus", "-o", str(ROOT / "logs" / "img_offload_bad.png")])
        check("invalid --image-low-vram rejected", rc != 0 and "--image-low-vram takes auto, on or off" in (out + err),
              f"rc={rc} msg={(out + err).strip()[-90:]!r}")

        # 1. forced CPU offload succeeds and logs the decision.
        outp = ROOT / "logs" / "img_offload_on_test.png"
        if outp.exists():
            outp.unlink()
        rc, out, err, secs = nyala(base + ["--image-low-vram", "on", "-o", str(outp)])
        check("--image-low-vram on generates with CPU offload",
              rc == 0 and outp.exists() and outp.stat().st_size > 1000
              and "[image] low VRAM offload: enabled by --image-low-vram on" in err
              and "weights stay in RAM, text encoder and VAE run on CPU" in err,
              f"rc={rc} secs={secs:.1f} bytes={outp.stat().st_size if outp.exists() else 0}")

        # 2. auto leaves a fitting recipe on the GPU.
        outp2 = ROOT / "logs" / "img_offload_auto_test.png"
        if outp2.exists():
            outp2.unlink()
        rc, out, err, secs = nyala(base + ["--image-low-vram", "auto", "-o", str(outp2)])
        check("auto keeps fitting recipe on GPU without offload",
              rc == 0 and outp2.exists() and outp2.stat().st_size > 1000 and "[image] low VRAM offload" not in err,
              f"rc={rc} secs={secs:.1f} bytes={outp2.stat().st_size if outp2.exists() else 0}")

        # 3. reactive retry sequence after a memory failure.
        outp3 = ROOT / "logs" / "img_offload_cap_test.png"
        if outp3.exists():
            outp3.unlink()
        rc, out, err, secs = nyala(base + ["--steps", "1", "--image-max-vram", "0.5", "-o", str(outp3)])
        exp = tmp / ".cache" / "nyala_experience.json"
        learned = False
        if exp.exists():
            try:
                learned = json.loads(exp.read_text()).get("text") is None and any(e.get("low_vram") is True for e in json.loads(exp.read_text()).get("image", []))
            except Exception:
                learned = False
        check("memory failure retries tiling then CPU offload",
              rc != 0
              and "retrying image with VAE tiling" in err and "retrying image with CPU weight offload" in err
              and "[image] low VRAM offload:" in err and not learned,
              f"rc={rc} secs={secs:.1f} tiling={'retrying image with VAE tiling' in err} offload={'retrying image with CPU weight offload' in err} learned={learned}")
    finally:
        subprocess.run(["cmd", "/c", "rmdir", str(sd_link)], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
        for f in ("img_offload_on_test.png", "img_offload_auto_test.png", "img_offload_cap_test.png", "img_offload_bad.png"):
            p = ROOT / "logs" / f
            if p.exists():
                p.unlink()

    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({len(fails)} failed)")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
