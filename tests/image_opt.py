#!/usr/bin/env python3
"""Image execution-option tuning and quality-gated selection checks (issue #64).

1. `nyala tune --tune-image --tune-opt linear_i8,spectrum` measures the raw
   baseline plus the requested options at 512x512 4 steps, decodes the PNGs,
   records mean absolute pixel difference vs baseline (0..255), picks the
   fastest option inside the 12/255 quality gate and saves it in the store.
2. `serve --image-opt auto` uses the tuned option: /v1/system.image_selection
   and the log show the chosen linear type / cache mode with its measured diff.
3. `--image-opt quality` forces the raw baseline.
4. Explicit `--image-linear` / `--image-cache-mode` / `--image-cache-option`
   overrides are passed to sd-server (CLI image generation).
5. A tuned option that fails at runtime (injected bogus cache mode) falls back
   to the raw baseline, still returns an image, logs a warning and records the
   option in opt_failed so later starts skip it.
6. Unknown --tune-opt names are rejected with exit code 2.
Usage: python tests/image_opt.py
"""
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
SD_SERVER = ROOT / "runtime" / "sd" / "sd-server.exe"
RECIPE = "flux2-klein-4b"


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


def nyala(args, timeout=300):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "-t", "6"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def request(base, method, path, body=None, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def start_serve(models_dir, logname, extra=None, ready_timeout=120):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    logpath = ROOT / "logs" / logname
    log = open(logpath, "w")
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "--models-dir", str(models_dir)] + \
          (extra or ["--engine-bench", "off"]) + ["serve", "-m", str(QWEN), "--port", str(port)]
    proc = subprocess.Popen(cmd, env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    ok = False
    for _ in range(int(ready_timeout / 0.25)):
        if proc.poll() is not None:
            break
        try:
            st, _ = request(base, "GET", "/health", timeout=1)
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


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def main():
    if not SD_SERVER.exists():
        print("SKIP: runtime/sd/sd-server.exe not found")
        return 0
    if not QWEN.exists() or not (ROOT / "models" / "sd").exists():
        print("SKIP: Qwen3-0.6B or models/sd image files not found")
        return 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="nyala_img_opt_"))
    sd_link = tmp / "sd"
    made_link = False
    try:
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(sd_link), str(ROOT / "models" / "sd")], capture_output=True, text=True)
        made_link = r.returncode == 0 and sd_link.exists()
        if not made_link:
            print("SKIP: cannot create junction to models/sd:", r.stdout.strip(), r.stderr.strip())
            return 0
        print("temp models dir:", tmp)

        # 0. unknown option name is rejected
        rc_bad, out_bad, err_bad = nyala(["--device", "cuda", "--models-dir", str(tmp), "tune", "--tune-image", "--recipe", RECIPE,
                                          "--tune-attn", "sage2++", "--tune-opt", "bogus_opt", "--json"])
        check("unknown --tune-opt is rejected", rc_bad == 2 and "unknown --tune-opt" in (out_bad + err_bad),
              f"rc={rc_bad} msg={(out_bad + err_bad).strip()[-100:]}")

        # 1. tune attention (2 kernels) + execution options (baseline, spectrum, linear_i8)
        rc, out, err = nyala(["--device", "cuda", "--models-dir", str(tmp), "tune", "--tune-image",
                              "--recipe", RECIPE, "--tune-attn", "sage2++,flash", "--tune-opt", "linear_i8,spectrum", "--json"])
        tj = {}
        lines = [l for l in out.splitlines() if l.startswith("{")]
        if lines:
            try:
                tj = json.loads(lines[-1])
            except Exception:
                tj = {}
        opts = tj.get("options", [])
        okopts = {o.get("name"): o for o in opts}
        best_attn = tj.get("best", "")
        tune_ok = rc == 0 and best_attn in ("sage2++", "flash") and tj.get("saved") is True and tj.get("opt_tuned") is True and \
            set(okopts.keys()) == {"baseline", "spectrum", "linear_i8"} and all(o.get("ok") is True for o in opts) and \
            abs(float(okopts["baseline"].get("diff", -1))) < 0.01 and float(okopts["spectrum"].get("diff", 0)) > 0.1 and \
            float(okopts["linear_i8"].get("diff", 0)) > 0.1 and okopts["linear_i8"].get("linear") == "i8" and \
            okopts["spectrum"].get("cache_mode") == "spectrum" and okopts["spectrum"].get("cache_option") == "warmup=2" and \
            okopts["baseline"].get("ms", 0) > 0 and okopts["spectrum"].get("ms", 0) > 0
        check("tune --tune-opt measures baseline, spectrum and linear_i8 with pixel diff", tune_ok,
              f"rc={rc} attn={best_attn} opts={[(o.get('name'), o.get('ok'), round(o.get('ms', 0)), round(o.get('diff', 0), 2)) for o in opts]}")

        qualifying = [o for o in opts if o.get("ok") and o.get("name") != "baseline" and float(o.get("diff", 99)) <= 12.0]
        qualifying.sort(key=lambda o: o.get("ms", 1e9))
        expected = qualifying[0]["name"] if qualifying else "baseline"
        exp_opt = okopts.get(expected, {})
        auto_ok = tj.get("auto_opt") == expected and (expected == "baseline" or float(exp_opt.get("diff", 99)) <= 12.0)
        check("tune picks fastest option inside the 12/255 quality gate", auto_ok,
              f"auto_opt={tj.get('auto_opt')} expected={expected} qualifying={[(o.get('name'), round(o.get('ms', 0)), round(o.get('diff', 0), 2)) for o in qualifying]}")
        if not qualifying:
            print("NOTE: no tuned option passed the 12/255 gate on this run; serve auto would stay on baseline")

        cache = pathlib.Path(tj.get("cache", ""))
        store = json.loads(cache.read_text()) if cache.exists() else {}
        entries = store.get("image", [])
        ent = entries[0] if entries else {}
        store_ok = len(entries) == 1 and ent.get("recipe") == RECIPE and ent.get("opt_tuned") is True and len(ent.get("opts", [])) == 3 and \
            ent.get("opt_failed") == [] and all("diff" in o and "ms" in o for o in ent.get("opts", []))
        check("tune saves execution options in the experience store", store_ok,
              f"entries={len(entries)} opt_tuned={ent.get('opt_tuned')} opts={[o.get('name') for o in ent.get('opts', [])]} failed={ent.get('opt_failed')}")

        # 2. serve --image-opt auto uses the tuned option
        proc, log, base, ok, logpath = start_serve(tmp, "img_opt_serve1.log", ["--engine-bench", "off", "--image-opt", "auto"])
        try:
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 256, "height": 256, "steps": 1, "seed": 1}
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            st3, body3 = request(base, "GET", "/v1/system")
            isel = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = ok and st2 == 200 and '"b64_json"' in gbody and isel.get("opt_name") == expected and isel.get("opt_level") == "auto" and \
                isel.get("opt_source") == ("tuned" if expected != "baseline" else "baseline") and \
                isel.get("linear") == ("i8" if exp_opt.get("linear") == "i8" else "raw") and isel.get("cache_mode", "") == exp_opt.get("cache_mode", "") and \
                isel.get("cache_option", "") == exp_opt.get("cache_option", "") and (expected == "baseline" or float(isel.get("opt_diff", 0)) > 0.1) and \
                ("[image] execution: " + expected + " (source=" + ("tuned" if expected != "baseline" else "baseline") + ")") in logtxt
            check("serve auto uses tuned execution option from store", oks,
                  f"expected={expected} after={isel.get('opt_name')}/{isel.get('opt_source')} "
                  f"linear={isel.get('linear')} cache={isel.get('cache_mode')}({isel.get('cache_option')}) diff={isel.get('opt_diff')} ms={isel.get('opt_ms')} gen={st2}")
        finally:
            stop(proc, log)

        # 3. --image-opt quality forces raw baseline
        proc, log, base, ok, logpath = start_serve(tmp, "img_opt_serve2.log", ["--engine-bench", "off", "--image-opt", "quality"])
        try:
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 256, "height": 256, "steps": 1, "seed": 1}
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            st3, body3 = request(base, "GET", "/v1/system")
            isel = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = ok and st2 == 200 and '"b64_json"' in gbody and isel.get("opt_name") == "baseline" and isel.get("opt_source") == "baseline" and \
                isel.get("opt_level") == "quality" and isel.get("linear") == "raw" and isel.get("cache_mode", "") == "" and \
                "[image] execution: baseline (source=baseline)" in logtxt and "quality level uses the raw baseline" in logtxt
            check("--image-opt quality forces raw baseline", oks,
                  f"opt={isel.get('opt_name')}/{isel.get('opt_source')} level={isel.get('opt_level')} linear={isel.get('linear')} cache={isel.get('cache_mode')} gen={st2}")
        finally:
            stop(proc, log)

        # 4. explicit overrides on CLI image generation
        outp = ROOT / "logs" / "img_opt_override.png"
        if outp.exists():
            outp.unlink()
        rc4, out4, err4 = nyala(["--device", "cuda", "--models-dir", str(tmp), "image",
                                 "--recipe", RECIPE, "-p", "a red fox in snow", "--width", "256", "--height", "256", "--steps", "4", "--seed", "1",
                                 "--image-linear", "i8", "--image-cache-mode", "spectrum", "--image-cache-option", "warmup=2", "-o", str(outp)])
        txt4 = out4 + err4
        override_ok = rc4 == 0 and outp.exists() and outp.stat().st_size > 1000 and \
            "[image] execution: user (source=user): linear=i8 cache=spectrum(warmup=2)" in txt4
        check("explicit --image-linear/--image-cache-mode overrides reach sd-server", override_ok,
              f"rc={rc4} bytes={outp.stat().st_size if outp.exists() else 0} log=" +
              " | ".join(l for l in txt4.splitlines() if "[image] execution" in l or "error" in l.lower())[-200:])

        # 5. runtime fallback: inject a bogus cache mode as the fastest tuned option
        if cache.exists():
            store = json.loads(cache.read_text())
            for e in store.get("image", []):
                if e.get("recipe") == RECIPE:
                    e["opts"] = [o for o in e.get("opts", []) if o.get("name") != "bogus_cache"]
                    e["opts"].append({"name": "bogus_cache", "linear": "", "cache_mode": "bogus_mode", "cache_option": "", "ok": True, "ms": 0.1, "diff": 0.5, "error": ""})
                    e["opt_failed"] = []
            cache.write_text(json.dumps(store))
        proc, log, base, ok, logpath = start_serve(tmp, "img_opt_serve3.log", ["--engine-bench", "off", "--image-opt", "auto"])
        try:
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 256, "height": 256, "steps": 2, "seed": 1}
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            st3, body3 = request(base, "GET", "/v1/system")
            isel = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            fbk_ok = ok and st2 == 200 and '"b64_json"' in gbody and \
                isel.get("opt_name") == "baseline" and isel.get("opt_source") == "fallback" and isel.get("linear") == "raw" and \
                "bogus_cache" in isel.get("opt_failed", []) and ("execution option 'bogus_cache' failed" in logtxt or "execution option 'bogus_cache' could not start" in logtxt) and \
                "[image] execution: baseline (source=fallback)" in logtxt
            check("failed tuned option falls back to raw baseline and is remembered", fbk_ok,
                  f"after={isel.get('opt_name')}/{isel.get('opt_source')} "
                  f"failed={isel.get('opt_failed')} gen={st2} log_fallback={'could not start' in logtxt or 'failed, retrying' in logtxt}")
        finally:
            stop(proc, log)
        store = json.loads(cache.read_text()) if cache.exists() else {}
        ent = next((e for e in store.get("image", []) if e.get("recipe") == RECIPE), {})
        check("failed option is saved in the store opt_failed list", "bogus_cache" in ent.get("opt_failed", []),
              f"opt_failed={ent.get('opt_failed')}")

        print("RESULT:", "PASS" if not fails else "FAIL")
        return 0 if not fails else 1
    finally:
        if made_link:
            subprocess.run(["cmd", "/c", "rmdir", str(sd_link)], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
