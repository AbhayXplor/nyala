#!/usr/bin/env python3
"""Smart image method selection checks (issue #60).

1. `nyala engines [--json]` lists the text/image engines, optimization methods
   and experience-store entries.
2. `nyala tune --tune-image --tune-attn ...` benchmarks attention kernels on a
   small image, picks the fastest working kernel, remembers failed kernels
   (sage3 is expected to fail on sm_89) and writes the image experience entry.
3. `serve --image-attn auto` resolves the tuned kernel from the store, starts
   sd-server with it (log + /v1/system.image_selection) and generates.
4. A kernel marked failed in the store is skipped on the next start: auto picks
   the fastest tuned kernel that is not marked failed.
5. A learned VAE tiling threshold from the store is honored: images above it
   auto-enable tiling and the log shows it.
Usage: python tests/smart_image.py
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


def nyala(args, timeout=240):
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
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="nyala_smart_img_"))
    sd_link = tmp / "sd"
    made_link = False
    try:
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(sd_link), str(ROOT / "models" / "sd")], capture_output=True, text=True)
        made_link = r.returncode == 0 and sd_link.exists()
        if not made_link:
            print("SKIP: cannot create junction to models/sd:", r.stdout.strip(), r.stderr.strip())
            return 0
        print("temp models dir:", tmp)

        # 1. engines --json
        rc, out, err = nyala(["--models-dir", str(tmp), "--device", "cuda", "engines", "--json"])
        ej = {}
        lines = [l for l in out.splitlines() if l.startswith("{")]
        if lines:
            try:
                ej = json.loads(lines[-1])
            except Exception:
                ej = {}
        te = ej.get("text", {})
        im = ej.get("image", {})
        ex = ej.get("experience", {})
        ok = rc == 0 and "nyala" in te.get("builtin", "") and te.get("llama_cpp", {}).get("found") is True and \
            im.get("sd_server", {}).get("found") is True and "sage2++" in im.get("attn_kernels", []) and \
            "sage2++" in im.get("tune_candidates", []) and "path" in ex and ex.get("text_count") == 0 and ex.get("image_count") == 0
        check("engines --json lists engines, methods and store", ok, f"rc={rc} text={list(te.keys())} image={list(im.keys())} exp={list(ex.keys())}")

        # 2. tune image (limited candidate set for speed; sage3 expected to fail)
        rc, out, err = nyala(["--device", "cuda", "--models-dir", str(tmp), "tune", "--tune-image", "--recipe", RECIPE, "--tune-attn", "sage2++,sage3,flash", "--tune-opt", "off", "--json"])
        tj = {}
        lines = [l for l in out.splitlines() if l.startswith("{")]
        if lines:
            try:
                tj = json.loads(lines[-1])
            except Exception:
                tj = {}
        cands = {c.get("attn"): c for c in tj.get("candidates", [])}
        best = tj.get("best", "")
        tune_ok = rc == 0 and best in ("sage2++", "flash") and len(cands) == 3 and cands.get(best, {}).get("ok") is True and \
            cands.get("sage3", {}).get("ok") is False and "sage3" in tj.get("failed_attn", []) and tj.get("saved") is True
        check("tune --tune-image benchmarks, picks fastest, records failed kernel", tune_ok,
              f"rc={rc} best={best} ms={tj.get('ms', 0):.0f} failed={tj.get('failed_attn')} cands=" +
              ",".join(f"{k}:{'ok' if v.get('ok') else 'fail'}" for k, v in cands.items()))
        cache = pathlib.Path(tj.get("cache", ""))
        store = json.loads(cache.read_text()) if cache.exists() else {}
        store_mtime = cache.stat().st_mtime if cache.exists() else 0
        entries = store.get("image", [])
        ent = entries[0] if entries else {}
        check("tune writes image experience entry", len(entries) == 1 and ent.get("recipe") == RECIPE and ent.get("tuned") is True and
              ent.get("attn") == best and "sage3" in ent.get("failed_attn", []) and ent.get("tiling_learned") is False,
              f"entries={len(entries)} attn={ent.get('attn')} tuned={ent.get('tuned')} failed={ent.get('failed_attn')}")
        # human `nyala engines` shows the learned image entry
        rc2, out2, err2 = nyala(["--models-dir", str(tmp), "--device", "cuda", "engines"])
        check("engines human output shows learned image entry", rc2 == 0 and "image " + RECIPE in out2 and ("attn=" + best) in out2 and "sage3" in out2,
              f"rc={rc2}")

        # 3. serve auto uses the tuned kernel
        proc, log, base, ok, logpath = start_serve(tmp, "smart_img_serve1.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sj = json.loads(body) if st == 200 else {}
            isel = sj.get("image_selection", {})
            pre_ok = ok and isel.get("requested") == "auto" and isel.get("active") == "auto"
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 512, "height": 512, "steps": 1, "seed": 1}
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            ok2 = st2 == 200 and '"b64_json"' in gbody
            st3, body3 = request(base, "GET", "/v1/system")
            isel2 = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = pre_ok and ok2 and isel2.get("active") == best and isel2.get("source") == "tuned" and isel2.get("tuned") is True and \
                ("[image] attention: " + best + " (source=tuned)") in logtxt and "sage3" in isel2.get("failed_attn", [])
            check("serve auto uses tuned kernel from store", oks,
                  f"before={isel.get('active')}/{isel.get('source')} after={isel2.get('active')}/{isel2.get('source')} gen={st2} tuned={best}")
        finally:
            stop(proc, log)

        # 4. failure memory: mark the tuned kernel failed -> auto skips it
        if cache.exists():
            store = json.loads(cache.read_text())
            for e in store.get("image", []):
                if e.get("recipe") == RECIPE:
                    if best not in e.setdefault("failed_attn", []):
                        e["failed_attn"].append(best)
            cache.write_text(json.dumps(store))
        other_ok = [c for c in tj.get("candidates", []) if c.get("ok") and c.get("attn") != best]
        other_ok.sort(key=lambda c: c.get("ms", 1e9))
        expected = other_ok[0]["attn"] if other_ok else "auto"
        proc, log, base, ok, logpath = start_serve(tmp, "smart_img_serve2.log")
        try:
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 256, "height": 256, "steps": 1, "seed": 1}
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            st3, body3 = request(base, "GET", "/v1/system")
            isel = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = ok and st2 == 200 and '"b64_json"' in gbody and isel.get("active") != best and isel.get("active") == expected and \
                isel.get("source") == "tuned" and best in isel.get("failed_attn", []) and "sage3" in isel.get("failed_attn", []) and \
                ("[image] attention: " + expected + " (source=tuned)") in logtxt
            check("failed kernel is skipped on next start", oks,
                  f"active={isel.get('active')} source={isel.get('source')} expected={expected} failed={isel.get('failed_attn')} gen={st2}")
        finally:
            stop(proc, log)

        # 5. learned tiling threshold is honored (inject a small learned threshold)
        if cache.exists():
            store = json.loads(cache.read_text())
            for e in store.get("image", []):
                if e.get("recipe") == RECIPE:
                    e["failed_attn"] = [f for f in e.get("failed_attn", []) if f != best]
                    e["tiling_over_px"] = 100000
                    e["tiling_learned"] = True
            cache.write_text(json.dumps(store))
        proc, log, base, ok, logpath = start_serve(tmp, "smart_img_serve3.log")
        try:
            gen_body = {"model": RECIPE, "prompt": "a red fox in snow", "width": 512, "height": 512, "steps": 1, "seed": 1, "vae_tiling": False}
            # vae_tiling False explicitly disables tiling; omit it here so auto applies.
            gen_body.pop("vae_tiling")
            st2, gbody = request(base, "POST", "/v1/images/generations", gen_body) if ok else (0, "")
            st3, body3 = request(base, "GET", "/v1/system")
            isel = json.loads(body3).get("image_selection", {}) if st3 == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = ok and st2 == 200 and '"b64_json"' in gbody and isel.get("tiling_learned") is True and abs(float(isel.get("tiling_over_px", 0)) - 100000) < 1 and \
                isel.get("active") == best and "[image] VAE tiling on for 512x512 (auto)" in logtxt
            check("learned VAE tiling threshold is honored", oks,
                  f"tiling_over_px={isel.get('tiling_over_px')} learned={isel.get('tiling_learned')} active={isel.get('active')} gen={st2} log_tile={'VAE tiling on' in logtxt}")
        finally:
            stop(proc, log)

        print("RESULT:", "PASS" if not fails else "FAIL")
        return 0 if not fails else 1
    finally:
        if made_link:
            subprocess.run(["cmd", "/c", "rmdir", str(sd_link)], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
