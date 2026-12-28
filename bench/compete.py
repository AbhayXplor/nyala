#!/usr/bin/env python3
"""Competitive benchmark: nyala vs llama.cpp (llama-bench) vs Ollama (API).

All engines run the same GGUF weights when available on the machine:
  * qwen3:0.6b (Ollama) == models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf
  * gemma3:1b (Ollama)  == models/gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf

Shapes: prompt ~256 tokens (pp) and 64 generated tokens (tg), greedy
(temperature 0), threads 6, context 4096, full GPU (CUDA) and pure CPU.
Each engine is run with its own defaults for batching/flash-attention, so the
table shows "what a user gets out of the box" at the same context and weights.
Ollama is driven through its HTTP API (127.0.0.1:11434); its timing fields
prompt_eval_duration / eval_duration give prefill / decode tok/s.

Usage: python bench/compete.py [--models qwen3,gemma3] [--reps 3]
"""
import argparse
import datetime
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
def find_llama_dir():
    """Prefer the project-local llama.cpp runtime, then NYALA_LLAMA_DIR, then
    the historical research folder outside the project."""
    cands = []
    if os.environ.get("NYALA_LLAMA_DIR"):
        cands.append(pathlib.Path(os.environ["NYALA_LLAMA_DIR"]))
    cands += [ROOT / "runtime" / "llama", ROOT.parent / "work" / "runtime" / "unsloth_b13656"]
    for c in cands:
        if (c / "llama-bench.exe").exists():
            return c
    return cands[0]


LLAMA_DIR = find_llama_dir()
LLAMA_BENCH = LLAMA_DIR / "llama-bench.exe"
GGML_DIR = ROOT / "runtime" / "ggml"
OLLAMA = "http://127.0.0.1:11434"
THREADS = 6
CTX = 4096
BATCH = 256
PP = 256
TG = 64

CASES = [
    ("qwen3-0.6b-Q4_K_M", "qwen3", "models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf", "qwen3:0.6b"),
    ("gemma3-1b-Q4_K_M", "gemma3", "models/gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf", "gemma3:1b"),
]

PROMPT = ("The quick brown fox jumps over the lazy dog near the river bank. "
          "In a quiet town, engineers measure tokens per second to compare inference engines. ") * 12


def env_for_tools():
    e = os.environ.copy()
    e["PATH"] = str(GGML_DIR) + os.pathsep + str(LLAMA_DIR) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML_DIR)
    return e


def run(cmd, timeout=420):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env_for_tools(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def parse_llama_bench(text):
    out = {}
    for line in text.splitlines():
        line = line.replace("\r", "")
        if "pp256" in line:
            m = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)", line)
            if m:
                out["pp256"] = float(m[0])
        elif "tg64" in line:
            m = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)", line)
            if m:
                out["tg64"] = float(m[0])
    return out


def http_json(path, body=None, timeout=300):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(OLLAMA + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ollama_ps():
    try:
        return http_json("/api/ps", None, timeout=10).get("models", [])
    except Exception:
        return []


def ollama_unload():
    try:
        http_json("/api/generate", {"model": "", "keep_alive": 0})
    except Exception:
        pass
    for m in ollama_ps():
        try:
            http_json("/api/generate", {"model": m["name"], "keep_alive": 0, "prompt": ""})
        except Exception:
            pass
    for _ in range(30):
        if not ollama_ps():
            return
        time.sleep(0.5)


def ollama_bench(tag, cpu, reps):
    opts = {"temperature": 0, "num_ctx": CTX, "seed": 1, "num_predict": TG}
    if cpu:
        opts["num_gpu"] = 0
    # load + warm-up
    http_json("/api/generate", {"model": tag, "prompt": "hi", "stream": False,
                                "options": {"temperature": 0, "num_ctx": CTX, "num_predict": 1, "num_gpu": 0 if cpu else 999},
                                "keep_alive": "10m"})
    ps = ollama_ps()
    size = ps[0].get("size", 0) if ps else 0
    proc = ""
    for m in ps:
        if m.get("name", "").startswith(tag.split(":")[0]):
            size = m.get("size", 0)
            proc = f"{m.get('size_vram', 0) / max(1, size) * 100:.0f}% GPU"
    runs = []
    for rep in range(reps):
        # Unique prefix per run so llama-server's prompt cache cannot reuse KV
        # rows (otherwise prompt_eval_count/duration become cache-hit numbers).
        prompt = f"Session {time.time_ns()} {rep}: " + PROMPT
        r = http_json("/api/generate", {"model": tag, "prompt": prompt, "stream": False,
                                        "options": opts, "keep_alive": "10m"})
        pp_n = r.get("prompt_eval_count", 0)
        pp_d = r.get("prompt_eval_duration", 0) / 1e9
        tg_n = r.get("eval_count", 0)
        tg_d = r.get("eval_duration", 0) / 1e9
        runs.append({"prefill_tps": pp_n / pp_d if pp_d > 0 else None,
                     "decode_tps": tg_n / tg_d if tg_d > 0 else None,
                     "prompt_tokens": pp_n, "gen_tokens": tg_n,
                     "load_ms": r.get("load_duration", 0) / 1e6,
                     "total_ms": r.get("total_duration", 0) / 1e6})
    return {"runs": runs, "size": size, "processor": proc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="qwen3,gemma3")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--devices", default="cuda,cpu")
    ap.add_argument("--batch", type=int, default=0, help="nyala prefill batch; 0 = automatic plan (default: batch 512 when spare >= 4 GiB)")
    args = ap.parse_args()
    want = set(args.models.split(","))
    devices = args.devices.split(",")
    if not NYALA.exists():
        print(f"error: {NYALA} not found (build first: bash scripts/build.sh)")
        return 2
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "bench" / "results" / (stamp + "_compete")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, key, model_rel, tag in CASES:
        if key not in want:
            continue
        model = str(ROOT / model_rel)
        if not pathlib.Path(model).exists():
            print(f"SKIP {name}: model file not found: {model}")
            continue
        for dev in devices:
            cpu = dev == "cpu"
            # Free any Ollama model before measuring nyala, so all engines see
            # the same free GPU memory and automatic planning is not affected
            # by a left-over Ollama child process.
            ollama_unload()
            # ---------------- nyala ----------------
            runs = []
            for _ in range(args.reps):
                cmd = [str(NYALA), "--ggml-dir", str(GGML_DIR), "--device", dev, "-t", str(THREADS),
                       "-c", str(CTX)]
                if args.batch > 0:
                    cmd += ["-b", str(args.batch)]
                cmd += ["bench", "-m", model, "--bench-tokens", str(PP), "-n", str(TG), "--temp", "0", "--json"]
                rc, out, err = run(cmd)
                (outdir / f"nyala_{name}_{dev}_{len(runs)}.txt").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8")
                js = None
                for line in out.splitlines():
                    if line.strip().startswith("{"):
                        try:
                            js = json.loads(line)
                        except Exception:
                            pass
                if js:
                    runs.append(js)
            row = {"engine": "nyala", "model": name, "device": dev, "runs": runs}
            if runs:
                row["prefill_tps"] = statistics.median(r["prefill_tps"] for r in runs)
                row["decode_tps"] = statistics.median(r["decode_tps"] for r in runs)
                row["weights_mib"] = runs[0]["weights_mib"]
                row["kv_mib"] = runs[0]["kv_mib"]
                row["context"] = runs[0]["context"]
            rows.append(row)
            print(f"nyala    {name:22s} {dev:4s} pp={row.get('prefill_tps', float('nan')):8.1f} tg={row.get('decode_tps', float('nan')):7.1f}", flush=True)

            # ---------------- llama.cpp ----------------
            # Prefill: llama-bench pp256 from depth 0. Decode: llama-bench tg64
            # with -d 256 so decode starts at the same depth as nyala's bench
            # (which prefills 256 tokens first). Separate runs because -d also
            # changes the prefill test.
            if not LLAMA_BENCH.exists():
                print(f"SKIP llama.cpp {name} {dev}: llama-bench.exe not found at {LLAMA_BENCH}", flush=True)
                rows.append({"engine": "llama.cpp", "model": name, "device": dev, "error": "llama-bench.exe not found"})
            else:
                def llama_run(extra, suffix):
                    cmd = [str(LLAMA_BENCH), "-m", model, "-t", str(THREADS), "-fa", "1", "-r", str(args.reps)] + extra
                    if cpu:
                        cmd[1:1] = ["-dev", "none", "-ngl", "0"]
                    else:
                        cmd[1:1] = ["-ngl", "99"]
                    rc2, out2, err2 = run(cmd)
                    (outdir / f"llama_{name}_{dev}_{suffix}.txt").write_text(out2 + "\n--- stderr ---\n" + err2, encoding="utf-8")
                    return rc2, out2
                rc, out_pp = llama_run(["-p", str(PP), "-n", "0"], "pp")
                rc2, out_tg = llama_run(["-p", "1", "-n", str(TG), "-d", str(PP)], "tg")
                pp_parsed = parse_llama_bench(out_pp)
                tg_parsed = parse_llama_bench(out_tg)
                tg_key = "tg64d"
                tg_val = None
                for line in out_tg.splitlines():
                    if "tg64" in line:
                        mm = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)", line)
                        if mm:
                            tg_val = float(mm[0])
                row = {"engine": "llama.cpp", "model": name, "device": dev, "rc": rc,
                       "prefill_tps": pp_parsed.get("pp256"), "decode_tps": tg_val}
                rows.append(row)
                print(f"llama    {name:22s} {dev:4s} pp={row.get('prefill_tps') or float('nan'):8.1f} tg={row.get('decode_tps') or float('nan'):7.1f}", flush=True)

            # ---------------- ollama ----------------
            try:
                res = ollama_bench(tag, cpu, args.reps)
                (outdir / f"ollama_{name}_{dev}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                ok = [r for r in res["runs"] if r["prefill_tps"]]
                row = {"engine": "ollama", "model": name, "device": dev,
                       "prefill_tps": statistics.median(r["prefill_tps"] for r in ok) if ok else None,
                       "decode_tps": statistics.median(r["decode_tps"] for r in ok) if ok else None,
                       "size_bytes": res["size"], "processor": res["processor"],
                       "prompt_tokens": ok[0]["prompt_tokens"] if ok else None,
                       "load_ms": ok[-1]["load_ms"] if ok else None}
                rows.append(row)
                print(f"ollama   {name:22s} {dev:4s} pp={row.get('prefill_tps') or float('nan'):8.1f} tg={row.get('decode_tps') or float('nan'):7.1f} ({res['processor']})", flush=True)
            except Exception as ex:
                print(f"ollama   {name:22s} {dev:4s} ERROR: {ex}", flush=True)
                rows.append({"engine": "ollama", "model": name, "device": dev, "error": str(ex)})
            ollama_unload()

    # summary
    batch_note = f"-b {args.batch}" if args.batch > 0 else "automatic plan/batch (512 when >= 4 GiB spare), flash attention on"
    lines = ["# Competitive benchmark " + stamp, "",
             f"Hardware: RTX 4060 Laptop 8GB, i7-13620H, 64 GB RAM. Threads={THREADS}, ctx={CTX}, pp~{PP}, tg={TG}, median of {args.reps}.",
             f"nyala: {batch_note}. llama.cpp: llama-bench -fa 1 (its own defaults). Ollama 0.40: HTTP /api/generate, num_ctx 4096, greedy.",
             "Same GGUF weights for all three engines per model; any Ollama model is unloaded before each nyala run.", "",
             "| model | device | engine | prefill tok/s | decode tok/s | nyala/llama pp | nyala/llama tg | nyala/ollama pp | nyala/ollama tg |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def find(engine, name, dev):
        return next((r for r in rows if r["engine"] == engine and r["model"] == name and r["device"] == dev), None)
    for name, key, _, _ in CASES:
        if key not in want:
            continue
        for dev in devices:
            n = find("nyala", name, dev)
            l = find("llama.cpp", name, dev)
            o = find("ollama", name, dev)
            if not n or not n.get("prefill_tps"):
                continue
            def ratio(a, b):
                return f"{a / b:.2f}x" if a and b else "n/a"
            lines.append(f"| {name} | {dev} | nyala | {n['prefill_tps']:.1f} | {n['decode_tps']:.1f} | "
                         f"{ratio(n['prefill_tps'], (l or {}).get('prefill_tps'))} | {ratio(n['decode_tps'], (l or {}).get('decode_tps'))} | "
                         f"{ratio(n['prefill_tps'], (o or {}).get('prefill_tps'))} | {ratio(n['decode_tps'], (o or {}).get('decode_tps'))} |")
            for eng, r in (("llama.cpp", l), ("ollama", o)):
                if r and r.get("prefill_tps"):
                    extra = f" | {r.get('processor', '')}" if eng == "ollama" else ""
                    lines.append(f"| {name} | {dev} | {eng} | {r['prefill_tps']:.1f} | {r['decode_tps']:.1f} | - | - | - | - |{extra}")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "results.json").write_text(json.dumps({"timestamp": stamp, "rows": rows}, indent=2), encoding="utf-8")
    (ROOT / "bench" / "results" / "latest_compete.txt").write_text(str(outdir), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
