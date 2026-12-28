#!/usr/bin/env python3
"""Reproducible benchmark: nyala vs llama.cpp (llama-bench) on the same machine.

Test shapes:
  * nyala: synthetic 256-token prompt, 64 generated tokens (-b 256, -c 1024, flash attention on),
    warm-up before timing, median of 3 runs. `bench` uses the same token id generator each run.
  * llama-bench: -p 256 -n 64 -r 3, threads 6. CPU uses `-dev none`: with
    `-ngl 0` llama-bench still offloads matmuls to CUDA through op-offload, so
    that row is NOT a pure CPU measurement. CUDA uses `-ngl 99`.

Raw outputs and results.json are written to bench/results/<timestamp>/; summary.md has the table.
"""
import datetime
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
LLAMA_DIR = pathlib.Path(os.environ.get("NYALA_LLAMA_DIR", str(ROOT / "runtime" / "llama")))
LLAMA_BENCH = LLAMA_DIR / "llama-bench.exe"
GGML_DIR = ROOT / "runtime" / "ggml"
THREADS = 6
CTX = 1024
BATCH = 256
PP = 256
TG = 64
REPS = 3

MODELS = [
    ("qwen3-0.6b-Q4_K_M", "models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf"),
    ("qwen3-0.6b-Q8_0", "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf"),
    ("granite-3.1-3b-a800m-Q4_K_M", "models/granite-3.1-3b-a800m/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf"),
    ("llama-3.2-1b-Q4_K_M", "models/llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf"),
    ("qwen2-0.5b-Q4_K_M", "models/qwen2-0.5b/Qwen2-0.5B-Instruct-Q4_K_M.gguf"),
]


def env_for_tools():
    e = os.environ.copy()
    e["PATH"] = str(GGML_DIR) + os.pathsep + str(LLAMA_DIR) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML_DIR)
    return e


def run(cmd, timeout=300):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=env_for_tools(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def parse_llama_bench(text):
    out = {}
    for line in text.splitlines():
        line = line.replace("\r", "")
        if "pp256" in line:
            m = re.findall(r"([0-9]+\.[0-9]+)\s*±", line)
            if m:
                out["pp256"] = float(m[0])
        elif "tg64" in line:
            m = re.findall(r"([0-9]+\.[0-9]+)\s*±", line)
            if m:
                out["tg64"] = float(m[0])
    return out


def main():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "bench" / "results" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []

    for name, model_rel in MODELS:
        model = str(ROOT / model_rel)
        # ---------------- nyala ----------------
        configs = [("cpu", 1), ("cuda", 1)]
        if name.startswith("qwen3-0.6b-Q4"):
            configs += [("cpu", 0), ("cuda", 0)]  # flash attention on/off comparison
        for dev, fa in configs:
            runs = []
            for r in range(REPS):
                cmd = [str(NYALA), "--ggml-dir", str(GGML_DIR), "--device", dev, "-t", str(THREADS), "-c", str(CTX), "-b", str(BATCH),
                       "bench", "-m", model, "--bench-tokens", str(PP), "-n", str(TG), "--flash-attn", str(fa), "--json"]
                rc, out, err = run(cmd)
                (outdir / f"nyala_{name}_{dev}_fa{fa}_r{r}.json").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8")
                js = None
                for line in out.splitlines():
                    line = line.strip()
                    if line.startswith("{"):
                        try:
                            js = json.loads(line)
                        except Exception:
                            pass
                if js:
                    runs.append(js)
            row = {"engine": "nyala", "model": name, "device": dev, "flash_attn": fa, "runs": runs}
            if runs:
                row["prefill_tps"] = statistics.median(x["prefill_tps"] for x in runs)
                row["decode_tps"] = statistics.median(x["decode_tps"] for x in runs)
                row["prefill_ms"] = statistics.median(x["prefill_ms"] for x in runs)
                row["decode_ms"] = statistics.median(x["decode_ms"] for x in runs)
                row["load_ms"] = statistics.median(x["load_ms"] for x in runs)
                row["weights_mib"] = runs[0]["weights_mib"]
                row["kv_mib"] = runs[0]["kv_mib"]
                row["prompt_tokens"] = runs[0]["prompt_tokens"]
                row["gen_tokens"] = runs[0]["gen_tokens"]
            rows.append(row)
            print(f"nyala {name:30s} {dev:4s} fa={fa} pp={row.get('prefill_tps', float('nan')):8.1f} tg={row.get('decode_tps', float('nan')):7.1f}", flush=True)

        # ---------------- llama.cpp ----------------
        for dev in ("cpu", "cuda"):
            ngl = "0" if dev == "cpu" else "99"
            cmd = [str(LLAMA_BENCH), "-m", model, "-ngl", ngl, "-t", str(THREADS), "-p", str(PP), "-n", str(TG), "-r", "3"]
            if dev == "cpu":
                # Disable CUDA devices entirely: -ngl 0 alone still lets llama.cpp
                # run host-weight matmuls on the GPU (op-offload).
                cmd[1:1] = ["-dev", "none"]
            rc, out, err = run(cmd)
            (outdir / f"llama_bench_{name}_{dev}.txt").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8")
            parsed = parse_llama_bench(out)
            row = {"engine": "llama.cpp (llama-bench)", "model": name, "device": dev, "flash_attn": 1, "rc": rc,
                   "prefill_tps": parsed.get("pp256"), "decode_tps": parsed.get("tg64")}
            rows.append(row)
            print(f"llama  {name:30s} {dev:4s} pp={row.get('prefill_tps') or float('nan'):8.1f} tg={row.get('decode_tps') or float('nan'):7.1f}", flush=True)

    # ratios
    def find(engine, model, dev, fa=1):
        for r in rows:
            if r["engine"].startswith(engine) and r["model"] == model and r["device"] == dev and r.get("flash_attn", 1) == fa:
                return r
        return None

    lines = ["# Benchmark results " + stamp, "",
             f"Hardware: this laptop (RTX 4060 Laptop 8GB, i7-13620H). Threads={THREADS}, ctx={CTX}, batch={BATCH}, pp={PP}, tg={TG}, median of {REPS}.",
             "nyala: synthetic token prompt, flash attention on unless noted, warm-up before timing.",
             "llama.cpp: llama-bench, same pp/tg sizes; CPU row uses -dev none (pure CPU, no CUDA op-offload), CUDA row uses -ngl 99.", "",
             "| model | device | engine | flash | prefill tok/s | decode tok/s | nyala/llama prefill | nyala/llama decode |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for name, _ in MODELS:
        for dev in ("cpu", "cuda"):
            inf = find("nyala", name, dev, 1)
            ref = find("llama", name, dev, 1)
            if inf:
                lines.append(f"| {name} | {dev} | nyala | 1 | {inf.get('prefill_tps', 0):.1f} | {inf.get('decode_tps', 0):.1f} | "
                             f"{(inf['prefill_tps'] / ref['prefill_tps']):.2f}x | {(inf['decode_tps'] / ref['decode_tps']):.2f}x |" if ref and ref.get("prefill_tps") else
                             f"| {name} | {dev} | nyala | 1 | {inf.get('prefill_tps', 0):.1f} | {inf.get('decode_tps', 0):.1f} | n/a | n/a |")
            if ref:
                lines.append(f"| {name} | {dev} | llama.cpp | 1 | {ref['prefill_tps']:.1f} | {ref['decode_tps']:.1f} | 1.00x | 1.00x |")
            if name.startswith("qwen3-0.6b-Q4"):
                inf0 = find("nyala", name, dev, 0)
                if inf0:
                    lines.append(f"| {name} | {dev} | nyala | 0 | {inf0.get('prefill_tps', 0):.1f} | {inf0.get('decode_tps', 0):.1f} | - | - |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (outdir / "results.json").write_text(json.dumps({"timestamp": stamp, "rows": rows}, indent=2), encoding="utf-8")
    (ROOT / "bench" / "results" / "latest.txt").write_text(str(outdir), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {outdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
