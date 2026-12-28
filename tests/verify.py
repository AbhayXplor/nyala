#!/usr/bin/env python3
"""Correctness checks for nyala against llama.cpp (same ggml runtime bundle).

For each model / device / prompt:
  * greedy text (24 tokens) from nyala vs llama-completion
  * last-prompt-token logits from nyala vs llama.cpp (ref_logits tool):
    max abs diff, mean abs diff, KLD(llama || nyala), argmax agreement

Raw outputs and binary logits are stored under tests/results/<timestamp>/ and
summary metrics in results.json. Failures are preserved, not hidden.
"""
import datetime
import json
import math
import os
import pathlib
import struct
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
REFLOG = ROOT / "build" / "ref_logits.exe"
LLAMA_DIR = pathlib.Path(os.environ.get("NYALA_LLAMA_DIR", str(ROOT / "runtime" / "llama")))
LLAMA_COMPLETION = LLAMA_DIR / "llama-completion.exe"
GGML_DIR = ROOT / "runtime" / "ggml"
N_PREDICT = 24
THREADS = 6
CTX = 1024
BATCH = 64

CASES = [
    ("qwen3-0.6b-Q4_K_M", "models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return"]),
    ("qwen3-0.6b-Q8_0", "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf", ["cpu", "cuda"],
     ["The capital of France is"]),
    ("granite-3.1-3b-a800m-Q4_K_M", "models/granite-3.1-3b-a800m/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "Q: What is 2+2?\nA:"]),
    ("llama-3.2-1b-Q4_K_M", "models/llama-3.2-1b/Llama-3.2-1B-Instruct-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return"]),
    ("qwen2-0.5b-Q4_K_M", "models/qwen2-0.5b/Qwen2-0.5B-Instruct-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return"]),
    ("gemma3-1b-Q4_K_M", "models/gemma-3-1b/gemma-3-1b-it-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return",
      # ~870 tokens (> 768 ring rows, fits the 1024-token test context):
      # exercises the sliding-window ring cache wrap.
      "The quick brown fox jumps over the lazy dog. " * 60 + "Question: what colour is the sky? Answer:"]),
    ("gemma2-2b-Q4_K_M", "models/gemma-2-2b/gemma-2-2b-it-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return"]),
    ("olmo2-1b-Q4_K_M", "models/olmo2-1b/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf", ["cpu", "cuda"],
     ["The capital of France is", "def add(a, b):\n    return"]),
]


def env_for_tools():
    e = os.environ.copy()
    e["PATH"] = str(GGML_DIR) + os.pathsep + str(LLAMA_DIR) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML_DIR)
    return e


def run(cmd, timeout=240, stdin_devnull=False):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=env_for_tools(), timeout=timeout,
                           stdin=subprocess.DEVNULL if stdin_devnull else None)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as ex:
        return -999, (ex.stdout or b"").decode("utf-8", "replace") if isinstance(ex.stdout, bytes) else (ex.stdout or ""), "TIMEOUT"


def norm_text(s):
    return s.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")


def load_logits(path):
    with open(path, "rb") as f:
        n = struct.unpack("<I", f.read(4))[0]
        data = f.read(n * 4)
    import array
    a = array.array("f")
    a.frombytes(data)
    return a


def log_softmax(v, n):
    m = max(v[:n])
    e = [math.exp(x - m) for x in v[:n]]
    z = sum(e)
    return [math.log(x / z) for x in e]


def main():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = ROOT / "tests" / "results" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    ref_txt = {}
    ref_log = {}

    for name, model_rel, devices, prompts in CASES:
        model = str(ROOT / model_rel)
        for pi, prompt in enumerate(prompts):
            for dev in devices:
                tag = f"{name}_{dev}_p{pi}"
                rec = {"model": name, "device": dev, "prompt_index": pi, "prompt": prompt}

                # 1) nyala
                logits_nyala = outdir / f"{tag}_nyala_logits.bin"
                cmd = [str(NYALA), "--ggml-dir", str(GGML_DIR), "--device", dev, "-t", str(THREADS), "-c", str(CTX), "-b", str(BATCH),
                       "generate", "-m", model, "-p", prompt, "-n", str(N_PREDICT), "--temp", "0", "--flash-attn", "1",
                       "--logits-out", str(logits_nyala)]
                rc, out, err = run(cmd)
                (outdir / f"{tag}_nyala.txt").write_text(out.strip("\n"), encoding="utf-8")
                (outdir / f"{tag}_nyala.err").write_text(err, encoding="utf-8")
                rec["nyala_rc"] = rc
                rec["nyala_text"] = norm_text(out)
                rec["nyala_stats"] = next((l.strip() for l in err.splitlines() if l.startswith("[stats]")), "")

                # 2) llama-completion greedy text
                key_txt = (name, dev, pi)
                if key_txt not in ref_txt:
                    cmd = [str(LLAMA_COMPLETION), "-no-cnv", "-m", model, "-p", prompt, "-n", str(N_PREDICT), "--temp", "0", "--seed", "1",
                           "-ngl", "0" if dev == "cpu" else "99", "-c", str(CTX), "-b", str(BATCH), "--no-display-prompt"]
                    if dev == "cpu":
                        # -ngl 0 still allows CUDA op-offload; force pure CPU.
                        cmd += ["-dev", "none"]
                    rc2, out2, err2 = run(cmd, stdin_devnull=True)
                    (outdir / f"{tag}_llama.txt").write_text(out2.strip("\n"), encoding="utf-8")
                    (outdir / f"{tag}_llama.err").write_text(err2, encoding="utf-8")
                    ref_txt[key_txt] = (rc2, norm_text(out2))
                rc2, ref_text = ref_txt[key_txt]
                rec["llama_rc"] = rc2
                rec["llama_text"] = ref_text

                # text comparison
                it, lt = rec["nyala_text"], rec["llama_text"]
                pre = 0
                while pre < len(it) and pre < len(lt) and it[pre] == lt[pre]:
                    pre += 1
                rec["text_exact"] = (it == lt)
                rec["text_prefix_chars"] = pre

                # 3) logits reference (llama.cpp)
                key_log = (name, dev, pi)
                if key_log not in ref_log:
                    ref_bin = outdir / f"{tag}_llama_logits.bin"
                    cmd = [str(REFLOG), model, prompt, "0" if dev == "cpu" else "99", str(ref_bin), str(CTX), str(THREADS)]
                    rc3, out3, err3 = run(cmd, stdin_devnull=True)
                    ref_log[key_log] = (rc3, ref_bin if ref_bin.exists() else None, err3)
                rc3, ref_bin, err3 = ref_log[key_log]
                rec["ref_logits_rc"] = rc3
                if rc3 == 0 and ref_bin and logits_nyala.exists():
                    a = load_logits(logits_nyala)   # nyala
                    b = load_logits(ref_bin)         # llama.cpp
                    n = min(len(a), len(b))
                    rec["n_vocab"] = n
                    rec["logits_maxdiff"] = max(abs(a[i] - b[i]) for i in range(n))
                    rec["logits_meandiff"] = sum(abs(a[i] - b[i]) for i in range(n)) / n
                    rec["argmax_nyala"] = max(range(n), key=lambda i: a[i])
                    rec["argmax_llama"] = max(range(n), key=lambda i: b[i])
                    rec["argmax_match"] = rec["argmax_nyala"] == rec["argmax_llama"]
                    la = log_softmax(b, n)
                    lb = log_softmax(a, n)
                    # KLD(llama || nyala)
                    s = 0.0
                    for i in range(n):
                        if la[i] > -50.0:
                            s += math.exp(la[i]) * (la[i] - lb[i])
                    rec["kld_llama_nyala"] = s
                    # pass criteria: CUDA must be very close; CPU is informational (ggml CPU vs CUDA differ too)
                    if dev == "cuda":
                        rec["status"] = "PASS" if (s <= 0.01 and rec["argmax_match"] and (rec["text_exact"] or pre >= 12)) else "FAIL"
                    else:
                        rec["status"] = "INFO" if s <= 0.1 else "WARN"
                else:
                    rec["status"] = "ERROR"
                results.append(rec)
                print(f"{tag:45s} rc={rc} llama_rc={rc2} status={rec.get('status')} "
                      f"text_exact={rec.get('text_exact')} prefix={rec.get('text_prefix_chars')} "
                      f"maxdiff={rec.get('logits_maxdiff', float('nan')):.5f} "
                      f"KLD={rec.get('kld_llama_nyala', float('nan')):.6f} "
                      f"argmax={rec.get('argmax_match')}", flush=True)

    summary = {
        "timestamp": stamp,
        "n_predict": N_PREDICT,
        "cases": results,
        "n_pass": sum(1 for r in results if r.get("status") == "PASS"),
        "n_fail": sum(1 for r in results if r.get("status") in ("FAIL", "ERROR")),
        "n_info": sum(1 for r in results if r.get("status") == "INFO"),
        "n_warn": sum(1 for r in results if r.get("status") == "WARN"),
    }
    (outdir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # latest pointer
    (ROOT / "tests" / "results" / "latest.txt").write_text(str(outdir), encoding="utf-8")
    print(f"\nSummary: pass={summary['n_pass']} fail={summary['n_fail']} info={summary['n_info']} warn={summary['n_warn']} -> {outdir}")
    return 1 if summary["n_fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
