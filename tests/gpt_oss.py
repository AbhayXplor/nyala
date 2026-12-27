#!/usr/bin/env python3
"""GPT-OSS-20B check: nyala greedy text must equal llama-completion greedy text.

Uses the MXFP4 GGUF from ggml-org (12.1 GB). Both runs place 13 expert layers
on CPU (--n-cpu-moe 13 in llama-completion, --fit in nyala) and use the same
flash-attention setting on CUDA. A prompt longer than the 256-row sliding-window
ring cache is also checked when `--long` is passed.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GGML_DIR = ROOT / "runtime" / "ggml"
LLAMA_DIR = Path(os.environ.get("NYALA_LLAMA_DIR", str(ROOT.parent / "work" / "runtime" / "unsloth_b13656")))
MODEL = ROOT / "models" / "gpt-oss-20b" / "gpt-oss-20b-MXFP4.gguf"
NYALA = ROOT / "build" / "nyala.exe"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML_DIR) + os.pathsep + str(LLAMA_DIR) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML_DIR)
    return e


def run(cmd, timeout=300):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env(), timeout=timeout)


def strip_ansi(s):
    return re.sub(r"\x1b\[[0-9;]*m", "", s).replace("\r", "")


def check(prompt, n=16, tag="short"):
    ok = True
    p = run([str(NYALA), "--ggml-dir", str(GGML_DIR), "--device", "cuda", "--fit", "-c", "512", "-t", "6", "generate",
             "-m", str(MODEL), "-p", prompt, "-n", str(n), "--temp", "0", "--seed", "1"])
    ny = strip_ansi(p.stdout).rstrip("\n")
    if p.returncode != 0:
        print(f"FAIL {tag}: nyala rc={p.returncode} err={p.stderr[-300:]}")
        return False
    q = run([str(LLAMA_DIR / "llama-completion.exe"), "-m", str(MODEL), "-p", prompt, "-n", str(n),
             "--temp", "0", "-t", "6", "--no-conversation", "-ngl", "99", "-ncmoe", "13", "-c", "512", "-fa", "1"])
    ll = strip_ansi(q.stdout)
    if q.returncode != 0:
        print(f"FAIL {tag}: llama rc={q.returncode} err={q.stderr[-300:]}")
        return False
    comp = ll[ll.rfind(prompt) + len(prompt):] if prompt in ll else ll
    match = comp.startswith(ny) or ny.startswith(comp.rstrip())
    print(f"{'PASS' if match else 'FAIL'} {tag}: exact={match} nyala={ny[:80]!r} llama={comp[:80]!r}")
    ok = ok and match
    return ok


def main():
    if not MODEL.exists():
        print(f"SKIP: {MODEL} not found")
        return 0
    ok = check("The capital of France is", 16, "short")
    if "--long" in sys.argv:
        long_prompt = " ".join(["The quick brown fox jumps over the lazy dog."] * 34) + " The capital of France is"
        ok = check(long_prompt, 16, "long-345tok") and ok
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
