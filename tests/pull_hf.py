#!/usr/bin/env python3
"""Hugging Face pull checks (network; skips cleanly when offline).

Uses the public tree API for a small model repository and --dry-run so no
weights are downloaded:
1. QUANT matching is token-exact: Q4_XS must not match IQ4_XS (and lists the
   available .gguf files when nothing matches).
2. IQ4_XS selects only the IQ4_XS file.
3. Q4_K_M selects only the Q4_K_M file.
4. Direct URL and recipe dry-runs list the planned downloads.
5. Unknown catalog name without hf:// fails clearly.
"""
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
REPO = "unsloth/Qwen3-0.6B-GGUF"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def pull(args, timeout=90):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "pull"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env(), stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout + p.stderr


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def main():
    if not NYALA.exists():
        print("SKIP: nyala.exe not built")
        return 0
    rc, out = pull([f"hf://{REPO}:Q4_XS", "--dry-run"])
    if "cannot list" in out or "Could not resolve host" in out or "Failed to connect" in out:
        print("SKIP: Hugging Face API not reachable")
        return 0
    check("non-matching Q4_XS (not inside IQ4_XS) is rejected with file list",
          rc == 1 and "no .gguf file matching quant 'Q4_XS'" in out and ".gguf files in" in out and "IQ4_XS.gguf" in out,
          f"rc={rc} tail={out.strip()[-150:]!r}")
    rc, out = pull([f"hf://{REPO}:IQ4_XS", "--dry-run"])
    check("IQ4_XS selects only the IQ4_XS file",
          rc == 0 and out.count("would download") == 1 and "Qwen3-0.6B-IQ4_XS.gguf" in out,
          f"rc={rc} downloads={out.count('would download')} tail={out.strip()[-120:]!r}")
    rc, out = pull([f"hf://{REPO}:Q4_K_M", "--dry-run"])
    check("Q4_K_M selects only the Q4_K_M file",
          rc == 0 and out.count("would download") == 1 and "Qwen3-0.6B-Q4_K_M.gguf" in out and "IQ4" not in out,
          f"rc={rc} downloads={out.count('would download')} tail={out.strip()[-120:]!r}")
    rc, out = pull(["hf://mradermacher/Llama-3.2-1B-Instruct-abliterated-GGUF:Q4_K_M", "--dry-run"])
    check("uncensored HF repo dry-run lists quant files",
          rc == 0 and "would download" in out and "Q4_K_M" in out,
          f"rc={rc} tail={out.strip()[-150:]!r}")
    rc, out = pull(["flux2-klein-4b", "--dry-run"])
    check("recipe dry-run plans all files without downloading",
          rc == 0 and out.count("would download") == 3 and "dry run: 3 image file(s)" in out,
          f"rc={rc} tail={out.strip()[-120:]!r}")
    rc, out = pull(["https://example.com/model-Q4_K_M.gguf", "--dry-run"])
    check("direct URL dry-run", rc == 0 and "would download" in out and "model-Q4_K_M.gguf" in out, f"rc={rc}")
    rc, out = pull(["hf://badrepo"])
    check("invalid hf target fails clearly", rc != 0, f"rc={rc}")

    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({len(fails)} failed)")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
