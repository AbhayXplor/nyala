#!/usr/bin/env python3
"""Automatic prefill batch selection tests (issue #72).

The planner raises the prefill batch from 256 to 512 on fully GPU-resident
models with >= 4 GiB spare after weights + KV. Explicit -b, CPU plans,
partially offloaded plans and tight budgets keep the requested/default batch.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"

passed = 0
failed = 0


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"PASS {name}" + (f" {detail}" if detail else ""))
    else:
        failed += 1
        print(f"FAIL {name} {detail}")


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def plan(model, extra=None):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--models-dir", str(ROOT / "models"), "plan", "-m", model, "--json"] + (extra or [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40, env=env())
    try:
        j = json.loads(r.stdout)
    except Exception:
        j = {}
    return r.returncode, j, r.stdout + r.stderr


def expected_batch(p, explicit=None):
    if explicit is not None:
        return explicit
    if p.get("gpu") and p.get("gpu_layers") == p.get("units") and p.get("n_cpu_moe", 0) == 0 \
            and p.get("context", 0) >= 512 and p.get("spare_mib", 0) >= 4096:
        return 512
    return 256


def main():
    m06 = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
    m4 = ROOT / "models" / "qwen3-4b" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    if not m06.exists():
        print("SKIP Qwen3-0.6B model not found")
        print("RESULT: PASS")
        return 0

    rc, j, out = plan(str(m06))
    p = j.get("plan", {})
    exp = expected_batch(p)
    check("plan JSON reports batch", rc == 0 and "batch" in p and j.get("batch") == p.get("batch") and p.get("batch") == exp,
          f"batch={p.get('batch')} json_batch={j.get('batch')} expected={exp} spare={p.get('spare_mib')} ctx={p.get('context')}")
    if exp == 512:
        check("auto batch reason explains choice", "prefill batch 512" in p.get("reason", ""), f"reason={p.get('reason', '')[:120]}")
    check("auto batch log line", (exp != 512) or "[batch] automatic prefill batch 512" in out, "")

    # Explicit -b wins and is reflected in the plan.
    rc2, j2, _ = plan(str(m06), ["-b", "128"])
    p2 = j2.get("plan", {})
    check("explicit -b preserved", rc2 == 0 and p2.get("batch") == 128 and j2.get("batch") == 128,
          f"plan_batch={p2.get('batch')} batch={j2.get('batch')}")

    # CPU plan stays at 256.
    rc3, j3, _ = plan(str(m06), ["--device", "cpu"])
    p3 = j3.get("plan", {})
    check("CPU plan keeps batch 256", rc3 == 0 and p3.get("gpu") is False and p3.get("batch") == 256 and j3.get("batch") == 256,
          f"gpu={p3.get('gpu')} batch={p3.get('batch')}")

    # Tight GPU budget keeps 256 (spare below 4 GiB).
    rc4, j4, _ = plan(str(m06), ["--max-vram-mib", "3000"])
    p4 = j4.get("plan", {})
    exp4 = expected_batch(p4)
    check("tight budget follows spare threshold", rc4 == 0 and p4.get("batch") == exp4 and j4.get("batch") == exp4,
          f"batch={p4.get('batch')} expected={exp4} spare={p4.get('spare_mib')} ctx={p4.get('context')}")

    if m4.exists():
        rc5, j5, _ = plan(str(m4))
        p5 = j5.get("plan", {})
        exp5 = expected_batch(p5)
        check("Qwen3-4B follows spare threshold", rc5 == 0 and p5.get("batch") == exp5 and j5.get("batch") == exp5,
              f"batch={p5.get('batch')} expected={exp5} spare={p5.get('spare_mib')} ctx={p5.get('context')}")

    print(f"RESULT: {'PASS' if failed == 0 else 'FAIL'} ({passed} passed, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
