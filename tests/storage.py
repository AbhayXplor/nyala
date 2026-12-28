#!/usr/bin/env python3
"""Shared storage tests: `nyala import` and `nyala dedupe`.

Uses temporary directories on the same NTFS volume:
- import creates a hard link (nlink 2) with no extra copy, accepts --name,
  reports already-linked on repeat, rejects bad names and existing different files.
- dedupe dry-run reports duplicate model files without changing them; --apply
  replaces duplicates with hard links; a second run reports nothing reclaimable.
- runtime dedupe finds identical DLLs across runtime/ggml and runtime/llama.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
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


def run(args, timeout=60):
    cmd = [str(NYALA), "--ggml-dir", str(GGML)] + args
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL, env=env())


def write_blob(path, size, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic pseudo-random bytes, incompressible enough and repeatable.
    chunk = bytes(((i * 131 + seed * 17) & 0xFF) for i in range(65536))
    with open(path, "wb") as f:
        left = size
        while left > 0:
            n = min(left, len(chunk))
            f.write(chunk[:n])
            left -= n


def nlink(p):
    return os.stat(p).st_nlink


def main():
    tmp = Path(tempfile.mkdtemp(prefix="nyala_storage_"))
    try:
        models = tmp / "models"
        models.mkdir()
        src_dir = tmp / "source"
        src = src_dir / "Tiny-Test-Q4_K_M.gguf"
        write_blob(src, 2 * 1024 * 1024 + 123, 1)

        # 1. import via hard link.
        r = run(["--models-dir", str(models), "import", str(src), "--name", "tiny-test", "--json"])
        try:
            ij = json.loads(r.stdout)
        except Exception:
            ij = {}
        dest = models / "tiny-test" / src.name
        check("import creates hard link", r.returncode == 0 and ij.get("method") == "hardlink" and dest.exists()
              and dest.read_bytes() == src.read_bytes() and nlink(dest) == 2 and ij.get("saved_bytes") == src.stat().st_size,
              f"rc={r.returncode} method={ij.get('method')} nlink={nlink(dest) if dest.exists() else 0} err={r.stderr[-100:]!r}")

        # 2. repeat import reports already linked.
        r = run(["--models-dir", str(models), "import", str(src), "--name", "tiny-test", "--json"])
        try:
            ij2 = json.loads(r.stdout)
        except Exception:
            ij2 = {}
        check("repeat import is already linked", r.returncode == 0 and ij2.get("method") == "already" and nlink(dest) == 2,
              f"rc={r.returncode} method={ij2.get('method')}")

        # 3. default folder name is the file name without .gguf; importing from
        # inside the models directory is a no-op.
        r = run(["--models-dir", str(models), "import", str(dest), "--json"])
        try:
            ij3 = json.loads(r.stdout)
        except Exception:
            ij3 = {}
        check("model already inside store is not copied again", r.returncode == 0 and ij3.get("method") == "already",
              f"rc={r.returncode} method={ij3.get('method')}")

        # 4. validation: bad name, non-GGUF, missing source, different content.
        rbad = run(["--models-dir", str(models), "import", str(src), "--name", "../escape"])
        other = src_dir / "conflict" / src.name
        write_blob(other, 1024 * 1024 + 5, 2)
        rdiff = run(["--models-dir", str(models), "import", str(other), "--name", "tiny-test"])
        rmiss = run(["--models-dir", str(models), "import", str(src_dir / "nope.gguf")])
        txt = src_dir / "not-a-model.txt"
        txt.write_text("hello")
        rext = run(["--models-dir", str(models), "import", str(txt)])
        check("import rejects bad inputs without changes",
              rbad.returncode != 0 and "invalid --name" in (rbad.stdout + rbad.stderr)
              and rdiff.returncode != 0 and "different content" in (rdiff.stdout + rdiff.stderr) and dest.exists()
              and rmiss.returncode != 0 and "source file not found" in (rmiss.stdout + rmiss.stderr)
              and rext.returncode != 0 and "supports local .gguf" in (rext.stdout + rext.stderr),
              f"bad={rbad.returncode} diff={rdiff.returncode} miss={rmiss.returncode} ext={rext.returncode}")

        # 5. dedupe models: two identical separate copies -> dry-run, apply, re-run.
        dup_dir = models / "duplicate"
        dup = dup_dir / src.name
        write_blob(dup, src.stat().st_size, 1)  # identical content, separate file
        rd = run(["--models-dir", str(models), "dedupe", "--models", "--json"])
        try:
            dj = json.loads(rd.stdout)
        except Exception:
            dj = {}
        groups = dj.get("groups", [])
        found = any(any(Path(f) == dest or Path(f) == dup for f in g.get("files", [])) for g in groups)
        check("dedupe dry-run reports duplicates", rd.returncode == 0 and dj.get("applied") is False and found
              and dj.get("reclaimable_bytes", 0) >= src.stat().st_size and nlink(dup) == 1,
              f"rc={rd.returncode} groups={len(groups)} reclaim={dj.get('reclaimable_bytes')} nlink_dup={nlink(dup)}")

        ra = run(["--models-dir", str(models), "dedupe", "--models", "--apply", "--json"])
        try:
            aj = json.loads(ra.stdout)
        except Exception:
            aj = {}
        check("dedupe --apply hard-links duplicates", ra.returncode == 0 and aj.get("applied") is True and aj.get("linked", 0) >= 1
              and aj.get("reclaimed_bytes", 0) >= src.stat().st_size and nlink(dup) == 2 and nlink(dest) == 2
              and dup.read_bytes() == dest.read_bytes(),
              f"rc={ra.returncode} linked={aj.get('linked')} reclaimed={aj.get('reclaimed_bytes')} nlink={nlink(dup)}/{nlink(dest)}")

        rr = run(["--models-dir", str(models), "dedupe", "--models", "--apply", "--json"])
        try:
            rj = json.loads(rr.stdout)
        except Exception:
            rj = {}
        check("second dedupe finds nothing extra", rr.returncode == 0 and rj.get("duplicate_files", -1) == 0
              and rj.get("reclaimed_bytes", -1) == 0 and rj.get("already_linked", 0) >= 1,
              f"rc={rr.returncode} dup={rj.get('duplicate_files')} linked={rj.get('already_linked')} reclaimed={rj.get('reclaimed_bytes')}")

        # 6. runtime dedupe across runtime/ggml and runtime/llama.
        rt = tmp / "rt"
        (rt / "ggml").mkdir(parents=True)
        (rt / "llama").mkdir(parents=True)
        (rt / "sd").mkdir(parents=True)
        dll_src = rt / "ggml" / "cudart_test.dll"
        dll_dup = rt / "llama" / "cudart_test.dll"
        dll_sd = rt / "sd" / "cudart_test.dll"
        for p in (dll_src, dll_dup, dll_sd):
            write_blob(p, 512 * 1024 + 7, 9)
        rrd = run(["--models-dir", str(tmp / "empty-models"), "--ggml-dir", str(rt / "ggml"), "dedupe", "--runtime", "--json"])
        try:
            rdj = json.loads(rrd.stdout)
        except Exception:
            rdj = {}
        check("runtime dedupe reports identical DLLs", rrd.returncode == 0 and rdj.get("runtime_scanned") is True
              and rdj.get("duplicate_groups", 0) >= 1 and rdj.get("reclaimable_bytes", 0) >= 2 * (512 * 1024 + 7),
              f"rc={rrd.returncode} groups={rdj.get('duplicate_groups')} reclaim={rdj.get('reclaimable_bytes')}")
        rra = run(["--models-dir", str(tmp / "empty-models"), "--ggml-dir", str(rt / "ggml"), "dedupe", "--runtime", "--apply", "--json"])
        try:
            raj = json.loads(rra.stdout)
        except Exception:
            raj = {}
        check("runtime dedupe --apply links DLLs", rra.returncode == 0 and raj.get("linked", 0) >= 2
              and nlink(dll_src) == 3 and nlink(dll_dup) == 3 and nlink(dll_sd) == 3
              and dll_dup.read_bytes() == dll_src.read_bytes(),
              f"rc={rra.returncode} linked={raj.get('linked')} nlink={nlink(dll_src)}/{nlink(dll_dup)}/{nlink(dll_sd)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"RESULT: {'PASS' if failed == 0 else 'FAIL'} ({passed} passed, {failed} failed)")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
