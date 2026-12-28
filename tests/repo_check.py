#!/usr/bin/env python3
"""Release guardrails for the repository.

Checks that tracked files exclude binaries/weights, that Markdown and HTML
links resolve to files in the repository, that required release assets exist,
that the Apache-2.0 licence and NOTICE are present, and that the version
string is consistent across code, README and CHANGELOG.
"""
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse

ROOT = Path(__file__).resolve().parents[1]
FAILURES = []

REQUIRED = [
    "README.md",
    "LICENSE",
    "NOTICE",
    "SECURITY.md",
    "CONTRIBUTING.md",
    "CHANGELOG.md",
    "docs/ATTRIBUTION.md",
    "docs/CLI.md",
    "docs/DESIGN.md",
    "docs/IMAGE.md",
    "docs/NAMING.md",
    "docs/RELEASE_CHECKLIST.md",
    "docs/RESULTS.md",
    "assets/nyala-logo.svg",
    "assets/nyala-logo.png",
    "assets/screenshot-chat.png",
    "assets/screenshot-image.png",
    "assets/screenshot-system.png",
    ".github/workflows/ci.yml",
]

FORBIDDEN_DIRS = (
    "runtime/",
    "toolchain/",
    "third_party/",
    "models/",
    "build/",
    "logs/",
    "tests/results/",
    "bench/results/",
    "reference/llama.cpp/",
)
FORBIDDEN_EXTS = {
    ".gguf", ".ggml", ".safetensors", ".exe", ".dll", ".lib", ".a",
    ".so", ".dylib", ".o", ".obj", ".pyc", ".pem", ".key",
}
SKIP_SCHEMES = ("http://", "https://", "mailto:", "data:", "#", "tel:")


def fail(message):
    FAILURES.append(message)


def tracked_files():
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "-z"]
        ).decode("utf-8")
    except (OSError, subprocess.CalledProcessError) as exc:
        fail(f"could not list tracked files with git: {exc}")
        return []
    return [p for p in out.split("\0") if p]


def check_tracked(files):
    for f in files:
        if f.startswith(".env") or f.startswith(FORBIDDEN_DIRS):
            fail(f"tracked file should not be committed: {f}")
        if Path(f).suffix.lower() in FORBIDDEN_EXTS:
            fail(f"tracked binary or weight should not be committed: {f}")


def strip_code(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"~~~.*?~~~", "", text, flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    return text


def check_links(path):
    text = strip_code(path.read_text(encoding="utf-8"))
    targets = []
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", text):
        targets.append(m.group(1).strip().split()[0].strip("<>"))
    for m in re.finditer(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", text, re.I):
        targets.append(m.group(1).strip())
    for target in targets:
        if not target or target.startswith(SKIP_SCHEMES):
            continue
        target = target.split("#", 1)[0].split("?", 1)[0]
        target = urllib.parse.unquote(target)
        if not target:
            continue
        resolved = (path.parent / target).resolve()
        try:
            resolved.relative_to(ROOT)
        except ValueError:
            fail(f"{path.relative_to(ROOT)}: link leaves the repository: {target}")
            continue
        if not resolved.exists():
            fail(f"{path.relative_to(ROOT)}: broken link: {target}")


def check_version():
    model_cpp = (ROOT / "src" / "model.cpp").read_text(encoding="utf-8")
    m = re.search(r'const char\* version\(\)\s*\{\s*return\s*"([^"]+)"', model_cpp)
    if not m:
        fail("src/model.cpp: version() string not found")
        return
    version = m.group(1)
    for rel in ("README.md", "CHANGELOG.md"):
        if version not in (ROOT / rel).read_text(encoding="utf-8"):
            fail(f"{rel}: version string {version} is not mentioned")


def check_license():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        fail("LICENSE: expected Apache License 2.0 text")
    for rel in ("README.md", "CONTRIBUTING.md", "docs/ATTRIBUTION.md", "NOTICE"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        if "Apache" not in text:
            fail(f"{rel}: expected Apache 2.0 licence mention")
    ref_license = (ROOT / "reference" / "llama_b13656_mix" / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in ref_license or "The ggml authors" not in ref_license:
        fail("reference/llama_b13656_mix/LICENSE: third-party MIT notice was changed")


def main():
    files = tracked_files()
    check_tracked(files)
    for rel in REQUIRED:
        if not (ROOT / rel).is_file():
            fail(f"required release file missing: {rel}")
    docs = [ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
    docs += sorted((ROOT / "docs").glob("*.md"))
    for path in docs:
        if path.is_file():
            check_links(path)
    check_version()
    check_license()

    if FAILURES:
        print("REPO CHECK FAIL")
        for item in FAILURES:
            print(" -", item)
        return 1
    print(f"REPO CHECK PASS ({len(files)} tracked files, {len(docs)} docs checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
