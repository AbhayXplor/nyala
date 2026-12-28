#!/usr/bin/env bash
# Launcher: puts the vendored ggml runtime DLLs on PATH and runs nyala.
ENG="$(cd "$(dirname "$0")/.." && pwd)"
if [ ! -f "$ENG/build/nyala.exe" ]; then
    echo "error: build/nyala.exe not found; run 'bash scripts/build.sh' first" >&2
    exit 1
fi
export PATH="$ENG/runtime/ggml:$PATH"
exec "$ENG/build/nyala.exe" --ggml-dir "$ENG/runtime/ggml" "$@"
