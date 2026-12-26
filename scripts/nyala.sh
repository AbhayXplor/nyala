#!/usr/bin/env bash
# Launcher: puts the vendored ggml runtime DLLs on PATH and runs nyala.
ENG="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$ENG/runtime/ggml:$PATH"
exec "$ENG/build/nyala.exe" --ggml-dir "$ENG/runtime/ggml" "$@"
