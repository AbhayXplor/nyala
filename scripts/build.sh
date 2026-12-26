#!/usr/bin/env bash
# Build nyala with the project-local MinGW-w64 toolchain (w64devkit).
# Usage: scripts/build.sh [output.exe]
set -euo pipefail
ENG="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$ENG/toolchain/w64devkit/bin/g++.exe}"
OUT="${1:-$ENG/build/nyala.exe}"
mkdir -p "$ENG/build"

if [ ! -x "$CXX" ]; then
    echo "error: compiler not found at $CXX" >&2
    exit 1
fi

"$CXX" -O2 -std=c++17 \
    -finput-charset=UTF-8 -fno-strict-aliasing \
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers \
    -I "$ENG/reference/llama_b13656_mix/ggml_include" \
    -I "$ENG/reference/llama_b13656_mix/include" \
    -I "$ENG/src" \
    "$ENG/src/ggml_env.cpp" \
    "$ENG/src/model.cpp" \
    "$ENG/src/tokenizer.cpp" \
    "$ENG/src/engine.cpp" \
    "$ENG/src/serve.cpp" \
    "$ENG/src/main.cpp" \
    -o "$OUT" \
    -L "$ENG/runtime/ggml" -lllama -lggml -lggml-base \
    -lws2_32 \
    -static-libgcc -static-libstdc++

echo "built $OUT"
