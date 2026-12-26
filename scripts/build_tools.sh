#!/usr/bin/env bash
# Build the test helper tools (reference logits dumper).
set -euo pipefail
ENG="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$ENG/toolchain/w64devkit/bin/g++.exe}"
mkdir -p "$ENG/build"

"$CXX" -O2 -std=c++17 \
    -I "$ENG/reference/llama_b13656_mix/ggml_include" \
    -I "$ENG/reference/llama_b13656_mix/include" \
    "$ENG/tools/ref_logits.cpp" \
    -o "$ENG/build/ref_logits.exe" \
    -L "$ENG/runtime/ggml" -lllama -lggml -lggml-base \
    -static-libgcc -static-libstdc++

echo "built $ENG/build/ref_logits.exe"
