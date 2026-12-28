#!/usr/bin/env bash
# Build nyala with the project-local MinGW-w64 toolchain (w64devkit).
# Compiles each source file to build/obj/ in parallel and only recompiles
# objects that are older than their source or nyala.h.
# Usage: scripts/build.sh [output.exe]
set -euo pipefail
ENG="$(cd "$(dirname "$0")/.." && pwd)"
CXX="${CXX:-$ENG/toolchain/w64devkit/bin/g++.exe}"
OUT="${1:-$ENG/build/nyala.exe}"
OBJ="$ENG/build/obj"
mkdir -p "$ENG/build" "$OBJ"

if [ ! -x "$CXX" ]; then
    echo "error: compiler not found at $CXX" >&2
    echo "       Put w64devkit in toolchain/w64devkit/ (see README Installation)." >&2
    exit 1
fi
for lib in libllama.dll.a libggml.dll.a libggml-base.dll.a; do
    if [ ! -f "$ENG/runtime/ggml/$lib" ]; then
        echo "error: pinned runtime import library not found: runtime/ggml/$lib" >&2
        echo "       Put the b13656-mix-68a3149 layout (DLLs and lib*.dll.a) in runtime/ggml/ (see README Installation)." >&2
        exit 1
    fi
done

CXXFLAGS=(-O2 -std=c++17 -finput-charset=UTF-8 -fno-strict-aliasing
          -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
          -I "$ENG/reference/llama_b13656_mix/ggml_include"
          -I "$ENG/reference/llama_b13656_mix/include"
          -I "$ENG/src")
SRCS=(ggml_env.cpp model.cpp tokenizer.cpp engine.cpp auto.cpp serve.cpp image.cpp storage.cpp main.cpp)

JOBS="${NYALA_BUILD_JOBS:-4}"
declare -a PIDS=()
declare -a OBJS=()
for s in "${SRCS[@]}"; do
    src="$ENG/src/$s"
    obj="$OBJ/${s%.cpp}.o"
    OBJS+=("$obj")
    if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ] || [ "$ENG/src/nyala.h" -nt "$obj" ] || [ "$ENG/src/ui_html.h" -nt "$obj" ]; then
        "$CXX" "${CXXFLAGS[@]}" -c "$src" -o "$obj" &
        PIDS+=($!)
        if [ "${#PIDS[@]}" -ge "$JOBS" ]; then
            wait "${PIDS[0]}"
            PIDS=("${PIDS[@]:1}")
        fi
    fi
done
for pid in "${PIDS[@]}"; do wait "$pid"; done

"$CXX" "${OBJS[@]}" -o "$OUT" \
    -L "$ENG/runtime/ggml" -lllama -lggml -lggml-base \
    -lws2_32 -lole32 -lwindowscodecs -lshlwapi -luuid \
    -static-libgcc -static-libstdc++

echo "built $OUT"
