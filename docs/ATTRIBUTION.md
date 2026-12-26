# Third-party components and attribution

`nyala` uses the following components. Nothing here is modified except where
noted. Licences of bundled binaries are kept beside them.

## ggml and llama.cpp runtime (MIT)

* **ggml** (https://github.com/ggml-org/ggml) and **llama.cpp**
  (https://github.com/ggml-org/llama.cpp), MIT licence.
* Prebuilt Windows runtime bundle: llama.cpp `b13656-mix-68a3149`
  (Unsloth fork tag `b13656-mix-68a3149`, source commit `29136d488`), variant
  `cuda12-portable`, built 2026-12-24. See `runtime/ggml/BUILD_INFO.txt`,
  `runtime/ggml/THIRD_PARTY_LICENSES.txt`, `runtime/ggml/UNSLOTH_PREBUILT_INFO.json`.
* Files copied from that bundle into `runtime/ggml/`: `ggml.dll`, `ggml-base.dll`,
  `ggml-cuda.dll`, the `ggml-cpu-*.dll` variant set (haswell, alderlake, etc.),
  `llama.dll`, `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`,
  plus generated import libraries (`lib*.dll.a`) and `.def` files.
* Headers copied from tag `b13656-mix-68a3149` into
  `reference/llama_b13656_mix/{include,ggml_include}` so that structs passed to
  the prebuilt DLL have matching layout (e.g. `llama_context_params` has
  `defrag_thold`). The source tarball of that tag was used only for reading.
* `reference/llama.cpp/` is an upstream llama.cpp `b13656` checkout for reading
  implementation details (not linked).

What nyala reuses from these binaries:
* ggml tensor ops, backends (CPU variants, CUDA), scheduler, and backend loaders.
* llama.cpp vocabulary tokenization and chat templates through `llama.dll`
  (`vocab_only` model load). All weight loading, hyper-parameters, KV cache,
  graph construction, scheduling, sampling, CLI and HTTP API are nyala's own.
* `tools/ref_logits.cpp` is a test oracle that uses llama.cpp's full model and
  context API to dump reference logits.

## Toolchain

* **w64devkit** 2.12.1 (https://github.com/skeeto/w64devkit), with GCC, binutils,
  MinGW-w64 and make. See licences inside `toolchain/w64devkit/`.
* **cmake** Python wheel vendored under `toolchain/pylibs` (not used by the
  current build script).

## Models (not part of this project's licence)

* Qwen3-0.6B GGUF (Q4_K_M, Q8_0) - see the model card / GGUF metadata for licence.
* Granite-3.1-3B-A800M-Instruct GGUF (Q4_K_M) - see the model card / GGUF
  metadata for licence.

## Benchmark reference

`bench/run_bench.py` calls `llama-bench.exe` and `tests/verify.py` calls
`llama-completion.exe` from the prebuilt bundle in
`../work/runtime/unsloth_b13656/` for comparison. Those binaries are not part
of nyala.

## nyala

Source code in `src/`, scripts, tools, tests and docs: MIT licence, see
`LICENSE`.
