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

## stable-diffusion.cpp (MIT)

* **stable-diffusion.cpp** (https://github.com/leejet/stable-diffusion.cpp),
  MIT licence. Used as a separate, managed local subprocess: `sd-server.exe`
  from release `master-1352-400a530` (Windows CUDA 12 x64 build) in
  `runtime/sd/`. It is not linked into Nyala. Licence texts from the release
  zip stay beside the binaries in `runtime/sd/` (`stable-diffusion.cpp.txt`,
  `ggml.txt`, `cutlass.txt`, `boringssl.txt`, `libwebp.txt`, `libwebm.txt`,
  `opus.txt`).
* CUDA runtime DLLs (`cudart64_12.dll`, `cublas64_12.dll`,
  `cublasLt64_12.dll`) are hard-linked from the llama.cpp CUDA 12 bundle in
  `runtime/ggml/`.
* Nyala's own code in `src/image.cpp` handles the subprocess lifecycle,
  HTTP client, request mapping, job polling, recipes, downloads and CLI.
* Image execution-option quality checks use Windows Imaging Component (WIC,
  a Windows system COM library: `wincodec.h`, `windowscodecs`, `ole32`,
  `shlwapi`) to decode generated PNGs. No PNG decoder code is vendored. The
  option flags reused are sd-server's own `--linear-type`, `cache_mode` and
  `cache_option`; the measured quality cost (mean absolute pixel difference)
  is Nyala's own code.

## llama.cpp server fallback (MIT)

* **llama-server.exe** (with its `llama-server-impl.dll`, `llama-common.dll`,
  `ggml*.dll` and CUDA runtime DLLs) from the same llama.cpp
  `b13656-mix-68a3149` prebuilt runtime bundle, MIT licence (see
  `runtime/ggml/THIRD_PARTY_LICENSES.txt` and `BUILD_INFO.txt`).
* Not committed. Nyala looks for it at `runtime/llama/llama-server.exe` (or
  `--llama-server PATH`, or env `NYALA_LLAMA_SERVER`). When present, `serve`
  starts it as a separate managed subprocess when the built-in engine cannot
  load a model, when `--text-backend llama` is given, or when it wins a local
  benchmark against the built-in engine by at least 25%; the selection uses
  only measurements on the user's machine. The OpenAI text endpoints are
  proxied to it. No llama.cpp server code is linked into Nyala.

## Ollama (MIT) - optional external engine

* **Ollama** (https://github.com/ollama/ollama), MIT licence. Nyala does not
  bundle, link or download Ollama. If a local Ollama server is already running
  (`http://127.0.0.1:11434` or `--ollama-url`), Nyala discovers its models via
  `/api/tags`, reads its version via `/api/version`, benchmarks a model through
  the timing fields of `/api/generate`, and proxies OpenAI-style requests to
  `/v1/completions` and `/v1/chat/completions`. Only the local HTTP API is
  used; no Ollama code is vendored. Tested with Ollama 0.40.21. The model
  weights and their licences belong to the user's Ollama installation.

## Toolchain

* **w64devkit** 2.12.1 (https://github.com/skeeto/w64devkit), with GCC, binutils,
  MinGW-w64 and make. See licences inside `toolchain/w64devkit/`.
* **cmake** Python wheel vendored under `toolchain/pylibs` (not used by the
  current build script).

## Models (not part of this project's licence)

* Qwen3-0.6B GGUF (Q4_K_M, Q8_0) - see the model card / GGUF metadata for licence.
* Granite-3.1-3B-A800M-Instruct GGUF (Q4_K_M) - see the model card / GGUF
  metadata for licence.
* FLUX.2 klein 4B (Apache-2.0, Black Forest Labs), Q4_0 GGUF from
  `leejet/FLUX.2-klein-4B-GGUF`; FLUX.2 VAE from `Comfy-Org/flux2-klein-4B`;
  Qwen3-4B-Instruct-2507 GGUF from `unsloth/Qwen3-4B-Instruct-2507-GGUF`
  (Apache-2.0). Not committed; downloaded with `nyala pull flux2-klein-4b`.
* Z-Image Turbo (Apache-2.0) and FLUX.1 schnell VAE (`ae.safetensors`,
  Apache-2.0), optional recipe `z-image-turbo`.

## Benchmark reference

`bench/compete.py` and `bench/run_bench.py` call `llama-bench.exe`, and
`tests/verify.py` / `tests/gpt_oss.py` call `llama-completion.exe`, from the
same prebuilt llama.cpp bundle. Put those optional tools in `runtime/llama/`
(or set `NYALA_LLAMA_DIR`). They are not committed and are not part of nyala.

## nyala

Source code in `src/`, scripts, tools, tests and docs: Apache License 2.0,
see `LICENSE` and `NOTICE`. Third-party components listed above keep their
MIT licences and copyright notices; `reference/llama_b13656_mix/LICENSE` is
kept unchanged.
