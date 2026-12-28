# Contributing to Nyala

Nyala is a local inference runtime for GGUF text models and diffusion image
models. These rules keep changes measurable, correct and easy to review.

## Development setup

The build is isolated inside the project. Nothing is installed system-wide.

1. Put the MinGW-w64 toolchain (w64devkit 2.12.1) in `toolchain/w64devkit/`.
2. Put the pinned ggml/llama runtime DLLs and import libraries from the
   `b13656-mix-68a3149` CUDA12 portable bundle in `runtime/ggml/`. The ABI
   headers in `reference/llama_b13656_mix/` must match that runtime bundle
   (see [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)).
3. Optional engines: put `llama-server.exe`, `llama-bench.exe` and
   `llama-completion.exe` from the same bundle in `runtime/llama/` (or set
   `NYALA_LLAMA_DIR`), and put `sd-server.exe` plus CUDA runtime DLLs from
   stable-diffusion.cpp in `runtime/sd/` for image generation.
4. Put test models (GGUF) in `models/`, and image recipe files in `models/sd/`.
   They are never committed. `bash scripts/nyala.sh pull ...` downloads
   supported text models and image recipes.

```bash
bash scripts/build.sh          # builds build/nyala.exe
bash scripts/build_tools.sh    # builds build/ref_logits.exe (test oracle)
bash scripts/nyala.sh --help
```

`runtime/`, `toolchain/`, `third_party/`, `models/`, `logs/`, `build/` and the
raw result folders are in `.gitignore`. Do not commit weights, DLLs, EXEs,
toolchains, caches or credentials.

## Checks

Run the checks that cover your change before you ask for review:

```bash
python tests/repo_check.py            # docs/assets links, version, tracked files
python -m compileall -q tests tools bench
PATH="$PWD/runtime/ggml:$PATH" python tests/smart_text.py
PATH="$PWD/runtime/ggml:$PATH" python tests/auto_plan.py
PATH="$PWD/runtime/ggml:$PATH" python tests/image_offload.py
```

Other focused tests are listed in [README.md](README.md); `tests/verify.py`
checks logits and greedy text against llama.cpp, and `bench/compete.py` /
`bench/image_compete.py` reproduce the comparison benchmarks. GitHub Actions
runs the repository checks and Python syntax on `windows-latest`; full builds,
GPU tests and tests that need model files stay local because the toolchain and
runtime bundle are not committed.

## Workflow

* Open or pick an issue before a substantial change.
* Work on a feature branch: `feat/...`, `fix/...`, `docs/...`, `release/...`,
  `chore/...`.
* Small fixes may go directly to `main` as one focused commit.
* Use a pull request for substantial changes. Link the issue (`Closes #N`).
* Keep one topic per commit. Explain what changed and why.
* Report numbers with the machine, model, quantization, thread count and
  context. Keep failed experiments in `docs/RESULTS.md`; do not hide them.

## Code style

* C++17, 4 spaces, no exceptions in hot paths.
* The runtime does its own GGUF loading, graph building, scheduling, KV cache
  and sampling. Do not add a dependency on another engine doing inference.
* Any new third-party code or data needs a compatible licence and an entry in
  [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md) (and [NOTICE](NOTICE) when its
  licence requires a notice). Keep existing third-party copyright notices.
* Keep `NYALA_DEBUG=1` and the JSON stats output useful when you add features.

## Commit messages

Short first line (under 72 characters), then what changed and why. Example:

```
fix(cpu): put repacked weights in place before upload

The CPU repack buffer ignored tensor_extra, so matmuls took the generic
path and prefill ran at one fifth of llama.cpp. Call init_tensor ...
```

## Reporting issues

Include the model, quantization, device, command line, the `[stats]` line and
the exact error text. For numeric issues, attach the `tests/results/` folder
from `python tests/verify.py`.

## Licence

By contributing you agree that your work is released under the Apache License
2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Existing third-party
components keep their own licences (see [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)).
