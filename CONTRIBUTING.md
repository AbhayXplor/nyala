# Contributing to Nyala

Thank you for your interest. Nyala is in early development; the rules below keep
changes measurable, correct and easy to review.

## Development setup

The build is isolated inside the project. Nothing is installed system-wide.

1. Put the MinGW-w64 toolchain (w64devkit) in `toolchain/w64devkit/`.
2. Put the ggml/llama runtime DLLs and import libraries in `runtime/ggml/`.
   The ABI headers in `reference/llama_b13656_mix/` must match that runtime
   bundle (see [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md)).
3. Put test models (GGUF) in `models/`. They are never committed.

```
bash scripts/build.sh          # builds build/nyala.exe
bash scripts/build_tools.sh    # builds build/ref_logits.exe (test oracle)
bash scripts/nyala.sh --help
```

`runtime/`, `toolchain/`, `third_party/`, `models/`, `logs/`, `build/` and the
raw result folders are in `.gitignore`. Do not commit weights, DLLs, EXEs,
toolchains, caches or credentials.

## Workflow

* Open or pick an issue before a substantial change.
* Work on a feature branch: `feat/...`, `fix/...`, `docs/...`, `chore/...`.
* Small fixes may go directly to `main` as one focused commit.
* Use a pull request for substantial changes. Link the issue (`Closes #N`).
* Keep one topic per commit. Explain what changed and why.
* Run the checks that cover your change before you ask for review:
  * build must pass with no new warnings;
  * `python tests/verify.py` for numeric or graph changes;
  * `python bench/run_bench.py` for speed or memory changes.
* Report numbers with the machine, model, quantization, thread count and
  context. Keep failed experiments in `docs/RESULTS.md`; do not hide them.

## Code style

* C++17, 4 spaces, no exceptions in hot paths.
* The runtime does its own GGUF loading, graph building, scheduling, KV cache
  and sampling. Do not add a dependency on another engine doing inference.
* Any new third-party code or data needs a compatible licence and an entry in
  [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md).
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

By contributing you agree that your work is released under the MIT licence
(see [LICENSE](LICENSE)).
