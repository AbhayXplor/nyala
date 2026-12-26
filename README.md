# Nyala

**An inference engine that runs large language models in tight memory, at speed.**

Nyala is our own inference runtime for GGUF models on CPU and CUDA. It does its own
weight loading, hyper-parameter parsing, KV-cache management, compute-graph
construction, scheduling, sampling, CLI and HTTP API, on top of the ggml
tensor/backend layer. It is not a wrapper around another engine.

> The nyala is a small, agile antelope that moves easily through dense bush.
> The name matches the goal: capable models in a small memory budget.
> See [docs/NAMING.md](docs/NAMING.md) for the name choice and checks.

Status: `0.1.0-dev` (early development, private preview). Windows x64 build with
the project-local MinGW toolchain; tested on one laptop (RTX 4060 Laptop 8 GB,
i7-13620H, 64 GB RAM). Other hardware is not tested yet.

Roadmap: faster CPU prefill, partial GPU offload and MoE expert offload, KV cache
quantization, a standalone tokenizer, more architectures, streaming API.
See the GitHub issues and milestones.

## Supported models

| Architecture | Models tested | CPU | CUDA |
|---|---|---|---|
| `qwen3` (dense: RMSNorm, GQA, QK-norm, RoPE, SwiGLU, tied or untied output) | Qwen3-0.6B Q4_K_M, Q8_0 | yes | yes |
| `granitemoe` (MoE: 40 experts, top-8, scales, SwiGLU) | Granite-3.1-3B-A800M-Instruct Q4_K_M | yes | yes |

## Layout

```
inference-engine/
  src/            nyala runtime (C++17) + CLI + HTTP server
    ggml_env.cpp  backend DLL loading, device selection, thread setup
    model.cpp     GGUF parsing, weight buffers, CPU_REPACK placement, validation
    tokenizer.cpp vocabulary + chat template (llama.cpp vocab code, see below)
    engine.cpp    sampler, KV cache, graph builders, scheduler, persistent graphs
    main.cpp      CLI: devices, info, generate/gen, bench, serve
    serve.cpp     HTTP server: /health, /v1/models, /v1/completions, /v1/chat/completions
  tools/          gguf_dump.py, ref_logits.cpp (llama.cpp reference logits oracle)
  tests/          verify.py (greedy + logits checks vs llama.cpp), results/ (not committed)
  bench/          run_bench.py (nyala vs llama-bench), results/ (not committed)
  scripts/        build.sh, build_tools.sh, nyala.sh
  reference/llama_b13656_mix/  pinned ABI headers + MIT licence for the runtime bundle
  docs/           RESULTS.md, DESIGN.md, ATTRIBUTION.md, NAMING.md
  CONTRIBUTING.md, LICENSE, .gitignore
```

Not in git (ignored, local only): `runtime/` (prebuilt ggml/llama DLLs),
`toolchain/` (w64devkit), `third_party/`, `reference/llama.cpp/`, `models/`,
`build/`, `logs/`, `tests/results/`, `bench/results/`.

## Build

```bash
cd inference-engine
bash scripts/build.sh        # builds build/nyala.exe
bash scripts/build_tools.sh  # builds build/ref_logits.exe (test oracle)
```

No system installs are done. The compiler is `toolchain/w64devkit/bin/g++.exe`.

Local dependencies (not in git; see [CONTRIBUTING.md](CONTRIBUTING.md)):
* `toolchain/w64devkit/` - w64devkit MinGW-w64 toolchain.
* `runtime/ggml/` - prebuilt ggml/llama DLLs and import libraries from the
  `b13656-mix-68a3149` runtime bundle.
* `reference/llama_b13656_mix/` - ABI headers of that exact tag (committed).
* `models/` - test GGUF files (never committed).

Tests and benchmarks also call the prebuilt `llama-bench.exe` and
`llama-completion.exe` from `../work/runtime/unsloth_b13656/`; adjust the
`LLAMA_DIR` path in the harness if your copy lives elsewhere.

## Usage

All commands take global options before the command:

```bash
bash scripts/nyala.sh devices

# show GGUF metadata
bash scripts/nyala.sh info -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf

# generate text (greedy by default)
bash scripts/nyala.sh --device cuda -c 1024 -b 64 generate \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf \
    -p "The capital of France is" -n 24 --temp 0

# chat template + sampling
bash scripts/nyala.sh --device cuda generate -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf \
    -p "Name three prime numbers." --chat -n 64 --temp 0.7 --seed 42

# benchmark (synthetic 256-token prompt, 64 generated tokens, JSON output)
bash scripts/nyala.sh --device cuda -c 1024 -b 256 bench \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf -n 64 --json

# HTTP API (OpenAI-style, non-streaming)
bash scripts/nyala.sh --device cuda -c 1024 -b 256 serve \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --port 8080
```

Options:

| Option | Meaning |
|---|---|
| `--device auto\|cpu\|cuda` | backend device (`auto` falls back to CPU) |
| `-t N` | CPU threads (default 6) |
| `-c N` | KV cache context size; `0` = auto-fit to free device memory (multiple of 256, max 32768) |
| `-b N` | prefill batch size (default 128) |
| `-n N` | tokens to generate (default 64) |
| `--temp`, `--top-k`, `--top-p`, `--seed`, `--repeat-penalty` | sampling |
| `--chat`, `--system TEXT` | apply the model chat template |
| `--flash-attn on\|off` | flash attention (`ggml_flash_attn_ext`) or manual softmax attention (default on) |
| `--logits-out FILE` | dump last-prompt-token logits (u32 count + f32[n]) |
| `--bench-tokens N` | synthetic prompt length for `bench` when `-p` is omitted (default 256) |
| `--json` | machine-readable stats |
| `--port N`, `--host ADDR` | `serve` listen address (default `127.0.0.1:8080`) |
| `--ggml-dir DIR` | runtime DLL directory (default `runtime/ggml`) |

### HTTP API

`serve` handles one request at a time. Endpoints:

* `GET /health` -> `{"status":"ok"}`
* `GET /v1/models`
* `POST /v1/completions`: `{"prompt": "...", "max_tokens": 64, "temperature": 0.7, "top_p": 0.95, "seed": 1}`
* `POST /v1/chat/completions`: `{"messages":[{"role":"user","content":"..."}], "max_tokens": 64}`

`stream: true` is rejected with HTTP 400 (no streaming yet).

## What the runtime does

* **GGUF loading:** parses metadata for `qwen3` and `granitemoe`, discovers split
  shards, validates tensor shapes, maps shard files and copies weights into one
  backend buffer (or GPU buffer + CPU buffer).
* **KV cache:** per layer, 2D `[kv_embd, n_ctx_pad]` in F16, where `n_ctx_pad` is
  `n_ctx` rounded up to 256. The batch writes rows with `ggml_set_rows` using an
  index input tensor; attention reads a view padded to 256-token buckets.
* **Scheduling:** all compute runs through `ggml_backend_sched`. With one backend,
  all nodes stay on that device (verified with `NYALA_DEBUG=1`).
* **Persistent graphs:** a single-token decode graph is built once per KV bucket
  and reused across steps, so the CUDA backend captures and replays it as a CUDA
  graph. A prefill graph is reused while `(n_tokens, bucket)` stays the same.
* **Flash attention:** default path via `ggml_flash_attn_ext` with an F16 mask;
  `--flash-attn off` selects the manual `QK^T -> softmax -> V` path.
* **CPU weight repacking:** on CPU, quantized matmul weights are allocated in the
  backend's `CPU_REPACK` extra buffer type (`q4_K_8x8` etc.), which the CPU backend
  uses for faster matmuls.
* **Memory guard:** load fails with a clear message if weights or KV cache do not
  fit in free device memory; `-c 0` auto-fits the KV size to free memory.
* **Sampling:** greedy or temperature / top-k / top-p / repeat penalty.

## Measured results (this laptop)

Full tables and raw files: [docs/RESULTS.md](docs/RESULTS.md), `bench/results/`,
`tests/results/`.

Benchmark (`pp=256`, `tg=64`, threads 6, median of 3, flash attention on):

| model | device | nyala pp tok/s | llama.cpp pp | nyala tg tok/s | llama.cpp tg |
|---|---|---:|---:|---:|---:|
| qwen3-0.6b Q4_K_M | CUDA | 16094 | 16722 | 330 | 385 |
| qwen3-0.6b Q8_0 | CUDA | 18614 | 20764 | 249 | 285 |
| granite-3.1-3b-a800m Q4_K_M | CUDA | 6992 | 7622 | 243 | 262 |
| qwen3-0.6b Q4_K_M | CPU | 650 | 3365 | 80 | 96 |
| qwen3-0.6b Q8_0 | CPU | 267 | 2228 | 57 | 67 |
| granite-3.1-3b-a800m Q4_K_M | CPU | 169 | 743 | 54 | 63 |

* CUDA: prefill 0.90-0.96x and decode 0.86-0.93x of llama.cpp.
* CPU: decode 0.83-0.86x of llama-bench. Prefill is the weak point: 0.12-0.23x
  of llama-bench, about 0.45x of real `llama-completion` prompt processing on the
  same 182-token text prompt (624 vs 1402 tok/s).

Correctness against llama.cpp (`tests/verify.py`, 24 greedy tokens and
last-prompt-token logits):

* CUDA logits match llama.cpp closely for Qwen3 Q4_K_M (`maxdiff 0.0011`,
  `KLD ~ 0`) and Q8_0 (`KLD 0.000003`), with identical greedy text in every
  Qwen3 case.
* Granite MoE prompt 1 matches (`KLD 0.000001`, identical text). Granite MoE
  prompt 2 has identical greedy text and argmax but `KLD 0.026` -> recorded as
  a failed strict check (likely a near-tie expert routing flip; open item).
* CPU logits differ more from llama.cpp CPU (`KLD 0.0001-0.10`) because
  quantized CPU kernels amplify small numeric differences; CPU greedy text can
  therefore differ from CUDA/llama.cpp after several tokens.

## Known limits and next steps

* CPU prefill throughput needs work (main gap; CUDA is close to llama.cpp).
* Investigate the Granite MoE prompt-2 logit/KLD mismatch.
* Tokenizer and chat template still come from `llama.dll` vocabulary code; the
  goal is an own BPE/SPM tokenizer + template engine.
* No partial GPU offload (`--n-gpu-layers`) yet: a model must fit fully on the
  chosen device. This is the next memory feature, needed for larger models on 8 GB.
* No multi-sequence batching, no KV quantization, no weight mmap zero-copy yet.
* `serve`: sequential requests, no streaming, no auth; OpenAI-compatible subset.
* Only tested on this laptop; other hardware, OSes and GPUs are unverified.
* Only `qwen3` and `granitemoe` architectures are implemented (`qwen4exp`,
  Gemma 4, etc. are not).

## Tests and benchmarks

```bash
cd inference-engine
python tests/verify.py     # correctness vs llama.cpp, writes tests/results/<stamp>/
python bench/run_bench.py  # nyala vs llama-bench, writes bench/results/<stamp>/
```

## Reused components and licences

See [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). Summary: ggml and llama.cpp
(MIT, from the `b13656-mix-68a3149` prebuilt runtime bundle, including its CPU
variant DLLs and matching headers), w64devkit/MinGW toolchain, and model files
under their own licences. The `nyala` source code is MIT licensed (see
[LICENSE](LICENSE)).
