# Nyala

**An inference engine that runs large language models in tight memory, at speed.**

Nyala is our own inference runtime for GGUF models on CPU and CUDA. It does its own
weight loading, hyper-parameter parsing, KV-cache management, compute-graph
construction, scheduling, sampling, CLI and HTTP API, on top of the ggml
tensor/backend layer. It is not a wrapper around another engine.

> The nyala is a small, agile antelope that moves easily through dense bush.
> The name matches the goal: capable models in a small memory budget.
> See [docs/NAMING.md](docs/NAMING.md) for the name choice and checks.

Status: `0.2.0-dev` (early development, private preview). Windows x64 build with
the project-local MinGW toolchain; tested on one laptop (RTX 4060 Laptop 8 GB,
i7-13620H, 64 GB RAM). Other hardware is not tested yet.

Roadmap: partial GPU offload, KV cache quantization, KV rotation, a server
prefix cache, the auto-fit planner and greedy n-gram speculative decoding are
in (see below); next are an expert cache in VRAM, mmap zero-copy loading, a
standalone tokenizer, more architectures, and a concurrent API. See the GitHub
issues and milestones.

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
    serve.cpp     HTTP server: /health, /v1/models, /v1/completions, /v1/chat/completions (SSE)
  tools/          gguf_dump.py, ref_logits.cpp (llama.cpp reference logits oracle)
  tests/          verify.py (greedy + logits vs llama.cpp), serve_prefix.py, auto_fit.py, spec_decode.py; results/ (not committed)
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
* `reference/llama_b13656_mix/` - pinned ABI headers (committed); they match the
  runtime layout up to `llama_context_params.moe_cache_size`, the runtime has
  extra fields after that point.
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

# partial offload and quantized KV on a small GPU
bash scripts/nyala.sh --device cuda --cpu-moe --kv-type q8_0 -c 4096 generate \
    -m models/granite-3.1-3b-a800m/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf \
    -p "The capital of France is" -n 24 --temp 0

# let the planner choose GPU layers, experts, KV type and context
bash scripts/nyala.sh --device cuda --fit generate \
    -m models/granite-3.1-3b-a800m/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf \
    -p "The capital of France is" -n 24 --temp 0
# or cap the budget (testing, small GPUs): plan for a 1200 MiB card
bash scripts/nyala.sh --device cuda --fit --max-vram-mib 1200 bench \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --json

# greedy n-gram speculative decoding on repetitive or copy-heavy text
bash scripts/nyala.sh --device cuda -c 1024 generate \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf \
    -p "def add(a, b):\n    return a + b\n\ndef add(a, b):\n    return" -n 64 --temp 0 --spec 8

# HTTP API (OpenAI-style, SSE streaming with "stream": true)
bash scripts/nyala.sh --device cuda -c 1024 -b 256 serve \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --port 8080
```

Options:

| Option | Meaning |
|---|---|
| `--device auto\|cpu\|cuda` | backend device (`auto` falls back to CPU) |
| `-t N` | CPU threads (default 6) |
| `-c N` | KV cache context size; `0` = auto-fit to free device memory (multiple of 256, max 32768) |
| `-b N` | prefill batch size (default 256; CUDA prefill on Qwen3-0.6B Q4 rises from 6.97k tok/s at 64 and 9.21k at 128 to 12.46k at 256, then stays flat; CPU is flat across 64-1024) |
| `-n N` | tokens to generate (default 64) |
| `--temp`, `--top-k`, `--top-p`, `--seed`, `--repeat-penalty` | sampling |
| `--chat`, `--system TEXT` | apply the model chat template |
| `-ngl, --n-gpu-layers N` | layer units on GPU: last N blocks plus the output head; `-1` = all, `0` = CPU (default `-1`) |
| `--n-cpu-moe N`, `--cpu-moe` | keep routed experts of the first N layers (or all layers) on CPU; attention and shared experts stay on GPU |
| `--flash-attn on\|off` | flash attention (`ggml_flash_attn_ext`) or manual softmax attention (default on) |
| `--kv-type T`, `--kv-k T`, `--kv-v T` | KV cache type `f16` (default), `q8_0` or `q4_0`; `--kv-type` sets both sides |
| `--kv-rot on\|off` | orthogonal Hadamard rotation for quantized KV caches (default `on`; applies only when KV is quantized) |
| `--prefix-cache on\|off` | `serve`: reuse KV rows for the common prefix of consecutive requests (default `on`) |
| `--fit`, `--max-vram-mib N` | auto-fit GPU layers, routed experts, KV type and context to device memory; `--max-vram-mib` caps the budget for testing |
| `--spec N`, `--spec-min-match M` | greedy n-gram speculative decoding with up to `N` draft tokens (default 0 = off) and suffix length `M` (default 3); also used by `serve` for greedy requests |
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

`serve` keeps a single-entry KV prefix cache. It tracks the tokens whose KV
rows are live (prompt plus generated tokens that were evaluated) and, on the
next request, reuses the longest common prefix with the new prompt. Only the
suffix is prefilled; the last two prompt tokens are always recomputed through
the prefill graph. Non-stream responses report
`usage.prompt_tokens_details.cached_tokens`; the server log prints
`prompt=... cached=...`. `--prefix-cache off` disables reuse for A/B checks.

With `--spec N`, greedy requests (`temperature: 0`) use the same n-gram
speculative decoding as the CLI; sampled requests stay on the normal path.

`stream: true` is supported on both endpoints via server-sent events:
`Content-Type: text/event-stream`, one `data: {chunk}` JSON object per token
(`chat.completion.chunk` with `delta.content`, or `text_completion` with
`text`), a final chunk with `finish_reason`, then `data: [DONE]`. Chat streams
start with a chunk that carries `delta.role = "assistant"`. A failure after the
headers are sent is reported as an error chunk followed by `[DONE]`.

## What the runtime does

* **GGUF loading:** parses metadata for `qwen3` and `granitemoe`, discovers split
  shards, validates tensor shapes, maps shard files and copies weights into one
  backend buffer (or GPU buffer + CPU buffer).
* **KV cache:** per layer, 2D `[kv_embd, n_ctx_pad]` in F16, Q8_0 or Q4_0
  (`--kv-type`), where `n_ctx_pad` is `n_ctx` rounded up to 256. The batch
  writes rows with `ggml_set_rows` using an index input tensor; attention reads
  a view padded to 256-token buckets. q8_0 halves and q4_0 quarters KV memory;
  quantized KV needs flash attention (q8_0 is the recommended type). For
  quantized caches, Q/K are rotated with an orthonormal Hadamard matrix after
  RoPE, V is rotated before the cache write, and the attention output is
  unrotated again (`--kv-rot on` by default). The transform is orthogonal, so
  attention is unchanged in exact math; it spreads outliers before quantization.
* **Prefix cache (`serve`):** the KV rows of the last request stay live; the
  next request reuses the longest common token prefix (for repeated prompts and
  multi-turn chats) and prefills only the suffix with absolute positions. Stale
  rows past the live length are masked out, so no erase is needed. An error or
  overflow invalidates the entry.
* **Partial offload:** weights are placed per tensor. `-ngl` puts the last N
  layer units on GPU (blocks plus the output head), and `--n-cpu-moe` keeps
  routed expert tensors of the first N layers on CPU so attention stays on GPU.
  `token_embd.weight` follows the head device: for tied models (no
  `output.weight`) it is the output head, so a GPU head must read it on the
  GPU. Each layer's KV cache lives on the device of its weights. The scheduler
  runs with `op_offload=false`, so host weights are never copied to VRAM behind
  the memory budget.
* **Host readback:** in GPU mode, logits are copied asynchronously into a
  pinned host buffer and read after one scheduler sync; inputs are uploaded
  asynchronously on the backend stream. The verify graph fetches all rows once
  and `logits_row` reads the host copy.
* **Scheduling:** compute runs through `ggml_backend_sched` over the chosen
  device and (when split) the CPU backend; with one backend all nodes stay on
  that device (verified with `NYALA_DEBUG=1`).
* **Speculative decoding (`--spec N`):** greedy runs draft up to N tokens from
  the most recent earlier n-gram match of the last `--spec-min-match` tokens
  (1024-token window, no extra model), then verify `[next, drafts..., padding]`
  in one fixed-size batch graph that produces logits for every position. Drafts
  are accepted while the target argmax matches; the first mismatch is replaced
  by the target token. n_past advances only past accepted rows, so rejected
  rows are overwritten or masked later. It raises decode speed on repeated,
  structured or copy-heavy text and is a no-op on fresh prose where no n-gram
  match exists. It is greedy-only (sampled runs ignore it).
* **Persistent graphs:** a single-token decode graph is built once per KV bucket
  and reused across steps, so the CUDA backend captures and replays it as a CUDA
  graph. A prefill graph is reused while `(n_tokens, bucket)` stays the same.
* **Flash attention:** default path via `ggml_flash_attn_ext` with an F16 mask;
  `--flash-attn off` selects the manual `QK^T -> softmax -> V` path.
* **CPU weight repacking:** on CPU, quantized matmul weights are allocated in the
  backend's `CPU_REPACK` extra buffer type (`q4_K_8x8` etc.), which the CPU backend
  uses for faster matmuls.
* **Auto-fit planner (`--fit`):** reads the GGUF metadata and tensor directory
  without loading weights, sums per-layer dense and routed-expert bytes, and
  picks GPU layer units, `--n-cpu-moe`, KV type and context to fit
  `min(free device memory, --max-vram-mib)` minus a 512 MiB margin. It keeps
  more GPU layers first, prefers the requested KV type (q8_0 only if needed,
  q4_0 as a last resort), then fewer experts on CPU; `-c 0` grows the context
  into spare memory. The chosen plan is logged as `[fit] ...` and used by
  `generate`, `bench` and `serve`. With `--device auto`, a model that does not
  fit falls back to CPU.
* **Memory guard:** load fails with a clear message if weights or KV cache do not
  fit in free device memory; `-c 0` auto-fits the KV size to free memory.
* **Sampling:** greedy or temperature / top-k / top-p / repeat penalty.

## Measured results (this laptop)

Full tables and raw files: [docs/RESULTS.md](docs/RESULTS.md), `bench/results/`,
`tests/results/`.

Benchmark (`pp=256`, `tg=64`, threads 6, median of 3, flash attention on;
llama-bench CPU runs with `-dev none`, a real pure-CPU reference):

Latest run `bench/results/20261227_145343/` (after the tied embedding head fix):

| model | device | nyala pp tok/s | llama.cpp pp | nyala tg tok/s | llama.cpp tg |
|---|---|---:|---:|---:|---:|
| qwen3-0.6b Q4_K_M | CPU | 653 | 651 | 77 | 95 |
| qwen3-0.6b Q8_0 | CPU | 268 | 278 | 57 | 63 |
| granite-3.1-3b-a800m Q4_K_M | CPU | 175 | 175 | 54 | 59 |
| qwen3-0.6b Q4_K_M | CUDA | 17050 | 16507 | 338 | 376 |
| qwen3-0.6b Q8_0 | CUDA | 18549 | 18875 | 254 | 274 |
| granite-3.1-3b-a800m Q4_K_M | CUDA | 7461 | 8313 | 249 | 261 |

* CPU: prefill 0.96-1.00x and decode 0.82-0.92x of llama.cpp (this run had
  other apps active, so absolute values are lower than the earlier run; both
  engines are interleaved and hit the same load).
* CUDA: prefill 0.90-1.03x (Qwen3 Q4 slightly ahead of llama-bench on this run)
  and decode 0.90-0.95x, up from 0.66-0.96x prefill and 0.76-0.86x decode
  before the tied embedding head moved to the GPU (run `20261226_194944`:
  Qwen3 Q4 10568 / 292 vs 16104 / 385; Qwen3 Q8 10798 / 214 vs 18970 / 281;
  Granite 5447 / 218 vs 7049 / 260).
* This laptop has large run-to-run noise (±10-20% or more, and worse when other
  apps are busy), so treat small differences as noise.

Memory features (CUDA, Qwen3-0.6B Q4_K_M / Granite Q4_K_M, pp256):
* Partial offload: `-ngl 14` moves Qwen3 to 117 MiB GPU + 256 MiB CPU weights
  (1074 / 126 tok/s pp/tg vs 11175 / 211 all-GPU); `--cpu-moe` moves Granite
  from 1863 MiB to 119 MiB GPU weights (270 / 72 tok/s, still faster than the
  pure CPU run 199 / 58). VRAM is saved; speed drops as layers move to CPU.
* KV quantization: q8_0 cuts Qwen3 KV at ctx 1024 from 112 to 60 MiB with the
  same greedy text and KLD 0.012 vs llama.cpp (q8_0 also there); q4_0 cuts it to
  32 MiB but changed the argmax in our test, so q8_0 is the safe choice.
* KV rotation: with q8_0 KV, KLD vs the f16 reference dropped from 0.033 to
  0.018 (CUDA) and 0.068 to 0.021 (CPU) on Qwen3-0.6B, and the CPU greedy text
  now matches the f16 run; decode speed is unchanged inside noise (87.7 vs 88.1
  CPU, 201.7 vs 201.8 CUDA). q4_0 KV stays lossy for both nyala and llama.cpp
  (llama q4_0 itself: KLD 3.9 CPU / 5.9 CUDA vs f16); rotation moved nyala
  closer to llama q4_0 on CUDA (KLD 0.82 -> 0.25).
* Auto-fit planner (`tests/auto_fit.py`, 512 MiB margin, ctx 4096): on the
  8 GB laptop GPU, Qwen3-0.6B plans full GPU f16 (estimated 373 + 448 MiB, used
  372.7 + 448 MiB, because the tied embedding head now lives on the GPU); a
  `--max-vram-mib 800` cap (288 MiB allowed) gives 10/29 layer units with q8_0
  KV (estimated 204 + 76, used 203.9 + 76.5 MiB); Granite plans full GPU f16
  (1922 + 256); a 1200 MiB cap gives 33/33 units with 28/32 expert layers on
  CPU (411 + 256); a 900 MiB cap gives all units with 31/32 expert layers on
  CPU and q8_0 KV (236 + 136). Estimates track actual allocation within ~1 MiB.
  A 100 MiB cap fails cleanly on `--device cuda` and falls back to CPU on
  `--device auto`; `serve --fit` starts with the planned placement.
* Server prefix cache (`tests/serve_prefix.py`): on CPU, a 542-token prompt
  drops from 807 ms cold to 27 ms cached (about 30x faster to first token, 540
  cached tokens); a 401-token prompt with 8 generated tokens drops from 663 to
  111 ms. On CUDA the same 542-token prompt went from 93 ms to 39 ms in one
  run; CUDA timings are noisy on this laptop. Multi-turn chat reused 28 of 44
  prompt tokens; a different prompt evicts the entry. Cached-prefix logits
  differ from a cold prefill only by batch-shape rounding (KLD 0.0055, same
  argmax on Qwen3 CPU), so a near-tie greedy token can flip.
* Speculative decoding (`--spec 8`, greedy, 96-token generations from prompts
  that repeat; bench with `-p`, median of 5 interleaved runs): Qwen3-0.6B Q4
  CUDA decode goes from 217 to 614 tok/s on a number sequence (2.83x, 100%
  draft acceptance), 220 to 598 on repeated code (2.71x), 189 to 341 on prose
  that repeats itself (1.81x, 92% acceptance); CPU goes from 101 to 249 tok/s
  on the number sequence (2.47x). Granite 3B-A800M CUDA goes from 204 to 641
  tok/s on repeated code (3.15x, 100% acceptance). Greedy text equals the
  non-speculative run exactly on copy-heavy prompts on CPU and CUDA; on prose
  a near-tie token can flip from batch-shape rounding (same caveat as the
  prefix cache).

Correctness against llama.cpp (`tests/verify.py`, 24 greedy tokens and
last-prompt-token logits; latest run `tests/results/20261227_144606`:
5 PASS, 5 INFO, 0 FAIL):

* CPU logits are bit-identical to llama.cpp (`maxdiff 0.00000`, `KLD 0`) for
  Qwen3 Q4/Q8 and Granite MoE on both prompts; greedy text is exact.
* CUDA logits are very close to llama.cpp: Qwen3 Q4 `KLD 0.000000/0.000000`
  (max diff 0.0011/0.0169), Qwen3 Q8 `KLD 0.000003`, Granite MoE
  `KLD 0.000001/0.000008`, all argmax same and all 5 CUDA greedy texts exact.
  Before moving the tied embedding head to the GPU, Qwen3 Q4 prompt 0 differed
  at a near tie after 64 chars (`KLD 0.0010`).
* Granite MoE prompt 1 earlier failed (KLD 0.026). Matching llama.cpp's graph
  order (`up` before `gate`, routing weights expanded first, `swiglu_split`)
  fixed it.

## Known limits and next steps

* Measurements are noisy on this laptop. After the tied-head fix, CUDA
  prefill and decode are close to llama.cpp (0.90-1.03x / 0.90-0.95x in the
  latest interleaved run); CPU decode is still 0.82-0.92x. Remaining CUDA and
  CPU parity work is tracked in issues #5 and #35.
* Dense partial offload saves VRAM but loses speed; an expert cache in VRAM
  (issue #12) is the next memory feature. The auto-fit planner reserves a fixed
  512 MiB margin instead of modeling compute buffers exactly, and trusts the
  device's reported free memory (WDDM can report stale numbers while other apps
  hold VRAM).
* Quantized KV needs flash attention, and CUDA needs matching K/V types; q4_0
  KV remains lossy even with rotation and can change outputs (use q8_0).
* Tokenizer and chat template still come from `llama.dll` vocabulary code; the
  goal is an own BPE/SPM tokenizer + template engine (issues #13, #16).
* CPU weights are copied into a buffer; mmap zero-copy is not implemented yet
  (issue #10).
* No multi-sequence batching; `serve` handles one request at a time (SSE
  streaming is supported, concurrent requests are not); no auth.
* The server prefix cache holds one entry (the last request's tokens); restart
  clears it. Cached-prefix logits differ from a cold prefill by tiny
  batch-shape rounding (KLD ~0.006), which can flip a near-tie greedy token.
* Speculative decoding is greedy-only and n-gram based: no draft model yet,
  and sampled (temperature > 0) runs ignore `--spec`. It speeds up repeated or
  copy-heavy text (code edits, structured output) and gives little or no gain
  on non-repeating prose. The verify batch has a different shape from the
  single-token decode graph, so a near-tie greedy token can flip there too.
* Only tested on this laptop; other hardware, OSes and GPUs are unverified.
* Only `qwen3` and `granitemoe` architectures are implemented (`qwen4exp`,
  Gemma 4, etc. are not).

## Tests and benchmarks

```bash
cd inference-engine
python tests/verify.py              # correctness vs llama.cpp, writes tests/results/<stamp>/
python tests/serve_prefix.py cuda   # server prefix cache check (cuda or cpu)
python tests/auto_fit.py            # auto-fit planner checks against real plans
python tests/spec_decode.py         # n-gram speculation correctness and speedup checks
python bench/run_bench.py           # nyala vs llama-bench, writes bench/results/<stamp>/
```

## Reused components and licences

See [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). Summary: ggml and llama.cpp
(MIT, from the `b13656-mix-68a3149` prebuilt runtime bundle, including its CPU
variant DLLs and matching headers), w64devkit/MinGW toolchain, and model files
under their own licences. The `nyala` source code is MIT licensed (see
[LICENSE](LICENSE)).
