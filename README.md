# Nyala

**A local AI inference product: text and image generation with automatic optimization.**

Nyala runs GGUF language models and diffusion image models on your own machine.
It chooses the device, placement, KV cache type, context, scheduler and image
kernels from the model and free memory, so users do not need to tune inference
settings. It keeps its own ggml runtime and combines proven open-source
components where that is better: llama.cpp vocabulary code, stable-diffusion.cpp
for images, and a managed llama.cpp server fallback for architectures the
built-in engine does not support yet, and a local Ollama server as a third
external text engine for models already installed in Ollama. One command
gives a local web UI and an OpenAI-compatible API for text and images.

> The nyala is a small, agile antelope that moves easily through dense bush.
> The name matches the goal: capable models in a small memory budget.
> See [docs/NAMING.md](docs/NAMING.md) for the name choice and checks.

Status: `0.2.0-dev` (early development, private preview). Windows x64 build with
the project-local MinGW toolchain; tested on one laptop (RTX 4060 Laptop 8 GB,
i7-13620H, 64 GB RAM). Other hardware is not tested yet.

Roadmap: partial GPU offload, KV cache quantization, KV rotation, a server
prefix cache, automatic planning (default on), the built-in web UI, text and
image generation, a llama.cpp fallback engine and greedy n-gram speculative
decoding are in (see below); next are an expert cache in VRAM, mmap zero-copy
loading, a standalone tokenizer, more native architectures, concurrent text
requests, and more model/image engine integrations. See the GitHub issues and
milestones.

## Quick start (zero config)

```bash
cd inference-engine
bash scripts/build.sh
bash scripts/nyala.sh pull qwen3-0.6b        # catalog short names; `nyala pull` lists them
bash scripts/nyala.sh serve -m models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf
# open http://127.0.0.1:8080/ for chat, image generation and system status
```

`serve` prints the UI URL and exposes the OpenAI-style API at `/v1`. If the
model is larger than the GPU, the planner splits experts (MoE) or moves layers
to the CPU; if it still does not fit on `--device auto`, it uses the CPU; if
the built-in engine cannot load the architecture and `llama-server.exe` is
present, Nyala starts it as a managed fallback engine. `nyala plan -m MODEL`
shows the choices and the reason for each one without loading weights.

What Nyala chooses automatically:

| Decision | Automatic behavior | Override |
|---|---|---|
| Device | `auto`: GPU when present, CPU otherwise; CPU fallback if the plan does not fit | `--device cpu\|cuda` |
| GPU placement | Full GPU when it fits; else hybrid with routed experts on CPU; 512 MiB margin | `-ngl`, `--n-cpu-moe`, `--no-auto` |
| Context | 4096 baseline; 8192 when placement and KV type stay the same and >= 768 MiB remains spare | `-c N`, `-c 0` (grow into spare) |
| KV cache | f16, then q8_0 (with Hadamard rotation) when memory is tight, q4_0 only as last resort | `--kv-type`, `--kv-k`, `--kv-v` |
| Scheduler op-offload | Load-time prefill probe; on only when >= 3% faster | `--op-offload on\|off` |
| CPU threads | Physical core count at startup | `-t N` |
| Text engine | `auto`: for a local GGUF file, benchmark built-in vs llama.cpp and a matching installed Ollama model (same architecture, shape and quantization via `/api/show`) once (models <= 4 GiB; `--engine-bench on` for all) and cache the winner in `models/.cache/nyala_experience.json`; the probe prompt follows the workload (~103/239/477 tokens for chat/even/long, same text for all engines); challengers must beat the built-in engine by >= 25% to replace it; unsupported models fall back to llama.cpp, and a failed Ollama selection falls back to the best local engine at runtime. For `-m MODEL_NAME` with no local GGUF file, proxy an installed Ollama model (discovered on localhost, benchmarked natively, cached per model+Ollama version) | `--text-backend auto\|nyala\|llama\|ollama`, `--engine-bench auto\|on\|off`, `--llama-server PATH`, `--ollama-url URL`, `--ollama-model NAME` |
| Text workload | `auto` = `chat` (decode-heavy); `long` favors prefill, `even` balances both; also sets the probe prompt length | `--workload auto\|chat\|long\|even` |
| Text failure recovery | Restart llama.cpp, else switch to the built-in engine; retry the request; quarantine an engine after repeated failures | `nyala tune`, experience store |
| Text speculation (serve) | `auto`: greedy requests use n-gram speculation with 8 draft tokens and suffix match 5 unless `--spec` is set; `--spec 0` disables; copy-heavy text gets 2-5x decode, fresh prose stayed neutral (+3%) | `--spec N`, `--spec-min-match M` |
| Image attention | `auto`: tuned best kernel from the experience store, else `sage2++`; failed kernels are remembered and skipped; one-time fallback to the backend default if a kernel fails | `--image-attn TYPE`, `nyala tune --tune-image` |
| Image execution | `auto`/`balanced`: fastest tuned option inside the quality gate (mean abs pixel diff <= 12/255) from sd-server linear i8 and step-cache modes; `quality` = raw baseline; `speed` = gate 25/255; failed options are remembered and the request retries the raw baseline | `--image-opt MODE`, `--image-linear`, `--image-cache-mode`, `--image-cache-option`, `nyala tune --tune-image [--tune-opt off\|LIST]` |
| Image VAE memory | Tiling auto-enabled above 2.5 MP; the threshold is lowered when a tiling retry was needed; retry with tiling on allocation failure | `--vae-tiling auto\|on\|off`, `"vae_tiling"` |
| Image low VRAM | `auto`: start sd-server with `--offload-to-cpu --backend clip=cpu,vae=cpu` when recipe weights + 1 GiB exceed total GPU VRAM; on an image memory error retry with VAE tiling, then CPU weight offload, and remember the learned offload after a successful retry; `on`/`off` force the decision | `--image-low-vram auto\|on\|off`, `--image-max-vram VALUE` |
| Image VRAM | Weights unloaded after 300 s idle so text keeps the GPU | `--image-idle-ttl SEC` |

## Supported models

| Architecture | Models tested | CPU | CUDA |
|---|---|---|---|
| `qwen3` (dense: RMSNorm, GQA, QK-norm, RoPE NEOX, SwiGLU, tied or untied output) | Qwen3-0.6B Q4_K_M/Q8_0, Qwen3-4B-Instruct-2507 Q4_K_M | yes | yes |
| `granitemoe` (MoE: 40 experts, top-8, scales, SwiGLU) | Granite-3.1-3B-A800M-Instruct Q4_K_M | yes | yes |
| `llama` (dense: RMSNorm, GQA, RoPE NORM with optional `rope_freqs` factors, optional attention biases, SwiGLU, tied or untied output) | Llama-3.2-1B-Instruct Q4_K_M | yes | yes |
| `qwen2` (dense: RMSNorm, GQA, q/k/v attention biases, optional output bias, RoPE NEOX, SwiGLU, tied or untied output) | Qwen2-0.5B-Instruct Q4_K_M | yes | yes |
| `qwen3moe` (Qwen3 attention with QK-norm, RoPE NEOX + MoE FFN, 128 experts top-8, no shared expert) | Qwen3-30B-A3B-Instruct-2507 Q4_K_M | yes | yes (needs `--fit` / `--n-cpu-moe` on an 8 GB card) |
| `gemma3` (dense: RMSNorm, GQA, QK-norm, GeGLU, 4 norms per layer, sliding-window pattern 5:1 with per-layer RoPE base, optional linear RoPE scaling on global layers, tied output) | Gemma-3-1B-It Q4_K_M, Gemma-3-4B-It Q4_K_M | yes | yes |
| `gemma2` (dense: RMSNorm, GQA, GeGLU, sandwich norms, attention/final logit softcap, sliding-window pattern 2 (even layers local), RoPE NEOX, tied output) | Gemma-2-2B-It Q4_K_M | yes | yes |
| `olmo2` (dense: no pre-attention/pre-FFN norms, full-vector Q/K RMS norm, post-attention/post-FFW norms, SwiGLU, RoPE NEOX, optional sliding window) | OLMo-2-0425-1B-Instruct Q4_K_M | yes | yes |
| `gpt-oss` (also `gptoss`) (MXFP4 MoE 32 experts top-4 with expert biases, Q/K/V/O biases, attention sinks, alternating sliding-window 128 / full attention, YaRN RoPE, `swiglu_oai`, post-attention norm) | GPT-OSS-20B MXFP4 | yes (prefill slower than llama.cpp) | yes (needs `--fit`; experts split CPU/GPU, op-offload auto) |

Any other architecture supported by llama.cpp can run in `serve` through the
fallback engine when `llama-server.exe` is present. LFM2-350M (`lfm2`) is
tested this way; the built-in engine rejects it and the server proxies text
requests to a managed llama-server subprocess.

## Layout

```
inference-engine/
  src/            nyala runtime (C++17) + CLI + HTTP server
    ggml_env.cpp  backend DLL loading, device selection, thread setup
    model.cpp     GGUF parsing, weight buffers, CPU_REPACK placement, validation, fit planner
    tokenizer.cpp vocabulary + chat template (llama.cpp vocab code, see below)
    engine.cpp    sampler, KV cache, graph builders, scheduler, persistent graphs
    image.cpp     image recipes, pull/model store, managed sd-server subprocess, jobs
    ui_html.h     built-in web UI (self-contained HTML/CSS/JS, no external assets)
    main.cpp      CLI: devices, info, plan, generate/gen, bench, serve, image, pull, models
    serve.cpp     HTTP server + web UI + OpenAI-style text/image routes + engine selection/recovery
    auto.cpp      experience store, hardware/model fingerprints, engine probes, llama-server launcher
  tools/          gguf_dump.py, ref_logits.cpp (llama.cpp reference logits oracle)
  tests/          verify.py, serve_prefix.py, auto_fit.py, auto_plan.py, spec_decode.py,
                  product_api.py, fallback.py, smart_text.py, smart_image.py, image_api.py, serve_concurrent.py; results/ (not committed)
  bench/          run_bench.py (nyala vs llama-bench), compete.py (nyala vs llama.cpp vs Ollama), results/ (not committed)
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

`bench/compete.py` looks for `llama-bench.exe` in `runtime/llama/` first (copy
it there from the same prebuilt llama.cpp bundle; `runtime/llama/llama-bench.exe`
is used on this machine), then `NYALA_LLAMA_DIR`, then the historical
`../work/runtime/unsloth_b13656/` folder. Some older harness scripts still
reference that research folder; set `NYALA_LLAMA_DIR` or copy the tools if your
checkout has no `../work` folder.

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

# greedy speculation with a draft model (same vocabulary as the target)
bash scripts/nyala.sh --device cuda -c 1024 generate \
    -m models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    -p "Explain why the sky is blue in two sentences." -n 64 --temp 0 \
    --spec 2 --spec-model models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf

# show the automatic plan without loading weights (human text or --json)
bash scripts/nyala.sh --device cuda plan -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf

# benchmark built-in vs llama.cpp for a model/workload and save the winner
# to the experience store (serve reuses it without benchmarking again)
bash scripts/nyala.sh --device cuda -c 1024 tune -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --workload chat

# benchmark image attention kernels and remember the fastest working one + failed kernels
bash scripts/nyala.sh --device cuda tune --tune-image --recipe flux2-klein-4b

# serve an installed Ollama model through the same API/UI (no GGUF copy needed)
bash scripts/nyala.sh serve -m qwen2.5:3b --port 8080

# show available engines, optimization methods and learned decisions
bash scripts/nyala.sh engines

# HTTP API + web UI at http://127.0.0.1:8080/ (OpenAI-style, SSE with "stream": true)
bash scripts/nyala.sh --device cuda -c 1024 -b 256 serve \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --port 8080

# serve a model the built-in engine does not support via the llama.cpp fallback
# (needs runtime/llama/llama-server.exe or --llama-server PATH; see below)
bash scripts/nyala.sh serve -m models/LFM2-350M-GGUF/LFM2-350M-Q4_K_M.gguf --port 8080

# text models also download by short name: qwen3-0.6b, gemma3-1b, qwen3-4b, qwen3-30b-a3b, gpt-oss-20b, lfm2-350m
bash scripts/nyala.sh pull qwen3-4b

# any Hugging Face GGUF repo: exact quant token (Q4_K_M does not match IQ4_XS);
# --dry-run lists the selected files without downloading
bash scripts/nyala.sh pull hf://mradermacher/Llama-3.2-1B-Instruct-abliterated-GGUF:Q4_K_M --dry-run
bash scripts/nyala.sh pull hf://unsloth/Qwen3-0.6B-GGUF:Q8_0

# image models: download a recipe, then generate or edit from the CLI
bash scripts/nyala.sh pull flux2-klein-4b
bash scripts/nyala.sh image --recipe flux2-klein-4b -p "a red fox in snow" -o fox.png
bash scripts/nyala.sh image --recipe flux2-klein-4b -p "make it night" --image fox.png -o fox-night.png

# list local text models and image recipes
bash scripts/nyala.sh models

# add an existing local GGUF to the model store (hard link when on the same
# volume: no extra disk space; copies across volumes)
bash scripts/nyala.sh import D:/models/MyModel-Q4_K_M.gguf --name my-model

# report identical files in the model store and runtime folders (dry run),
# then replace extra copies with hard links to save disk space
bash scripts/nyala.sh dedupe
bash scripts/nyala.sh dedupe --apply
```

Options:

| Option | Meaning |
|---|---|
| `--device auto\|cpu\|cuda` | backend device (`auto` falls back to CPU) |
| `-t N` | CPU threads (default: auto = physical CPU cores detected at startup, e.g. 10 on i7-13620H; measured CPU Qwen3-0.6B Q4 decode 86.0/78.7 tok/s at auto vs 80.9/75.8 at `-t 6`, prefill 755/698 vs 686/637) |
| `-c N` | KV cache context size; `0` = auto-fit to free device memory (multiple of 256, max 32768) |
| `-b N` | prefill batch size (default 256). Automatic planning raises it to 512 on a fully GPU-resident model with >= 4 GiB spare after weights + KV (for example Qwen3-0.6B, measured +8-35% prefill on 480-token prompts); explicit `-b` always wins; CPU, partially offloaded and tight-budget plans keep 256. CUDA prefill on Qwen3-0.6B Q4 rises from 6.97k tok/s at 64 and 9.21k at 128 to 12.46k at 256; CPU is flat across 64-1024 |
| `-n N` | tokens to generate (default 64) |
| `--temp`, `--top-k`, `--top-p`, `--seed`, `--repeat-penalty` | sampling |
| `--chat`, `--system TEXT` | apply the model chat template |
| `-ngl, --n-gpu-layers N` | layer units on GPU: last N blocks plus the output head; `-1` = all, `0` = CPU (default `-1`) |
| `--n-cpu-moe N`, `--cpu-moe` | keep routed experts of the first N layers (or all layers) on CPU; attention and shared experts stay on GPU |
| `--flash-attn on\|off` | flash attention (`ggml_flash_attn_ext`) or manual softmax attention (default on) |
| `--kv-type T`, `--kv-k T`, `--kv-v T` | KV cache type `f16` (default), `q8_0` or `q4_0`; `--kv-type` sets both sides |
| `--kv-rot on\|off` | orthogonal Hadamard rotation for quantized KV caches (default `on`; applies only when KV is quantized) |
| `--prefix-cache on\|off` | `serve`: reuse KV rows for the common prefix of consecutive requests (default `on`) |
| `--auto`, `--no-auto` | automatic planning (default on) when no `-ngl`/`--n-cpu-moe`/`--kv-*` flags are given; `--no-auto` keeps the old manual defaults |
| `--fit`, `--max-vram-mib N` | force the fit planner (same planner as automatic mode); `--max-vram-mib` caps the budget for testing or small cards |
| `--text-backend auto\|nyala\|llama\|ollama` | `serve`: `auto` (default) picks the best engine from the experience store, benchmarks once when there is no usable entry, falls back to llama.cpp if the model cannot load; `nyala` disables llama.cpp; `llama` always uses llama-server.exe; `ollama` forces the Ollama engine (for `-m MODEL_NAME`, or for a local GGUF paired with a matching Ollama model) |
| `--ollama-url URL` | `serve`/`tune`: local Ollama server for `-m MODEL_NAME`, or as a same-model candidate for a local GGUF (default `http://127.0.0.1:11434`, or env `OLLAMA_HOST`; loopback `http://` only) |
| `--ollama-model NAME` | `serve`/`tune`: pair a local GGUF with this installed Ollama model instead of the automatic `/api/show` metadata match |
| `--name NAME` | `import`: destination folder in the model store (default: file name without `.gguf`) |
| `--apply`, `--models`, `--runtime` | `dedupe`: `--apply` replaces duplicate files with hard links (default dry run); `--models` / `--runtime` limit the scan to one area (default both) |
| `--workload auto\|chat\|long\|even` | workload profile for engine scoring and probe prompt length: `auto` = `chat` (prefill weight 0.3, decode 0.7; probe ~103 tokens); `long` = 0.8/0.2 (~477 tokens); `even` = 0.5/0.5 (~239 tokens) |
| `--engine-bench auto\|on\|off` | `serve`: `auto` (default) benchmarks engines once for models <= 4 GiB; `on` always benchmarks (upgrades cached heuristic results); `off` uses the heuristic only (no benchmark) |
| `--llama-server PATH` | `serve`: llama-server.exe for the fallback engine (default `runtime/llama/llama-server.exe`, or env `NYALA_LLAMA_SERVER`) |
| `--op-offload auto\|on\|off` | scheduler copies host (CPU expert) weights to the GPU for large-batch ops; `auto` (default) probes a prefill of up to 256 tokens at load time and picks on only when it is at least 3% faster; `NYALA_OP_OFFLOAD=1\|0` overrides the probe |
| `--spec N`, `--spec-min-match M` | greedy speculative decoding with up to `N` draft tokens (generate/bench default 0 = off; `serve` default 8 automatic for greedy requests with suffix length 5; `serve --spec 0` disables). n-gram drafter with suffix length `M` (default 3; explicit `--spec` keeps 3; automatic serve uses 5) |
| `--spec-model PATH` | greedy speculation with a draft model GGUF that has the same vocabulary as the target (`generate` and `bench`; needs `--spec N`, at least 1); the draft model loads on the same device when it fits, else CPU |
| `--logits-out FILE` | dump last-prompt-token logits (u32 count + f32[n]) |
| `--bench-tokens N` | synthetic prompt length for `bench` when `-p` is omitted (default 256) |
| `--json` | machine-readable stats |
| `--port N`, `--host ADDR` | `serve` listen address (default `127.0.0.1:8080`) |
| `--ggml-dir DIR` | runtime DLL directory (default `runtime/ggml`) |
| `--models-dir DIR` | models root (default `models`); image models live in `DIR/sd` |
| `--sd-dir DIR` | directory with `sd-server.exe` for image generation (default `runtime/sd`) |
| `--image-idle-ttl SEC` | `serve`: unload image weights from VRAM/RAM after `SEC` idle seconds (default 300; `<=0` never); the next image request reloads (~2 s) |
| `--image-attn TYPE` | image attention kernel: `auto` (default: tuned/learned kernel or `sage2++`), `flash`, `sage`, `sage1`, `sage2`, `sage2++`, `sage3`, `int8`, `sol`, `spark`, `off`; failed kernels are remembered; falls back to `auto` once if the kernel fails |
| `--tune-image`, `--tune-attn LIST`, `--tune-opt LIST` | `tune --tune-image [--recipe RECIPE] [--tune-attn a,b,...] [--tune-opt off\|all\|a,b,...]`: benchmark image attention kernels (256x256, 1 step), then execution options at 512x512 4 steps against the raw baseline with mean pixel diff (WIC decode); saves kernel scores, option timings/diffs, failed kernels/options and the auto choice |
| `--image-opt MODE` | image execution option: `auto`/`balanced` (default: tuned fastest option with mean abs pixel diff <= 12/255), `quality` (raw baseline), `speed` (gate 25/255) |
| `--image-linear TYPE` | override sd-server `--linear-type`: `raw` or `i8` (default: auto from tune); an explicit override bypasses the quality gate |
| `--image-cache-mode M`, `--image-cache-option S` | override sd-server step cache per request: `spectrum`, `dbcache`, `cache-dit`, `taylorseer`, `easycache`; option string e.g. `warmup=2` or `threshold=0.15,warmup=2` |
| `--vae-tiling MODE` | image VAE decode tiling: `auto` (default; on above 2.5 MP), `on`, `off`; also `"vae_tiling"` per HTTP request |
| `--image-low-vram MODE` | image CPU offload: `auto` (default: when recipe weights + 1 GiB exceed total GPU VRAM, or retry with offload after a memory error), `on`, `off`; `on` starts sd-server with `--offload-to-cpu --backend clip=cpu,vae=cpu` |
| `--image-max-vram VALUE` | pass `--max-vram VALUE` to sd-server (GiB or assignments such as `6` or `cuda0=6`) |
| `--recipe NAME` | image recipe for `image` (alias for `-m`) |
| `-o, --output PATH`, `--width W`, `--height H`, `--steps N`, `--cfg-scale F`, `--negative TEXT` | `image` output and sampling options |
| `--image PATH`, `--mask PATH`, `--strength F` | `image` input: reference edit, or inpaint when `--mask` is given |

### HTTP API

`serve` handles one text request at a time. Image and job routes run on
worker threads, so text requests stay responsive while an image generates.
Endpoints:

* `GET /` -> built-in web UI (also `/ui`, `/index.html`): chat with streaming,
  image generation/editing with async jobs and cancel, system/plan/model status.
  Self-contained page, no external assets.
* `GET /health` -> `{"status":"ok"}`
* `GET /v1/models` (text model plus installed image recipes), `GET /v1/models/local`
  (local GGUF list, image recipe readiness and the `pull` catalog)
* `GET /v1/system` -> runtime, text model, text backend (`nyala`, `llama.cpp` or `ollama`),
  device, context, threads, batch, `plan` object, `engine_selection`, image status and recipes; for the external Ollama engine it also has `ollama` (`url`, `model`, `version`)
* `GET /v1/models`
* `POST /v1/completions`: `{"prompt": "...", "max_tokens": 64, "temperature": 0.7, "top_p": 0.95, "seed": 1}`
* `POST /v1/chat/completions`: `{"messages":[{"role":"user","content":"..."}], "max_tokens": 64}`
* `POST /v1/images/generations`: `{"prompt": "...", "size": "512x512", "seed": 5, "async": false}`; optional `sampler`, `scheduler`, `flow_shift`, `distilled_guidance`, `clip_skip`
* `POST /v1/images/edits`: same fields plus `image` (base64, data URL or local path) and optional `mask`
* `GET /v1/jobs/{id}`, `POST /v1/jobs/{id}/cancel`: async image jobs
* `GET /v1/system`: runtime, text model, device and image recipe status

Image generation and editing run through a managed stable-diffusion.cpp
subprocess (MIT) that starts on first use. See [docs/IMAGE.md](docs/IMAGE.md)
for setup, the full request/response shapes, measured times and limits.

**Text fallback (`--text-backend auto`):** if the built-in engine cannot load
the model (for example an architecture it does not implement), `serve` starts
`llama-server.exe` from the same llama.cpp bundle as a managed subprocess and
proxies `/v1/completions` and `/v1/chat/completions` (JSON and SSE streaming) to
it. The UI, `/v1/system`, `/v1/models/local` and all image routes stay Nyala's.
`/v1/system` reports `"text_backend":"llama.cpp"` with `fallback_reason`. The
fallback process gets `-np 1`, the planned context and `-ngl`, a log at
`models/.cache/llama-server.log`, and is killed when `nyala` exits (Windows Job
Object). It is not in git: copy `llama-server.exe` and its DLLs into
`runtime/llama/` (or pass `--llama-server PATH`). LFM2-350M is tested this way.

**External Ollama engine (`-m MODEL_NAME`):** if `o.model` is not a local file
and `--text-backend` is `auto` or `ollama`, `serve` asks the local Ollama
server (`http://127.0.0.1:11434` by default, or `--ollama-url` / `OLLAMA_HOST`)
for its models. An exact name, a `<name>:latest` alias, or a unique name before
the tag is resolved (for example `qwen2.5` -> `qwen2.5:3b`). Nyala benchmarks
the model once with Ollama's native `/api/generate` timings using the same
workload-aware probe prompt, stores the score in the experience cache under a
key with URL, model, Ollama version, hardware and workload, and proxies
`/v1/completions` and `/v1/chat/completions` (JSON and SSE) to Ollama's
OpenAI-compatible endpoints, rewriting the `model` field to the resolved name.
`/v1/system` reports `"text_backend":"ollama"`, `engine_selection.engine =
"ollama"` with the `ollama` score, and top-level `ollama` info. Speculation,
context size and sampling options follow Ollama's own model settings (Nyala's
n-gram speculation is off for this engine). Forced `--text-backend nyala` or
`llama` with a model name and a missing Ollama model fail with clear errors.

**Same-model Ollama candidate (local GGUF):** `serve` and `tune` with a local
GGUF also ask the local Ollama server for its installed models and match
`/api/show` `model_info` against the GGUF signature (architecture, block
count, embedding length, feed-forward length, attention head counts, key/value
head length, and `general.file_type` quantization). An exact-architecture,
shape and quantization match, or an explicit `--ollama-model NAME`, becomes a
third benchmark candidate next to the built-in engine and llama.cpp. In `tune`
all three are probed with the same workload-aware prompt; in `serve` the cached
decision is reused, and a fresh benchmark picks the highest-scoring engine that
beats the built-in engine by the 25% switch margin. When Ollama wins, requests
are proxied to it with the `model` field rewritten, exactly like the
model-name mode. If Ollama fails at runtime (for example the service stops),
the next chat request records the failure and automatically switches to the
best local engine (built-in or llama.cpp), retries the request and reports
`source: recovered` in `/v1/system`. Forced `--text-backend ollama` with a
local GGUF that has no matching Ollama model fails with a clear error before
loading weights. Ollama's model store and settings are never changed.

`serve` keeps a single-entry KV prefix cache. It tracks the tokens whose KV
rows are live (prompt plus generated tokens that were evaluated) and, on the
next request, reuses the longest common prefix with the new prompt. Only the
suffix is prefilled; the last two prompt tokens are always recomputed through
the prefill graph. Non-stream responses report
`usage.prompt_tokens_details.cached_tokens`; the server log prints
`prompt=... cached=...`. `--prefix-cache off` disables reuse for A/B checks.

Greedy requests (`temperature: 0`) use the same n-gram speculative decoding as
the CLI automatically: serve defaults to 8 draft tokens with suffix match 5
(no `--spec` needed). `--spec N` sets the draft length explicitly (suffix match
3 unless `--spec-min-match` is given), and `--spec 0` disables speculation.
Sampled requests (`temperature > 0`) stay on the normal path.
`GET /v1/system.speculation` reports `enabled`, `draft_tokens`, `kind`,
`automatic` and `min_match`.

`stream: true` is supported on both endpoints via server-sent events:
`Content-Type: text/event-stream`, one `data: {chunk}` JSON object per token
(`chat.completion.chunk` with `delta.content`, or `text_completion` with
`text`), a final chunk with `finish_reason`, then `data: [DONE]`. Chat streams
start with a chunk that carries `delta.role = "assistant"`. A failure after the
headers are sent is reported as an error chunk followed by `[DONE]`.

## What the runtime does

* **GGUF loading:** parses metadata for `qwen3`, `qwen2`, `llama`, `qwen3moe`,
  `granitemoe`, `gemma3`, `gemma2`, `olmo2` and `gpt-oss`, discovers split
  shards, validates tensor shapes, maps shard
  files and copies weights into one backend buffer (or GPU buffer + CPU buffer).
  Llama `rope_freqs.weight` frequency factors are copied per layer so each
  layer's RoPE reads factors on its own device; Qwen2 Q/K/V and output biases
  are applied in the graph.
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
  GPU. Each layer's KV cache lives on the device of its weights. The scheduler's
  `op_offload` is chosen by the load-time autotune probe (next bullet), so host
  weights are copied to VRAM only when that measured faster.
* **Automatic op-offload (`--op-offload auto`):** for hybrid placements, the
  ggml scheduler can copy host (CPU expert) weights to the GPU for large-batch
  ops such as prefill. `auto` times a real prefill batch of up to 256 tokens
  with off and on (warm-up plus two timed runs each, faster kept) after load,
  and enables it only when it is at least 3% faster; single-device models skip
  the probe.
  `--op-offload on|off` fixes the choice; the log prints
  `[autotune] op_offload=...` with both timings. See RESULTS 5f.
* **Generic layer builder:** all architectures except `gpt-oss` share one
  layer builder driven by `HParams` feature flags (attention norm, QK norm,
  GeGLU, sandwich norms, logit softcaps, MoE/shared expert). A new dense or
  softmax-routed MoE model needs only a metadata block and validation flags in
  `model.cpp`.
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
  match exists. It is greedy-only (sampled runs ignore it). After two full
  verify rejects in a row n-gram drafting pauses for 32 tokens, so prose does
  not pay repeated failed-verify cost (CLI and `serve`; the draft-model path is
  not gated). In `serve`, greedy n-gram speculation is automatic (8 draft
  tokens, suffix match 5) unless `--spec` is set; the stricter match avoids
  rejected drafts on fresh prose (measured 0.75x with match 3 vs +3% with
  match 5) while keeping copy-heavy speedups. See RESULTS 17.
* **Backend greedy argmax:** the decode graph has an `ggml_argmax` node; greedy
  GPU decode reads back one `int32` instead of the vocabulary logits row
  (0.6-0.8 MB per token for 151k-202k vocabularies), and the verify graph reads
  one `int32` per row instead of all rows' logits. Draft-model proposals and
  target sync evals use the same path. CPU keeps the host logits path.
* **Draft-model speculation (`--spec-model PATH`):** with `--spec N` and a
  greedy CLI run, a second small model with the same vocabulary proposes
  drafts greedily; the target verifies them with the same batch graph. It is
  hybrid: the n-gram drafter is tried first (free, no draft-model work), and
  the draft model is used only when there is no n-gram match. When the n-gram
  path has run, the draft engine catches up on the committed tokens in one
  batch before it proposes again. The draft length is adaptive: it starts at 2,
  grows by one after two full-accept steps, shrinks after a full reject, and
  stays in [1, `--spec N`]. The draft engine mirrors the target's committed
  tokens (rewinds on rejection and evaluates the last accepted draft when all
  are accepted). The vocabulary must match token for token, and the draft model
  loads on the same device when it fits, else on CPU. `serve` still uses the
  n-gram drafter only.
* **Persistent graphs:** a single-token decode graph is built once per KV bucket
  and reused across steps, so the CUDA backend captures and replays it as a CUDA
  graph. A prefill graph is reused while `(n_tokens, bucket)` stays the same.
* **Flash attention:** default path via `ggml_flash_attn_ext` with an F16 mask;
  `--flash-attn off` selects the manual `QK^T -> softmax -> V` path.
* **CPU weight repacking:** on CPU, quantized matmul weights are allocated in the
  backend's `CPU_REPACK` extra buffer type (`q4_K_8x8` etc.), which the CPU backend
  uses for faster matmuls.
* **Automatic planning (default; `--auto`), `--fit` and `nyala plan`:** reads
  the GGUF metadata and tensor directory without loading weights, sums
  per-layer dense and routed-expert bytes, and picks GPU layer units,
  `--n-cpu-moe`, KV type and context to fit `min(free device memory,
  --max-vram-mib)` minus a 512 MiB margin. It keeps more GPU layers first,
  prefers the requested KV type (q8_0 only if needed, q4_0 as a last resort),
  then fewer experts on CPU; `-c 0` grows the context into spare memory. Auto
  mode runs by default when no placement flags are given, uses 4096 as the
  context baseline and raises it to 8192 only when placement, KV type and
  >= 768 MiB spare stay the same. The plan is logged as `[auto]` / `[fit]`,
  shown by `nyala plan` and included in `GET /v1/system`. With `--device auto`,
  a model that does not fit falls back to CPU. Explicit `-ngl`, `--n-cpu-moe`
  or `--kv-*` flags skip automatic planning.
* **Text fallback engine:** `serve` tries the built-in engine first. If the
  model cannot load (e.g. `unsupported architecture 'lfm2'`), it starts
  `llama-server.exe` (MIT, same prebuilt bundle) as a managed subprocess on a
  free loopback port and proxies the OpenAI text endpoints to it, including
  streaming SSE. A kill-on-close Job Object cleans up the child. Image routes,
  `/v1/system`, the UI and the model store remain Nyala-managed.
* **Built-in web UI:** `GET /` returns one self-contained page for chat
  (streaming SSE), image generation and reference edits (async jobs, cancel,
  download) and system status (plan, models, image recipes, API summary).
* **Memory guard:** load fails with a clear message if weights or KV cache do not
  fit in free device memory; `-c 0` auto-fits the KV size to free memory.
* **Sampling:** greedy or temperature / top-k / top-p / repeat penalty.

## Measured results (this laptop)

Full tables and raw files: [docs/RESULTS.md](docs/RESULTS.md), `bench/results/`,
`tests/results/`.

Benchmark (`pp=256`, `tg=64`, threads 6, median of 3, flash attention on;
llama-bench CPU runs with `-dev none`, a real pure-CPU reference):

Latest run `bench/results/20261227_151012/` (after the tied embedding head fix,
with the new architecture models added):

| model | device | nyala pp tok/s | llama.cpp pp | nyala tg tok/s | llama.cpp tg |
|---|---|---:|---:|---:|---:|
| qwen3-0.6b Q4_K_M | CPU | 656 | 649 | 78 | 95 |
| qwen3-0.6b Q4_K_M | CUDA | 17273 | 16848 | 339 | 379 |
| qwen3-0.6b Q8_0 | CPU | 285 | 283 | 58 | 67 |
| qwen3-0.6b Q8_0 | CUDA | 18390 | 19878 | 254 | 284 |
| granite-3.1-3b-a800m Q4_K_M | CPU | 176 | 175 | 54 | 61 |
| granite-3.1-3b-a800m Q4_K_M | CUDA | 7411 | 8240 | 250 | 259 |
| llama-3.2-1b Q4_K_M | CPU | 344 | 357 | 47 | 50 |
| llama-3.2-1b Q4_K_M | CUDA | 12228 | 12807 | 237 | 250 |
| qwen2-0.5b Q4_K_M | CPU | 288 | 304 | 90 | 96 |
| qwen2-0.5b Q4_K_M | CUDA | 16288 | 17874 | 369 | 395 |

* CPU: prefill 0.95-1.01x across the 5 models. Decode was listed as 0.82-0.94x
  earlier; a controlled comparison at the same KV depth (llama-bench
  `tg64 -d 256`: 77.0 tok/s vs nyala `bench --bench-tokens 256`: 74.4-77.3) shows
  about parity: CPU decode grows with context depth in both engines (attention
  over more KV), and llama-bench's plain `tg64` runs at depth 0.
* CUDA: prefill 0.90-1.03x and decode 0.90-0.96x across the 5 models (Qwen3 Q4
  slightly ahead of llama-bench on prefill in this run). Before the tied
  embedding head moved to the GPU, CUDA prefill was 0.66-0.96x and decode
  0.76-0.86x (run `20261226_194944`: Qwen3 Q4 10568 / 292 vs 16104 / 385).
* This laptop has large run-to-run noise (±10-20% or more, and worse when other
  apps are busy), so treat small differences as noise.

Qwen3-4B-Instruct-2507 Q4_K_M (2.32 GiB) fits the 8 GB card fully: `--fit`
plans 37/37 units, f16 KV ctx 4096 (est 2376 + 576 MiB, spare 3635 MiB), and
`--fit -c 0` grows the context to 29696 (4176 MiB KV). Greedy 24 tokens match
llama.cpp exactly on CUDA. Bench pp256/tg64: nyala CUDA 3533 / 76.5 tok/s vs
llama-bench 2657 / 78.4 (1.33x prefill, 0.98x decode); CPU 95.5 / 15.1 vs
98.4 / 16.7 (0.97x / 0.90x).

Speculation with a draft model (CUDA, Qwen3-4B target, bench -n 96): on a
prose prompt, the hybrid drafter with Qwen3-0.6B Q8_0 draft gives 95-98 tok/s
(1.24-1.29x over 75-77 tok/s) at any `--spec N` from 2 to 6 (adaptive draft
length); the Q4_K_M draft with `--spec 6` gives 96-97 tok/s (was 79.8 with a
fixed K=6). On a repeated code prompt the n-gram drafter takes over: with the
Q4 draft and `--spec 8`, decode rises from 76.5 to 583 tok/s (7.6x, all 88
drafts accepted, exact text) vs 127 tok/s for draft-only speculation. On CPU a
draft model helps little (K=3: 16.6 -> 18.5 tok/s; K=2 was slower).

Larger model on the 8 GB card (`--fit`, Qwen3-30B-A3B-Instruct-2507 Q4_K_M,
17.7 GiB weights, pp256/tg64): the planner puts 49/49 layers on the GPU with
34/48 expert layers kept on CPU (5933 MiB GPU weights, 384 MiB f16 KV, ctx
4096); measured 122 tok/s prefill and 30.7 tok/s decode on CUDA, versus 57.9 /
16.7 on pure CPU. llama-bench with all experts forced to CPU (`-ot exps=CPU`)
measured 113.4 / 25.5 in the same shape, and pure CPU 60.8 / 19.3 (nyala CPU:
57.9 / 16.7). Greedy text matches llama.cpp exactly on CPU and with `--fit`, and
`--fit` output equals an explicit `-ngl 49 --n-cpu-moe 34 -c 4096 --kv-type f16`
run.

Scheduler op-offload autotune (`--op-offload auto`, CUDA, -t 6, ctx 1024,
pp256/tg64): on GPT-OSS-20B MXFP4 `--fit -c 512`, prefill rises from 99.3 to
243.5 tok/s (2.45x) and decode stays at 36.8 (was 36.2); auto picks on and
measures 244.3 / 37.0, versus llama-bench 274 / 36.8 (0.89x prefill, 1.01x
decode; prefill was 0.36x before). Granite 3.1-3B `--cpu-moe` prefill rises
from 241 to 791 tok/s and decode from 63.9 to 71.0; auto picks on (780 /
71.2). Qwen3-0.6B `-ngl 14` prefill rises from 844 to 4125 tok/s. Qwen3-30B-A3B
`--fit` drops from 125 to 115 tok/s prefill with op-offload on (11.4 GB upload
per batch is not amortized), so auto picks off (119 / 32.1). `--fit -c 0` on
GPT-OSS still loads (ctx 12032, 309 MiB free) and keeps the prefill gain
(239.5 / 35.1).

Gemma-2-2B-It Q4_K_M and OLMo-2-0425-1B-Instruct Q4_K_M (CUDA, `--fit -c 1024
-b 256`, pp256/tg64, single runs): Gemma 2 4725 / 103.0 tok/s vs llama-bench
5701 / 107.4 (0.83x / 0.96x); OLMo 2 8954 / 190.9 vs 9978 / 243.2 (0.90x /
0.78x; decode noise is large on this laptop, an earlier run gave 221.3). Both
plan fully on GPU.

Competitive benchmark against llama.cpp and Ollama 0.40 with the same GGUF
weights (`bench/compete.py`, run `20261228_171821_compete`; ctx 4096, prompt
~256 tokens, 64 generated tokens, greedy; median of 2 runs; nyala uses its
automatic plan/batch and flash attention; Ollama is unloaded before each nyala
run; llama-bench decode at depth 256):

| model | device | nyala pp/tg | llama.cpp pp/tg | Ollama pp/tg | nyala vs llama | nyala vs Ollama |
|---|---|---|---|---|---|---|
| qwen3-0.6b Q4_K_M | CUDA | 16737 / 367.3 | 18842 / 368.8 | 12162 / 258.3 | 0.89x pp, 1.00x tg | 1.38x pp, 1.42x tg |
| qwen3-0.6b Q4_K_M | CPU | 652 / 76.7 | 666 / 79.7 | 611 / 74.9 | 0.98x pp, 0.96x tg | 1.07x pp, 1.02x tg |
| gemma3-1b Q4_K_M | CUDA | 11598 / 210.3 | 12029 / 205.6 | 5082 / 173.9 | 0.96x pp, 1.02x tg | 2.28x pp, 1.21x tg |
| gemma3-1b Q4_K_M | CPU | 175.8 / 49.3 | 186.4 / 50.6 | 190.7 / 51.7 | 0.94x pp, 0.98x tg | 0.92x pp, 0.95x tg |

* Decode: nyala matches llama.cpp on CUDA (1.00-1.02x) and is 1.21-1.42x faster
  than Ollama; CPU decode is 0.96-0.98x of llama.cpp.
* Prefill: nyala is 0.89-0.96x of llama.cpp; against Ollama it is 1.38-2.28x
  on CUDA and 0.92-1.07x on CPU. Ollama prefill numbers vary between runs
  (earlier qwen3 CUDA measured 21.2k tok/s vs 12.2k here), so treat single-run
  prefill gaps as noisy.
* Earlier run (median of 3, forced `-b 256`, not unloaded):
  `20261227_203944_compete`; qwen3 CUDA nyala/llama/Ollama prefill
  17403/19497/21153 tok/s, decode 364.3/363.5/264.8 tok/s; gemma3 CUDA
  12216/12874/5917 and 210.7/205.2/176.6.
* Speculative decoding (`--spec 8`, opt-in, greedy) on repeated code:
  Qwen3-0.6B CUDA n=96 goes from 390 to 2506 tok/s (6.4x, 88/88 drafts
  accepted) after moving verify argmax to the device; on fresh prose it is
  0.91x of the non-speculative run, and gating pauses drafting for 32 tokens
  after two full rejects. Ollama does not enable n-gram speculation for plain
  GGUF models by default.
* Memory/context: Qwen3-4B Q4_K_M on CUDA with 4096-token prefill: q8_0 KV with
  rotation uses 612 MiB vs 1152 MiB f16 and decodes 69.6 vs 65.1 tok/s
  (single run); `--fit -c 0` grows context to 29696 with f16 KV on the 8 GB
  card, while Ollama 0.40 defaults to 4096 context under 24 GiB VRAM. Sliding
  window ring KV is parity with llama.cpp b13656 (both ~2705 MiB at 131072 for
  Gemma3-4B).

Memory features (CUDA, Qwen3-0.6B Q4_K_M / Granite Q4_K_M, pp256):
* Partial offload: `-ngl 14` moves Qwen3 to 117 MiB GPU + 256 MiB CPU weights
  (1074 / 126 tok/s pp/tg vs 11175 / 211 all-GPU with op-offload off; with the
  automatic op-offload probe on, Qwen3 reaches 4125 / 134); `--cpu-moe` moves
  Granite from 1863 MiB to 119 MiB GPU weights (270 / 72 with op-offload off,
  780 / 71.2 with auto; still faster than the pure CPU run 199 / 58). VRAM is
  saved; speed drops as layers move to CPU.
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
last-prompt-token logits; latest full run `tests/results/20261227_195737`:
12 PASS, 12 INFO, 0 FAIL after the generic layer builder, covering qwen3,
granite, llama-3.2-1b, qwen2 and gemma3-1b; gemma3-1b has a third ~870-token
prompt that wraps the 768-row sliding-window ring cache. Gemma 2 and OLMo 2
were checked with the same verify logic (stamp `20261227_195610`): 4 PASS,
4 INFO, 0 FAIL; both cases are now in `verify.py`):

* CPU logits are bit-identical to llama.cpp (`maxdiff 0.00000`, `KLD 0`) for
  all 9 models on all prompts (including the Gemma 3 ring-wrap prompt); greedy
  text is exact.
* CUDA logits are very close to llama.cpp: Qwen3 Q4 `KLD 0.000000/0.000000`
  (max diff 0.0011/0.0169), Qwen3 Q8 `KLD 0.000003`, Granite MoE
  `KLD 0.000001/0.000008`, Llama-3.2-1B `KLD 0.000063/0.000002` (max diff
  0.077/0.066), Qwen2-0.5B max diff 0.00000, Gemma3-1B `KLD 0.000004/0.000011`
  on short prompts and 0.001812 on the ~870-token ring-wrap prompt (text and
  argmax exact); Gemma2-2B `KLD 0.000002` (max diff 0.022/0.130) and
  OLMo2-1B `KLD <= 0.000005` (max diff 0.054/0.057); all argmax same and all
  CUDA greedy texts exact. Attention softcap on Gemma 2 works on both the CUDA
  flash-attention path and the CPU manual path.
* GPT-OSS-20B MXFP4 is checked by `tests/gpt_oss.py --long` against
  llama-completion (`-ncmoe 13`, CUDA): greedy text is exact on a short prompt
  and on a 345-token prompt that passes the sliding-window ring (RESULT:
  PASS). It is not in `verify.py` (12 GB model, logits reference is slow).
  Gemma-3-4B Q4_K_M greedy
text was checked against llama-completion on CPU and CUDA (exact, including the
linear RoPE scaling on the global layers). Before moving the tied embedding
head to the GPU, Qwen3 Q4 prompt 0 differed at a near tie after 64 chars
(`KLD 0.0010`).
* Qwen3-30B-A3B (qwen3moe) is not in `verify.py` (full CUDA does not fit an
  8 GB card); greedy text was checked against llama-completion CPU on the
  default prompt (exact) and hybrid `--fit` output equals explicit flags.
* Granite MoE prompt 1 earlier failed (KLD 0.026). Matching llama.cpp's graph
  order (`up` before `gate`, routing weights expanded first, `swiglu_split`)
  fixed it.

## Known limits and next steps

* Competitive gaps after this round (latest compete run, RESULTS 24): prefill
  is 0.89-0.96x of llama.cpp; CPU decode is 0.96-0.98x of llama.cpp; CUDA
  decode matches llama.cpp and is 1.21-1.42x Ollama; Ollama prefill varies
  between runs (one run 0.82x on qwen3 CUDA, the next 1.38x), so it is not a
  stable advantage yet. `serve` still handles one request at a time while
  Ollama also serializes by default. In `serve`, greedy n-gram speculation is
  automatic; CLI speculation remains opt-in because `--spec 8` costs about 9%
  on fresh prose and can flip a near-tie greedy token there.
* Measurements are noisy on this laptop. CUDA prefill/decode are close to
  llama.cpp (0.90-1.03x / 0.90-0.96x), and CPU decode is at parity at the same
  KV depth (0.96-1.00x; see RESULTS 3h). CPU decode drops with context depth in
  both engines because attention over more KV costs about 1.9 ms per 256
  cached tokens. The small remaining CUDA decode gap is tracked in issue #5.
* Dense partial offload saves VRAM but loses speed; an expert cache in VRAM
  (issue #12) is the next memory feature. The auto-fit planner reserves a fixed
  512 MiB margin instead of modeling compute buffers exactly, and trusts the
  device's reported free memory (WDDM can report stale numbers while other apps
  hold VRAM).
* Quantized KV needs flash attention, and CUDA needs matching K/V types; q4_0
  KV remains lossy even with rotation and can change outputs (use q8_0).
* Sliding-window layers (Gemma 3, GPT-OSS) use a packed ring KV cache of
  `pad(swa_window + batch - 1, 256)` rows (e.g. 1280 rows for Gemma 3 4B,
  512 rows for GPT-OSS-20B at the default batch), so their KV memory and
  attention cost stay constant at long context. The ring cannot rewind more
  than roughly one batch behind the newest position; the engine never needs
  that (speculative rollback is bounded by the verify batch). Gemma 3 4B with
  `--fit -c 0` grows to 131072 tokens of context on the 8 GB card. Gemma 3
  27B's different attention scale (`query_pre_attn_scalar` 168) is not handled;
  1B/4B/12B use the standard 1/sqrt(head_dim).
* GPT-OSS-20B hybrid placement now matches llama.cpp decode (37.0 vs 36.8
  tok/s) and reaches 0.89x prefill (244 vs 274 tok/s) with `--op-offload auto`
  (was 93 tok/s prefill). CPU-only prefill is still slower (32 vs 39-48
  tok/s). The op-offload probe uploads CPU expert weights on every large-batch
  ubatch, so it wins only when the batch gain pays for the upload: it helps
  GPT-OSS and Granite `--cpu-moe`, and it loses on Qwen3-30B-A3B (auto keeps
  it off). The probe adds its timing cost to startup for hybrid models. The GGUF must be loaded whole in RAM+VRAM (about 11.5 GiB of
  weights); `--fit` chooses 13 CPU expert layers and ~12k context on this
  card. The chat (harmony) template is not built in: the tokenizer loads it
  from the GGUF but nyala does not apply chat templates yet (issue #16), so
  raw completion works, and chat needs a pre-formatted prompt. On CPU the
  greedy text can differ from llama.cpp after a few tokens because of the
  same flash-attention vs softmax rounding (matching each llama.cpp setting on
  its own path); CUDA greedy text is exact.
* The llama.cpp fallback is `serve`-only: `generate` and `bench` still need a
  natively supported model. The fallback does not use Nyala's prefix cache,
  n-gram speculation or expert split (`--n-cpu-moe` is not mapped onto
  llama-server flags), runs one slot (`-np 1`) so text requests are serialized,
  and needs a local `llama-server.exe` + DLLs in `runtime/llama/` (or
  `--llama-server PATH`). The model's plan/placement shown in `/v1/system` for a
  fallback model is approximate.
* The web UI has no authentication and is meant for localhost use. It was
  checked in desktop Chromium only; chat history is kept in page memory (not
  persisted), and chat does not upload files. Image editing uses one reference
  image.
* The automatic planner trusts the device's reported free memory and a fixed
  512 MiB margin; it approximates KV growth and does not know architecture
  metadata for models it cannot run natively (for example `lfm2`).
* Tokenizer and chat template still come from `llama.dll` vocabulary code; the
  goal is an own BPE/SPM tokenizer + template engine (issues #13, #16).
* CPU weights are copied into a buffer; mmap zero-copy is not implemented yet
  (issue #10).
* No multi-sequence batching; `serve` handles one request at a time (SSE
  streaming is supported, concurrent requests are not); no auth.
* The server prefix cache holds one entry (the last request's tokens); restart
  clears it. Cached-prefix logits differ from a cold prefill by tiny
  batch-shape rounding (KLD ~0.006), which can flip a near-tie greedy token.
* Speculative decoding is greedy-only: sampled (temperature > 0) runs ignore
  `--spec`. The n-gram drafter speeds up repeated or copy-heavy text (6.4x on a
  repeated-code bench with `--spec 8`) and can be slightly slower on fresh
  prose (measured 0.91x on Qwen3-0.6B CUDA with `--spec 8`; after two full
  rejects n-gram drafting pauses for 32 tokens). The optional draft model
  (`--spec-model`, CLI only, not `serve`) helps on prose too (measured 1.29x on
  Qwen3-4B with a Qwen3-0.6B Q8 draft after the device-argmax change), with
  gains that depend on how often the draft agrees with the target. The verify batch has a
  different shape from the single-token decode graph, so a near-tie greedy
  token can flip: repeated-code output is exact, fresh-prose text differed from
  the non-speculative run in one 96-token test.
* Only tested on this laptop; other hardware, OSes and GPUs are unverified.
* Implemented architectures: `qwen3`, `qwen2`, `llama` (3.x dense),
  `qwen3moe`, `granitemoe`, `gemma3`, `gemma2`, `olmo2` and `gpt-oss`.
  `qwen4exp` and other architectures are not implemented; per-layer head-count
  arrays are not supported yet. Gemma 2 27B's attention scale rule is coded
  from llama.cpp (46 layers) but only 2B was tested. OLMo 2 sliding-window
  layers and YaRN are coded from llama.cpp but the tested 1B model has no
  sliding window.

## Tests and benchmarks

```bash
cd inference-engine
python tests/verify.py              # correctness vs llama.cpp, writes tests/results/<stamp>/
python tests/serve_prefix.py cuda   # server prefix cache check (cuda or cpu)
python tests/auto_fit.py            # auto-fit planner checks against real plans
python tests/auto_plan.py           # default auto planning, overrides, CPU fallback, /v1/system plan
python tests/spec_decode.py         # n-gram speculation correctness and speedup checks
python tests/product_api.py         # web UI page, streaming chat, async image job, models API
python tests/fallback.py            # llama.cpp fallback proxy and automatic fallback (LFM2)
python tests/image_offload.py       # image CPU offload, memory-error retry and learning
python tests/storage.py             # local GGUF import and hard-link dedupe
python tests/pull_hf.py             # HF quant matching and --dry-run (network; skips offline)
python bench/run_bench.py           # nyala vs llama-bench, writes bench/results/<stamp>/
python bench/compete.py             # nyala vs llama.cpp vs Ollama (same GGUF weights)
python bench/compete.py --reps 3 --batch 0   # automatic nyala batch, median of 3
python tests/image_api.py           # unified text + image API (needs `nyala serve` running)
python tests/serve_concurrent.py    # control endpoints + queued requests under text load
python bench/image_compete.py       # image engine benchmark vs sd-server direct and sd-cli
```

## Reused components and licences

See [docs/ATTRIBUTION.md](docs/ATTRIBUTION.md). Summary: ggml and llama.cpp
(MIT, from the `b13656-mix-68a3149` prebuilt runtime bundle, including its CPU
variant DLLs and matching headers), llama-server.exe (MIT, same bundle) as an
optional managed fallback text subprocess, stable-diffusion.cpp (MIT) as a
managed image subprocess, w64devkit/MinGW toolchain, and model files under
their own licences. The `nyala` source code is MIT licensed (see
[LICENSE](LICENSE)).
