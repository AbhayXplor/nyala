# CLI and HTTP API

Run Nyala from the project checkout with the launcher that adds the runtime
DLL directory to `PATH`:

```bash
bash scripts/nyala.sh [global options] <command> [options]
bash scripts/nyala.sh --help
```

Global options usually go before the command. `--help` is the source of truth
for the full option list; the main options are listed below.

## Commands

| Command | Purpose |
|---|---|
| `devices` | List ggml backend devices and free memory. |
| `info -m MODEL.gguf` | Show GGUF metadata, architecture and tensor statistics. |
| `generate -m MODEL.gguf -p PROMPT` | Generate text to stdout (alias: `gen`). |
| `bench -m MODEL.gguf [--bench-tokens N]` | Measure prefill and decode (synthetic tokens when `-p` is omitted). |
| `serve -m MODEL` | Start the HTTP API, built-in web UI and lazy image backend. |
| `plan -m MODEL.gguf [--json]` | Show the automatic placement/context/KV/batch plan without loading weights. |
| `tune -m MODEL.gguf [--workload MODE]` | Benchmark compatible text engines and cache the winner. |
| `tune --tune-image --recipe RECIPE` | Benchmark image attention kernels and execution options. |
| `engines [--json]` | Show available engines, optimization methods and learned state. |
| `image --recipe RECIPE -p PROMPT` | Generate or edit an image (alias: `img`). |
| `pull TARGET [--dry-run]` | Download a short-name model/recipe, `hf://repo:QUANT`, HF file URL or direct URL. |
| `models [--json]` | List local text models and installed image recipes. |
| `import PATH.gguf [--name NAME]` | Add a local GGUF to the model store (hard link when possible, else copy). |
| `dedupe [--apply] [--models] [--runtime]` | Find or hard-link identical model/runtime files. |
| `version` | Print the version. |

## Common options

| Option | Meaning |
|---|---|
| `--device auto\|cpu\|cuda` | Device selection (`auto` falls back to CPU). |
| `-t N` | CPU threads (default: detected physical cores). |
| `-c N` | Context size; `0` grows into spare device memory (multiple of 256). |
| `-b N` | Prefill batch (default 256; automatic planning may raise it to 512 when >= 4 GiB stay spare). |
| `-ngl N`, `--n-cpu-moe N`, `--cpu-moe` | Manual GPU layer and MoE expert placement overrides. |
| `--kv-type f16\|q8_0\|q4_0`, `--kv-k`, `--kv-v`, `--kv-rot on\|off` | KV cache type and Hadamard rotation (`q8_0` recommended for quantized KV). |
| `--auto`, `--no-auto`, `--fit`, `--max-vram-mib N` | Automatic planning (default), manual defaults, explicit fit, or a capped budget. |
| `--flash-attn on\|off`, `--op-offload auto\|on\|off` | Attention path and scheduler host-weight offload choice. |
| `--spec N`, `--spec-min-match M`, `--spec-model PATH` | Greedy speculation: n-gram drafts and optional same-vocabulary draft model. |
| `--temp`, `--top-k`, `--top-p`, `--seed`, `--repeat-penalty` | Sampling (greedy by default). |
| `--chat`, `--system TEXT` | Apply the model chat template for CLI generation. |
| `--models-dir DIR`, `--ggml-dir DIR`, `--sd-dir DIR` | Local store/runtime directories. |
| `--port N`, `--host ADDR` | `serve` listen address (default `127.0.0.1:8080`). |
| `--text-backend auto\|nyala\|llama\|ollama` | Text engine choice for `serve`/`tune`. |
| `--engine-bench auto\|on\|off`, `--workload auto\|chat\|long\|even` | Engine probe policy and scoring weights. |
| `--llama-server PATH`, `--ollama-url URL`, `--ollama-model NAME` | External engine locations and explicit Ollama pairing. |
| `--prefix-cache on\|off` | `serve`: reuse KV rows for the common prefix of consecutive requests (default on). |
| `--image-idle-ttl SEC`, `--image-attn TYPE`, `--vae-tiling MODE` | Image residency, attention kernel and VAE tiling (see [IMAGE.md](IMAGE.md)). |
| `--image-opt MODE`, `--image-low-vram MODE`, `--image-max-vram VALUE` | Quality-gated image execution, CPU offload and VRAM cap. |
| `--recipe NAME`, `--width W`, `--height H`, `--steps N`, `-o PATH` | Image recipe and sampling/output options. |

## How automatic text engine selection works

For a local GGUF file in `serve` and `tune`:

1. The built-in engine and `llama-server.exe` (if present) are candidates. A
   matching installed Ollama model is added when `/api/show` metadata matches
   architecture, shape and quantization, or when `--ollama-model` is given.
2. Models up to 4 GiB are benchmarked once with the same workload-aware prompt
   (~103 / 239 / 477 tokens for `chat` / `even` / `long`); `--engine-bench on`
   benchmarks any size and upgrades heuristic entries.
3. The weighted prefill/decode score and winner are stored in
   `models/.cache/nyala_experience.json` keyed by hardware, model, plan,
   workload and engine version. Challengers must beat the built-in engine by
   25% to replace it.
4. Runtime failures are recorded; the request is retried on the next local
   engine (built-in or llama.cpp), and repeated failures quarantine the engine.
   Unsupported architectures fall back to `llama-server.exe` when present.

`nyala plan`, `nyala tune --json`, `nyala engines --json` and `GET /v1/system`
explain the choices; `GET /v1/system.engine_selection` reports the engine,
scores, probe length, basis and fallback state.

For `-m NAME` (not a local file), `serve` proxies an installed Ollama model
through the same API and UI after benchmarking it natively. Ollama's store and
settings are never modified.

## HTTP API

`serve` handles one text request at a time; image jobs and control routes run on
worker threads. Text endpoints support `stream: true` with server-sent events.

| Route | Description |
|---|---|
| `GET /` | Built-in web UI (Chat, Image, System). Self-contained; no external assets. |
| `GET /health` | `{"status":"ok"}`. |
| `GET /v1/models` | Active text model plus installed image recipes. |
| `GET /v1/models/local` | Local GGUF list, image recipe readiness and pull catalog. |
| `GET /v1/system` | Version, model, backend, plan, engine selection, speculation, image state. |
| `POST /v1/completions` | OpenAI-style text completion (`prompt`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream`). |
| `POST /v1/chat/completions` | OpenAI-style chat (`messages`, `max_tokens`, `stream`). |
| `POST /v1/images/generations` | Text-to-image (`prompt`, `model`, `size`, `steps`, `seed`, `async`). |
| `POST /v1/images/edits` | Reference edit or inpaint (`image`, optional `mask`, `strength`). |
| `GET /v1/jobs/{id}` | Async image job status, result and timing. |
| `POST /v1/jobs/{id}/cancel` | Cancel a queued or running image job. |

Request/response details for image routes are in [IMAGE.md](IMAGE.md). The
single-entry KV prefix cache is reported in
`usage.prompt_tokens_details.cached_tokens`. Greedy text requests use
automatic n-gram speculation (8 drafts, suffix match 5) unless `--spec` is set;
sampled requests do not speculate. `/v1/system.speculation` shows the active
setting.

## Examples

Text engine tuning and inspection:

```bash
bash scripts/nyala.sh --device cuda plan -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf
bash scripts/nyala.sh --device cuda tune -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --workload chat
bash scripts/nyala.sh engines
```

Model management:

```bash
bash scripts/nyala.sh pull --dry-run hf://unsloth/Qwen3-0.6B-GGUF:Q8_0
bash scripts/nyala.sh pull qwen3-0.6b
bash scripts/nyala.sh import D:/models/MyModel-Q4_K_M.gguf --name my-model
bash scripts/nyala.sh dedupe
bash scripts/nyala.sh dedupe --apply
```

See the [README](../README.md) for installation, screenshots, benchmarks and
developer API examples.
