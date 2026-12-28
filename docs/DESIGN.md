# nyala design notes

## Execution model

`Engine::eval(tokens)` has two paths that share one graph builder:

1. **Prefill** (`n_tokens > 1`): graph built for `(n_tokens, bucket)` and reused
   while that shape repeats. Inputs are written with `ggml_backend_tensor_set`.
2. **Decode** (`n_tokens == 1`): one persistent graph per bucket, reused for
   every token until `n_past + 1` crosses a 256-token bucket boundary. Because
   node pointers, shapes and graph uid stay constant, the CUDA backend captures
   the graph on first use and replays it (`CUDA Graph id ... reused`), removing
   per-kernel launch overhead (~1150 nodes per token for Qwen3-0.6B).

**Greedy readback.** The decode graph ends with the logits matrix `[n_vocab, 1]`
and an `ggml_argmax` node `[1]`. For greedy requests on GPU, `Engine::eval(...,
/*greedy_argmax=*/true, &tok)` fetches 4 bytes from the argmax node instead of
the whole logits row (0.6-0.8 MB for 151k-202k vocabularies) and the host does
no scan. The verify graph (speculative decoding) adds `ggml_argmax` over all
`n_tokens` rows and fetches `n_tokens` int32 values; `Engine::argmax_row`
reads them, so a verify step no longer copies `n_tokens * n_vocab` floats.
`logits_row` remains for callers that need full logits. CPU keeps the host
path (logits fetch + scan).

**Speculation gating.** A failed verify step evaluates `1 + drafts` tokens for
one accepted token. Both the CLI loop and `serve` therefore count full rejects:
after two in a row, n-gram drafting pauses for 32 tokens and then retries.
Accepted draft runs are unchanged (acceptance > 0 resets the counter). The
draft-model path (`--spec-model`) is not gated: its adaptive draft length
already handles rejects, and it still pays off at K=1.

## Architectures

`src/model.cpp` parses the architecture metadata and validates shapes. It sets
feature flags on `HParams`, and `src/engine.cpp` builds every layer through one
generic builder (`build_layer_generic`) that reads those flags. A new dense or
softmax-routed MoE architecture needs only an arch entry, a metadata block and
validation flags, not new layer code. `gpt-oss` keeps its own builder
(attention sinks, `swiglu_oai`, biased top-k router).

Flags: `f_attn_norm` (pre-attention norm; off for `olmo2`), `f_qk_norm`
(per-head Q/K RMS norm), `f_qk_norm_full` (RMS norm over the whole Q/K
projection before the head split), `f_geglu` (GeGLU tanh instead of SwiGLU),
`f_post_attn_norm` / `f_post_ffn_norm` (sandwich norms on sublayer outputs
before the residual add), `attn_logit_softcap` and `final_logit_softcap`
(`cap * tanh(x / cap)`), plus the existing `embedding_scale`, `residual_scale`,
`logit_scale`, `swa_window` / `swa_pattern`, MoE counts and `n_ff_shexp`.
Q/K/V/O biases are detected from tensors. The pre-FFN norm is used when
`ffn_norm.weight` exists (`olmo2` has none). Attention softcap is passed to
`ggml_flash_attn_ext`; on the manual path it is `scale -> tanh -> scale ->
softmax`. Any architecture with `swa_window > 0 && swa_pattern > 1` gets the
window mask and ring cache on local layers (`is_swa(il)`).

Architecture entries:

* `qwen3`: RMSNorm + GQA attention with QK-norm and RoPE NEOX, SwiGLU FFN.
* `qwen2`: same attention without QK-norm, with q/k/v biases, optional output
  bias, RoPE NEOX.
* `llama`: same attention without QK-norm, RoPE NORM, Llama 3.x frequency
  factors from `rope_freqs.weight` (copied to `blk.N.rope_freqs.weight` so the
  factor follows the layer device), optional attention/output/FFN biases,
  SwiGLU FFN.
* `qwen3moe`: Qwen3 attention + MoE FFN (128 experts, top-8, softmax over all
  experts, renormalize, `mul_mat_id` + `swiglu_split`, no shared expert).
* `gemma3`: QK-norm attention with a per-layer sliding-window mask on 5 of
  every 6 layers (window from `attention.sliding_window`); sliding-window layers
  use `rope.freq_base_swa` (default 1e4) and scale 1, global layers use
  `rope.freq_base` with optional linear `rope.scaling.factor` (applied as
  `freq_scale = 1/factor`, e.g. 4B/12B); four RMS norms per layer (post-attn
  and post-FFW norm applied to the sublayer output before the residual add),
  GeGLU (`geglu_split`, tanh approximation), embedding scale sqrt(n_embd).
  The engine builds two mask inputs (causal and sliding-window) and picks one
  per layer.
* `gemma2`: embedding scale sqrt(n_embd), no QK-norm, GeGLU, sandwich norms,
  attention logit softcap (50) and final logit softcap (30), sliding window
  (pattern 2 default: even layers local; key
  `attention.sliding_window_pattern` if present), RoPE NEOX. Attention scale
  1/sqrt(head_dim); 46-layer (27B) models use 1/sqrt(n_embd/n_head).
* `olmo2`: no pre-attention norm and no pre-FFN norm; RMS norm over the full Q
  and K projections (`attn_q_norm` width n_embd, `attn_k_norm` width
  kv_heads*head_dim) before the head split; post-attention and post-FFW norms
  on the sublayer outputs before the residual add; SwiGLU, RoPE NEOX; optional
  sliding window (default pattern 4).
* Sliding-window ring cache (Gemma 3, Gemma 2, OLMo 2 with SWA, `gpt-oss`): every layer has its own
  row count `kv_rows[il]`: global layers keep `n_ctx_pad` rows, sliding-window
  layers keep a ring of `R = min(n_ctx_pad, pad(swa_window + max(n_batch,128) -
  1, 256))` rows. Position `p` is written to row `p % R` (a second index input
  `k_idxs_swa` carries the ring rows for local layers). `R >= W + batch - 1`
  is required because all `set_rows` writes of a batch run before attention
  reads; it also makes speculative rollback safe (stale rows from rejected
  drafts always map to positions outside the window). The window mask spans
  `min(bucket, R)` rows: row `r` holds the latest position `p = r +
  floor((q - r)/R)*R`; the key is visible iff `q - p < W`. This keeps local
  layers' KV memory and attention cost constant at long context (Gemma 3 4B at
  8192 ctx: 305 MiB KV vs 1067 MiB full-context; ring 1280 rows). The fit
  planner and `-c 0` auto context use the same per-layer row counts.
* `gpt-oss`: RMSNorm + post-attention norm; GQA (64 heads / 8 KV heads, head
  dim 64) with Q/K/V/O biases and attention sinks (`blk.N.attn_sinks.weight`,
  one logit per query head added to the softmax denominator via
  `ggml_flash_attn_ext_add_sinks` / `ggml_soft_max_add_sinks`); even layers are
  sliding-window 128 (pattern 2, ring cache 512 rows at batch 256), odd layers
  are full attention; RoPE NEOX over all 64 dims with YaRN (`freq_scale =
  1/factor`, `ext_factor = 1`, `n_ctx_orig = 4096`, beta 32/1; ggml applies the
  `1 + 0.1*ln(factor)` mscale itself, `attn_factor` is passed as 1); MoE FFN
  with 32 experts top-4, MXFP4 expert weights plus per-expert biases
  (`ggml_add_id`), router logits + bias, top-4 chosen on the raw logits and
  softmax over only those 4 logits, `ggml_swiglu_oai(gate, up, 1.702, 7.0)`;
  expert tensors (weights and biases) follow `--n-cpu-moe`. The architecture
  string is read as `gpt-oss` or `gptoss`.
* `granitemoe`: attention without QK-norm, RoPE NORM, scales, shared expert,
  MoE FFN.

## Why padded buckets and `set_rows`

A naive decode graph rebuilds every token because the KV view width
(`n_kv = n_past + 1`) and cache copy offsets change, which prevents CUDA graph
replay. nyala instead:

* stores each layer's K and V cache as a 2D tensor `[kv_embd, n_ctx_pad]` in
  F16 (or Q8_0 / Q4_0 with `--kv-type`), where rows are token positions and
  `n_ctx_pad` is a multiple of 256;
* writes new rows with `GGML_OP_SET_ROWS` using an `I64` index input tensor
  filled with `n_past` each step (no node parameter changes);
* reads attention over a `ggml_view_3d` of the first `bucket = pad256(n_past + n)`
  rows and masks positions after the current token with `-INFINITY` in an input
  mask tensor.

This gives stable graph topology for 256 tokens at a time, the same idea as
llama.cpp's KV padding (`GGML_PAD(..., 256)`), implemented in our own graph
builder. The cost is a small amount of wasted attention work on masked rows at
short contexts (small on GPU; one reason CPU decode is slightly below the eager
version).

## Attention

* Flash attention (default): `ggml_flash_attn_ext(q, k, v, mask, scale)`, F16
  mask `[bucket, n_tokens]`, `n_kv_max = bucket`, F32 accumulation. For
  quantized caches the K/V views use the quantized per-head row size, and new
  rows are written from an F32 source (CUDA `set_rows` requirement).
* Quantized KV needs flash attention and F16/Q8_0/Q4_0 with widths divisible
  by the block size (32); CUDA needs matching K and V types.
* Manual path (`--flash-attn off`): `ggml_mul_mat(k, q)` (with
  `ggml_prec_set_acc(..., GGML_PREC_F32)`), `ggml_soft_max_ext` with the mask,
  `ggml_mul_mat(v, kq)`. Useful as a reference and when FA is unavailable.
  Attention logit softcap (`gemma2`) uses the `logit_softcap` argument of
  `ggml_flash_attn_ext` on the flash path and explicit `scale -> tanh -> scale`
  before `softmax(scale=1)` on the manual path.

## Memory and placement

* Weights: placed per tensor. `-ngl` selects the last N layer units for the
  GPU (blocks plus the output head). `token_embd.weight` follows the head
  device: when embeddings are tied (no `output.weight`) it is the output head,
  so a GPU head reads it on the GPU and `model_fit_plan` counts it in the head
  bytes. On CPU it stays in the normal buffer for `GET_ROWS` and is not
  repacked. `--n-cpu-moe N` keeps routed expert tensors (`*_exps.weight`) of
  the first N layers on CPU while the rest of their layer stays on GPU. GPU weights go to
  one GPU buffer, CPU weights to one CPU buffer; on CPU, quantized matmul
  weights that pass `ggml_backend_dev_supports_op` for `MUL_MAT`/`MUL_MAT_ID`
  are placed in the CPU backend's `CPU_REPACK` extra buffer type (interleaved
  `q4_K_8x8` etc.), while `token_embd.weight` and norms stay in the normal CPU
  buffer (needed for `GET_ROWS` / element-wise ops).
* KV cache: one GPU buffer and one CPU buffer; each layer's K and V tensors are
  allocated on the device of the layer's weights. KV size uses
  `ggml_row_size` per type.
* Scheduler: `ggml_backend_sched` with `op_offload` chosen per model by
  `Engine::autotune` (`--op-offload auto`, default). With `op_offload` on, the
  scheduler copies host weights (CPU expert tensors) to the GPU for large-batch
  ops such as prefill; this is the same mechanism llama.cpp uses for hybrid
  MoE prefill. It costs one upload per ubatch, so the autotune probe runs a real
  prefill batch of `min(256, n_batch, n_ctx)` tokens (warm-up + two timed runs,
  faster kept, with `op_offload` off and on) and picks on only when it is at
  least 3% faster (`on < off * 0.97`). Models with single-device placement skip
  the probe.
  `--op-offload on|off` fixes the choice; `NYALA_OP_OFFLOAD=1|0` overrides the
  probe. The probe runs after model load and KV allocation; its time is part
  of the startup time.
* GPU host I/O: inputs use `ggml_backend_tensor_set_async` on the backend
  stream. Logits use `ggml_backend_tensor_get_async` into a pinned host buffer
  (`ggml_backend_dev_host_buffer_type`, grown on demand) plus one
  `ggml_backend_sched_synchronize`, then a host copy. The verify graph copies
  all rows once into `v_logits_host`.
* Guards: `model_load` rejects GPU weights that do not fit free device memory;
  `Engine::init` rejects KV cache that does not fit; `-c 0` (`model_auto_ctx`)
  computes the largest context (multiple of 256, at most 32768) that fits after
  GPU weights plus 256 MiB headroom, counting only GPU layers' KV.
* Future work: expert cache in VRAM, auto-fit planner, mmap zero-copy.

## Sampling

Greedy (`--temp 0`) or top-k / top-p sampling with repeat penalty. The RNG is a
xorshift-based generator seeded by `--seed`.

## Automatic planning

`apply_plan()` in `src/main.cpp` runs before weights load for `generate`,
`bench`, `serve` and `plan`. It runs the fit planner (`src/model.cpp`,
`model_fit_plan`) when `--fit` is given, or by default when no placement flag
(`-ngl`, `--n-cpu-moe`, `--kv-*`) was set and `--no-auto` was not given.

* Budget: `min(free device memory, --max-vram-mib) - 512 MiB` margin.
* Objective: maximize GPU layer units, then keep the requested KV type, then
  minimize routed experts kept on CPU. KV quality tiers: requested/f16, then
  q8_0 (safe with Hadamard rotation), then q4_0 as a last resort. If the
  requested context does not fit, context shrinks by halves down to 256.
* Auto context: 4096 baseline. If `-c` was not set, the planner tries 8192 and
  accepts it only when the placement, expert split and KV types are unchanged
  and at least 768 MiB stays spare. `-c 0` keeps the grow-into-spare behavior.
* Prefill batch: when no `-b` was given, a fully GPU-resident plan (all layer
  units on GPU, no CPU expert layers) with ctx >= 512 and >= 4 GiB spare after
  weights + KV raises the batch from 256 to 512. The auto plan stores and
  prints the chosen `batch`; explicit `-b` and CPU, partially offloaded or
  tight-budget plans keep the requested/default value.
* Fallback: on `--device auto`, if device init fails or no plan fits, the
  device becomes CPU. On an explicit `--device cuda`, the error is returned.
* Output: the selected flags are applied to the options; the plan (mode,
  device, placement, KV, context, estimates, reason) is logged as `[auto]` or
  `[fit]`, printed by `nyala plan`, sent to `serve` and exposed as `plan` in
  `GET /v1/system`.

After load, `Engine::autotune()` still probes scheduler op-offload with a real
prefill batch (kept only when >= 3% faster), so the two automatic decisions
compose: placement first, then op-offload for that placement.

## Text fallback via llama.cpp

`serve_run()` first tries the built-in engine unless `--text-backend llama`.
On load failure (or immediately for `llama`) with `--text-backend auto` it
looks for `llama-server.exe` (`--llama-server`, `NYALA_LLAMA_SERVER`,
`runtime/llama/llama-server.exe`, or beside the ggml dir) and starts it with
`-m`, `-c`, `-t`, `-ngl` (from the plan/device), `-b`, `-np 1`, `--no-webui`,
`-a <model id>`. The child gets a kill-on-close Job Object, log file
`models/.cache/llama-server.log`, and stderr/stdout redirected to that log.
Readiness is polled on `GET /health` for up to 180 s (ready = HTTP 200).

When active, `GET /v1/system` reports `text_backend: llama.cpp` and
`fallback_reason`, and `/v1/completions` and `/v1/chat/completions` are proxied
over loopback to llama-server. The proxy forwards the raw request body, reads
the upstream status/headers, relays chunked SSE incrementally as
`text/event-stream` with `Connection: close`, and buffers JSON responses
(honoring `Content-Length`). Image routes, UI, model listing and system info
are unchanged; the built-in engine state is freed before the fallback starts.

## Hugging Face download matching

`pull_generic` lists a repository with the HF tree API and selects `.gguf`
files whose path contains the requested quantization as a whole token: the
characters before and after the quant string must be `-`, `_`, `.`, `/`, `\\`
(or the start/end of the path). This prevents `Q4_XS` from matching `IQ4_XS`
or `Q4_K_M` from matching a longer name. When nothing matches, the error
lists up to ten available `.gguf` files so users can pick the right quant
(for example a different quant of an uncensored/abliterated repository).
`hf://user/repo/path/file.gguf` and `hf://user/repo:QUANT/file.gguf` download
a specific file directly. `--dry-run` lists the exact URLs and destinations
(and recipe files) without downloading, which makes quant selection testable
without pulling large weights. `tests/pull_hf.py` checks token-exact matching,
uncensored repo dry-run, recipe dry-run and URL dry-run against the public HF
API (skips cleanly when offline).

## Shared storage: import and dedupe

`nyala import PATH.gguf [--name NAME]` adds a local GGUF to the model store
without duplicating weights when possible. The destination is
`models_dir/<name>/<file name>`; `name` defaults to the file name without
`.gguf`. If the source is already under `models_dir`, import reports
`already` and changes nothing. Otherwise it creates a hard link
(`CreateHardLinkA`) on the same NTFS volume, which shares the file's disk
blocks with no extra space; when a hard link is unavailable (for example a
different volume), it copies the file through a temporary file and renames it
into place. An existing destination with identical content is upgraded to a
hard link when possible; different content is never overwritten. `--name`
rejects separators, colons and `..`, so import cannot write outside the model
store. `--json` reports source, destination, bytes, method
(`hardlink`/`copy`/`already`) and `saved_bytes`.

`nyala dedupe [--apply] [--models] [--runtime] [--json]` finds identical model
and runtime files. It scans `models_dir` for weights (`.gguf`, `.safetensors`,
`.onnx`, `.bin`, at least 1 MiB) and the runtime root derived from
`--ggml-dir` (plus `--sd-dir` if outside it) for `.dll`, `.exe`, `.lib` files
(at least 256 KiB), skipping reparse points, `.cache`, `.git` and `outputs`.
Paths are canonicalized with `GetFullPathNameA`. Files are grouped by exact
size first and only files whose size occurs more than once are hashed (64-bit
FNV-1a over the whole file); hash-matched duplicates are byte-compared before
any change. The default is a dry-run report of groups and reclaimable bytes.
With `--apply`, each extra copy is verified equal and replaced by a hard link
to the first file in the group through a temporary rename, so a failure never
deletes data. Files already sharing an inode are skipped. Identical content is
required; files that differ only in name or location are not merged.

## External Ollama engine

If `-m` is not a local file, `serve --text-backend auto` (or `ollama`) asks the
local Ollama server (`ollama_default_url`; loopback `http://` only) for its
model list and version with `ollama_discover`. A model name resolves by exact
match, `<name>:latest`, or a unique name before the tag. The model is
benchmarked once with `probe_ollama_model`: a warm-up request loads the model,
then two `/api/generate` requests with `raw: true`, `temperature: 0`,
`seed: 7`, the workload-aware probe prompt and 12 predicted tokens; prefill and
decode rates come from `prompt_eval_count/prompt_eval_duration` and
`eval_count/eval_duration`. The better balanced score is kept. The experience
key (`make_ollama_select_key`) includes hardware, URL, model, Ollama version,
workload and Nyala build, so a cached score is reused until one of those
changes. Requests are proxied with raw body forwarding and the top-level
`model` field set to the resolved Ollama name; JSON and SSE streaming follow
the llama.cpp proxy path. Nyala's n-gram speculation is off for this engine,
and context, sampling defaults and the model store stay under Ollama's control.
Forced local backends with a model name, missing models and an unreachable
Ollama return clear errors before serving.

## Same-model Ollama candidate for local GGUF files

`gguf_signature` reads a local GGUF header (architecture, block count,
embedding and feed-forward length, attention head counts, key/value head
length, `general.file_type`). `ollama_match_model` asks the local Ollama server
for `/api/tags` and `/api/show` and accepts a model whose `model_info` has the
same architecture, block count, embedding length, feed-forward length, head
counts and key/value head length. Quantization must match exactly when the
local `general.file_type` is known; an explicit `--ollama-model NAME` skips the
metadata check and selects a named installed model instead. `nyala tune` and
`serve` resolve this candidate for local GGUF files and include the matched
model, URL and Ollama version in the experience cache key, so installing a new
Ollama model triggers one fresh three-engine benchmark.

The probe uses `probe_ollama_model` with the same workload-aware prompt text as
the built-in and llama.cpp probes. Selection keeps the built-in engine unless
a challenger's score is higher than `nyala_score * (1 + 0.25)`; among qualified
challengers the highest score wins. `tune` probes all available engines and
writes the winner. When Ollama wins a fresh `serve` benchmark, the external
engine is activated with `ext.local_fallback = true`, so HTTP requests are
proxied to Ollama with the model rewritten while the local GGUF remains
available. On a proxy connection failure (502) with recovery allowed,
`serve_recover_ollama` increments `fail_ollama`, quarantines the Ollama choice
after repeated failures, stops the external state and starts the best local
engine (llama.cpp if its cached score qualifies, otherwise built-in). The
request is then handled locally and `/v1/system` reports `source: recovered`.
A cached Ollama choice whose matching model is no longer installed switches to
a local engine the same way. Forced `--text-backend ollama` with a local GGUF
requires a match (auto or `--ollama-model`) and fails clearly otherwise.

## Image low-VRAM CPU offload

`ImageManager.low_vram` is `auto` (default), `on` or `off` from
`--image-low-vram`. `image_generate` records the recipe's weight bytes in
`active_weights_bytes` before starting sd-server. `image_server_ensure`
decides whether to add `--offload-to-cpu --backend clip=cpu,vae=cpu`:

* `on` always adds it;
* `auto` adds it when recipe weights + 1 GiB overhead exceed the total VRAM
  reported by the ggml GPU device (`total_b`, not free memory, so another
  loaded model does not by itself force offload);
* an earlier successful reactive retry (learned `low_vram`) adds it;
* `off` disables it.

The offload flags keep model weights in RAM and put the text encoder and VAE
on CPU while diffusion stays on GPU. `image_server_ensure` logs `[image] low
VRAM offload: ...` and sets `image_selection.offload = "cpu"` with a reason.
`--image-max-vram VALUE` is forwarded to sd-server as `--max-vram`. On a
request failure classified as memory-related, `image_generate` retries in
this order: VAE tiling (if off), then a fresh server with CPU offload (when
`low_vram != off` and offload is not active yet), then the raw execution
baseline. The reactive offload decision is marked `learn_offload`; only after
the retried request succeeds does `image_note_low_vram_learned` persist
`low_vram: true` in the image experience entry and update the selection, so a
failure that offload does not fix (for example an extreme explicit
`--image-max-vram` cap) is not remembered as a working offload choice.

## Web UI

`src/ui_html.h` holds one self-contained HTML page (inline CSS/JS, no external
fetches). `GET /` (and `/ui`, `/index.html`) returns it with
`Content-Type: text/html; charset=utf-8`. The page calls only the public API:
`/v1/system`, `/v1/models/local`, `/v1/chat/completions` (SSE via `fetch`
stream), `/v1/images/generations|edits` (async submit), `/v1/jobs/{id}` and
`/v1/jobs/{id}/cancel`. It uses system fonts and a light/dark color scheme.

## API server

`src/serve.cpp` implements a small Winsock HTTP/1.1 server with a tiny JSON
parser. Every connection runs on its own worker thread. Text requests use the
built-in engine and serialize on `g_engine_cs`; image, job, model-listing,
system, health and UI routes do not take that lock. When the llama.cpp fallback
or the external Ollama engine is active, text requests are proxied to it
instead (llama.cpp runs one slot; external requests serialize on the same
lock). Completions and chat support SSE streaming
(`stream: true`): one JSON chunk per token, then a finish chunk and `[DONE]`.
Errors after the stream headers are sent become an error chunk.

## Automatic engine and method selection

`src/auto.cpp` owns a small persistent experience store at
`models/.cache/nyala_experience.json` (under `--models-dir`, ignored by git) and
the probes that fill it. The store has a `text` array (max 64 entries) and an
`image` array (max 32 entries); entries older than 30 days are ignored.

**Text selection.** A text key is `text|v1|hardware|model fingerprint|plan
fingerprint|workload|nyala build + llama-server build`. Hardware is the device
name, total memory and thread count; model is path, size and mtime; plan is the
automatic placement, KV types, batch and threads. `serve --text-backend auto`:

1. Reuse a stored decision (no benchmark). A stored built-in incompatibility
   (for example `lfm2`) skips the built-in load attempt entirely.
2. Otherwise load the built-in engine when the model is compatible. The engine
   probe (`probe_nyala_loaded`) and the llama.cpp probe (`probe_llama_server`)
   use the same workload-aware prompt (`probe_prompt_text_for`: about 103 tokens
   for `chat`, 239 for `even`, 477 for `long` at context >= 1024, capped for
   small contexts; one repeated text unit, so token counts match) and 12
   generated tokens, take two timed samples and keep the better balanced
   result. Models <= 4 GiB are benchmarked by default (`--engine-bench auto`);
   `on` benchmarks any model and upgrades a cached heuristic; `off` uses the
   heuristic only.
3. Score each engine with `selection_score`: the harmonic mean of the weighted
   prefill and decode rates (`chat` 0.3/0.7, `long` 0.8/0.2, `even` 0.5/0.5).
   llama.cpp is chosen only when its score is at least 25% higher than the
   built-in engine (switch cost, chat-template behavior parity, probe noise).
4. On runtime failure the request is retried after `serve_recover_text`: restart
   llama.cpp, else switch to the built-in engine if it is compatible, else mark
   the engine failed. Failure counters increment; after repeated failures the
   engine is quarantined for that key. Recovery state, scores, source
   (`bench`, `cache`, `heuristic`, `fallback`, `forced`, `recovered`) and fail
   counters are returned by `GET /v1/system.engine_selection`.

**External Ollama selection.** When `-m` is a model name instead of a local
GGUF file, `serve` uses the Ollama path above: engine `ollama`, basis
`external`, source `external`, `cache` or `forced`, with the native score in
`engine_selection.ollama`. A cached Ollama decision is reused without a new
probe after the model is confirmed present in `/api/tags`.

`nyala tune -m MODEL [--workload ...] [--json]` runs both probes explicitly and
saves the winner with `basis=bench`. llama-server is started with
`llama_server_command`, mapping the plan to `-ngl`, `-ncmoe`, `-ctk/-ctv`,
`-fa`, `-b`, `-c`, `-t`, `-np 1 --no-webui`.

**Image selection.** An image key is `image|v1|hardware|recipe|sd-server build`.
The entry stores the chosen attention kernel (`attn`), whether it was tuned,
the failed kernel list, the benchmark scores and a learned VAE tiling threshold
(`tiling_over_px`, default 2.5 MP). `image_generate` resolves the kernel before
starting sd-server: explicit `--image-attn` wins; otherwise the tuned/learned
kernel is used when it is not marked failed, else the fastest successful tuned
score not marked failed, else the runtime order `sage2++`, `flash`, `sage`,
`sage2`, backend default (`auto`). A failed kernel is recorded in the store and
the current request retries once with the backend default. A memory failure
below the current tiling threshold retries with tiling enabled and lowers the
learned threshold to just below that image size on success.
`nyala tune --tune-image` benchmarks candidate kernels at 256x256, 1 step after
a 128x128 warm-up (two timed runs per kernel) and saves the fastest working one
and the failed list. It then benchmarks quality-gated execution options
(`linear_i8`, step caches `spectrum`/`dbcache` and combinations; `--tune-opt
off|LIST`) at 512x512, 4 steps: two timed runs per option, PNG decode through
Windows WIC, plus the raw baseline image as reference; the entry stores
`opt_tuned`, per-option `ms`/`diff`/`error` (`opts`) and `opt_failed`.
`image_generate` resolves the execution option before starting sd-server:
explicit `--image-linear`/`--image-cache-mode` flags win (source `user`); else
`--image-opt auto|balanced` picks the fastest ok option not in `opt_failed`
with mean pixel diff <= 12/255 (raw baseline always allowed), `speed` uses 25,
`quality` forces the raw baseline. `--linear-type` is a startup flag, so a
running local sd-server is stopped and restarted when the resolved linear type
changes; `cache_mode`/`cache_option` are sent in each job payload. If an
optimized option fails, it is added to `opt_failed`, saved, and the request is
retried once with the raw baseline (session state `opt_fallback`). The outcome
is exposed in `GET /v1/system.image_selection` (`opt_level`, `opt_name`,
`opt_source` baseline/tuned/user/fallback, `linear`, `cache_mode`,
`cache_option`, `opt_diff`, `opt_ms`, `opt_failed`); `nyala engines [--json]`
summarizes engines, methods and store entries. With an external `NYALA_SD_URL`
server only per-request cache fields are applied, not the linear flag.

**Execution strategy: automatic greedy speculation.** `serve` enables n-gram
speculative decoding for greedy requests when the user did not pass `--spec`:
`spec = 8`, `spec_min_match = 5` (stricter than the explicit/CLI default 3 so
fresh prose rarely proposes rejected drafts), `spec_auto = true`. An explicit
`--spec N` sets the draft length and keeps suffix match 3 unless
`--spec-min-match` is given; `--spec 0` disables speculation. Sampled requests
ignore speculation. `/v1/system.speculation` reports `enabled`, `draft_tokens`,
`kind`, `automatic` and `min_match`; the startup log states whether speculation
is automatic, explicit or off.
