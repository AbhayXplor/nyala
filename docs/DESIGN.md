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

## Architectures

`src/model.cpp` parses the architecture and validates shapes; `src/engine.cpp`
builds layers per architecture:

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
* Sliding-window ring cache (Gemma 3 and `gpt-oss`): every layer has its own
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
* Scheduler: created with `op_offload=false`. nyala does its own placement, so
  the scheduler must not copy host weights to VRAM behind the memory budget.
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

## API server

`src/serve.cpp` implements a small Winsock HTTP/1.1 server with a tiny JSON
parser. It loads the model once and resets the engine KV between requests.
Requests are handled sequentially. Completions support SSE streaming
(`stream: true`): one JSON chunk per token, then a finish chunk and `[DONE]`.
Errors after the stream headers are sent become an error chunk.
