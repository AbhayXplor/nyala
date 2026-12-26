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

## Why padded buckets and `set_rows`

A naive decode graph rebuilds every token because the KV view width
(`n_kv = n_past + 1`) and cache copy offsets change, which prevents CUDA graph
replay. nyala instead:

* stores each layer's K and V cache as a 2D tensor `[kv_embd, n_ctx_pad]` in F16,
  where rows are token positions and `n_ctx_pad` is a multiple of 256;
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
  mask `[bucket, n_tokens]`, `n_kv_max = bucket`, F32 accumulation. On CUDA this
  gave logits that match llama.cpp to ~0.001 max diff and `KLD ~ 0`.
* Manual path (`--flash-attn off`): `ggml_mul_mat(k, q)` (with
  `ggml_prec_set_acc(..., GGML_PREC_F32)`), `ggml_soft_max_ext` with the mask,
  `ggml_mul_mat(v, kq)`. Useful as a reference and when FA is unavailable.

## Memory and placement

* Weights: one backend buffer on the chosen device; on CPU, quantized matmul
  weights that pass `ggml_backend_dev_supports_op` for `MUL_MAT`/`MUL_MAT_ID` are
  placed in the CPU backend's `CPU_REPACK` extra buffer type (interleaved
  `q4_K_8x8` etc.), while `token_embd.weight` and norms stay in the normal CPU
  buffer (needed for `GET_ROWS` / element-wise ops).
* KV cache: one F16 buffer for all layers, sized from `n_ctx_pad`.
* Guards: `model_load` rejects weights that do not fit free device memory;
  `Engine::init` rejects KV cache that does not fit; `-c 0` computes the largest
  context (multiple of 256, at most 32768) that fits after weights plus 256 MiB
  headroom.
* Future work: partial offload (`--n-gpu-layers`) with per-layer weight buffers
  and per-device KV partitions; KV quantization; mmap zero-copy.

## Sampling

Greedy (`--temp 0`) or top-k / top-p sampling with repeat penalty. The RNG is a
xorshift-based generator seeded by `--seed`.

## API server

`src/serve.cpp` implements a small Winsock HTTP/1.1 server with a tiny JSON
parser. It loads the model once and resets the engine KV between requests.
Requests are handled sequentially; streaming is not supported.
