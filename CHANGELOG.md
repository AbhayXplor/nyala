# Changelog

## Unreleased (v0.2 development)

### Added
- Tied-embedding output head on GPU: `token_embd.weight` now follows the head
  device instead of always staying on CPU. For tied models (no
  `output.weight`, Qwen3-0.6B) the full-vocab output matmul used to run on CPU
  every token (2 of 1013 CUDA graph nodes); now it runs on the GPU. Qwen3
  Q4_K_M on CUDA: GPU weights 251 -> 373 MiB, graph nodes 1013/1013 on CUDA
  (was 1013 CUDA + 2 CPU), steady-state decode graph compute ~5.2 -> 2.6-2.9
  ms/token (bucket 512), n-gram spec decode on repeated code ~598 -> 1000-1260
  tok/s, and CUDA logits now match llama.cpp much closer (Qwen3 Q4 KLD 0.0010
  -> 0.000000, Granite MoE 0.0022/0.0037 -> 0.000001/0.000008, all greedy
  texts exact).
- Pinned host staging buffer with async logits readback
  (`ggml_backend_tensor_get_async` into a host buffer type allocation, then one
  scheduler sync) for prefill/decode/verify logits, and async input uploads
  (`ggml_backend_tensor_set_async`) on the CUDA stream;
  `eval_batch_logits` fetches all verify rows at once and `logits_row` reads the
  host copy.
- Greedy n-gram speculative decoding (`--spec N`, `--spec-min-match M`, default
  off) for `generate`, `bench` and `serve`: n-gram lookahead drafter, fixed-size
  verify graph with all-position logits (`Engine::eval_batch_logits` /
  `logits_row`), greedy acceptance, n_past rollback for rejected rows, stats
  (`spec_drafts/accepted/steps` in JSON and `[spec]` log), doc + tests
  (`tests/spec_decode.py`). Measured 1.8-3.2x decode on repetitive prompts
  (#19).
- Auto-fit planner `--fit` (and `--max-vram-mib` budget cap): scans the GGUF
  tensor directory without loading weights, estimates dense and expert bytes
  plus KV bytes per token, and chooses GPU layer units, `--n-cpu-moe`, KV type
  and context (grows ctx when `-c 0`). Logs `[fit] ...`, applies to generate,
  bench and serve, falls back to CPU under `--device auto`, and adds
  `tests/auto_fit.py` (#11).
- Server KV prefix cache: `serve` keeps the live token sequence of the last
  request, reuses the longest common prefix with the next prompt, prefills only
  the suffix, reports `usage.prompt_tokens_details.cached_tokens` and logs
  `cached=...`; `--prefix-cache on|off` (default on) and
  `tests/serve_prefix.py` check (#29).
- Hadamard rotation for quantized KV caches (`--kv-rot on|off`, default on
  when KV is quantized): Q/K rotated after RoPE, V rotated before the cache
  write, attention output unrotated before `wo`, with per-device F32
  orthogonal matrices and the `GGML_HINT_SRC0_IS_HADAMARD` mul_mat hint (#28).
- Partial GPU offload: `-ngl/--n-gpu-layers N` places the last N layer units
  on the GPU; `--n-cpu-moe N` / `--cpu-moe` keep routed expert tensors on CPU
  while attention stays on GPU. Per-layer KV placement, separate GPU/CPU
  weight and KV buffers, scheduler `op_offload=false`, auto context counts GPU
  memory only, JSON reports GPU/CPU weights and KV (#9, PR #22).
- Quantized KV cache: `--kv-type`, `--kv-k`, `--kv-v` with `f16` (default),
  `q8_0` and `q4_0`; auto context and JSON account for the KV type (#8, PR #24).
- HTTP server: SSE streaming for `/v1/completions` and `/v1/chat/completions`
  with `"stream": true` (#6, PR #27).
- Persistent CPU thread pool and `NYALA_PROFILE=1` timing hooks (#4, PR #21).
- `ref_logits` accepts `REF_KV_T` / `REF_KV_K` / `REF_KV_V`.

### Fixed
- `serve -c 0` now auto-fits the context instead of falling back to 4096
  (#7, PR #23).
- Granite MoE prompt 1 logits now pass the strict check (KLD 0.026 -> 0.0037)
  by matching llama.cpp's MoE graph order and using `ggml_swiglu_split`
  (#14, PR #25).
- Benchmark and correctness harnesses use a true CPU reference
  (`llama-bench -dev none`, CPU-only device list in `ref_logits`); earlier
  CPU prefill ratios were wrong because llama.cpp op-offloaded to CUDA
  (#1, #2, PR #21).
- `ref_logits` crashed for every `ngl` because writing `op_offload` used a
  mismatched struct layout; CPU mode is now selected by device list.

### Changed
- Default prefill batch `-b` raised from 128 to 256: CUDA pp256 prefill rises
  from 9.2k to 12.5k tok/s on Qwen3-0.6B Q4 and from 4.4k to 6.5k on Granite,
  CPU is flat, and CUDA prefill is flat above 256.
- README, DESIGN and RESULTS updated with corrected CPU numbers, run-to-run
  noise, offload and KV quantization results (#20, PR #26).

## 0.1.0

- Initial nyala runtime on ggml: GGUF loader, Qwen3 dense and Granite MoE
  graphs, F16 KV cache with padded buckets and `set_rows`, flash attention,
  persistent decode/prefill graphs with CUDA graph replay, CPU_REPACK weights,
  sampler, CLI (`devices`, `info`, `generate`, `bench`, `serve`), HTTP API,
  verification and benchmark harnesses, pinned ABI headers, docs and name
  research.
