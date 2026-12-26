# nyala results (first version)

All numbers are measured on this laptop (RTX 4060 Laptop 8 GB, i7-13620H,
64 GB RAM, Windows 11). They are not claims about other hardware.

## 1. Benchmark: nyala vs llama.cpp

Method: `bench/run_bench.py`.
* nyala: `bench --bench-tokens 256 -n 64 -c 1024 -b 256 --flash-attn 1`,
  synthetic token ids, one same-shape warm-up before timing, median of 3 runs.
  The timed decode excludes the first decode step (graph build/capture).
* llama.cpp: `llama-bench -p 256 -n 64 -r 3 -t 6` with `-ngl 0` (CPU) or
  `-ngl 99` (CUDA).
* Raw files: `bench/results/20261226_135551/` (per-run JSON, llama-bench text,
  `summary.md`, `results.json`).

| model | device | engine | flash | prefill tok/s | decode tok/s | nyala/llama prefill | nyala/llama decode |
|---|---|---|---:|---:|---:|---:|---:|
| qwen3-0.6b-Q4_K_M | cpu | nyala | 1 | 649.7 | 80.1 | 0.19x | 0.83x |
| qwen3-0.6b-Q4_K_M | cpu | llama.cpp | 1 | 3365.2 | 96.3 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cpu | nyala | 0 | 539.1 | 50.2 | - | - |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 1 | 16094.1 | 329.7 | 0.96x | 0.86x |
| qwen3-0.6b-Q4_K_M | cuda | llama.cpp | 1 | 16721.5 | 384.6 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 0 | 13710.1 | 224.6 | - | - |
| qwen3-0.6b-Q8_0 | cpu | nyala | 1 | 267.1 | 57.4 | 0.12x | 0.86x |
| qwen3-0.6b-Q8_0 | cpu | llama.cpp | 1 | 2228.4 | 66.8 | 1.00x | 1.00x |
| qwen3-0.6b-Q8_0 | cuda | nyala | 1 | 18614.2 | 249.4 | 0.90x | 0.88x |
| qwen3-0.6b-Q8_0 | cuda | llama.cpp | 1 | 20763.9 | 284.6 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | nyala | 1 | 169.4 | 54.4 | 0.23x | 0.86x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | llama.cpp | 1 | 742.8 | 62.9 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | nyala | 1 | 6991.8 | 242.9 | 0.92x | 0.93x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | llama.cpp | 1 | 7622.0 | 261.8 | 1.00x | 1.00x |

Flash attention effect (Qwen3-0.6B Q4_K_M):
* CUDA: prefill 13710 -> 16094 tok/s (+17%), decode 225 -> 330 tok/s (+47%).
* CPU: prefill 539 -> 650 tok/s (+21%), decode 50 -> 80 tok/s (+60%).

Real prompt-processing cross-check on the same 182-token text prompt
(`llama-completion -no-cnv -f prompt -n 1`):
* CPU (-ngl 0 -t 6): llama.cpp 1402 tok/s; nyala bench 624 tok/s (~0.45x).
* CUDA (-ngl 99): llama.cpp 6236 tok/s (29 ms incl. setup); nyala bench
  12458 tok/s (14.6 ms, warm graph).

Note: `llama-bench` CPU `pp256` numbers are 2-3x higher than what
`llama-completion` shows for real text prompt processing on this machine, so
the CPU prefill ratio against `llama-bench` is pessimistic compared with the
text-prompt cross-check.

### Progress during this session (same machine, Qwen3-0.6B Q4_K_M)

| step | CUDA decode tok/s | CUDA pp256 tok/s | notes |
|---|---:|---:|---|
| eager graph per eval, manual attention | ~95 | ~1400 (unwarmed) | initial version |
| persistent decode graph + padded KV buckets (`set_rows`) | ~240 | ~7000 | CUDA graph replay works |
| flash attention + persistent prefill graph + bench warm-up | ~330 | ~16100 | final |
| CPU: manual eager -> repack + FA + persistent graphs | 87 -> 80 | 341 -> 650 | CPU prefill improved 1.9x, decode similar |

## 2. Correctness vs llama.cpp

Method: `tests/verify.py` (greedy 24 tokens; last-prompt-token logits via
`build/ref_logits.exe` using llama.cpp with the same runtime DLLs).
Raw results: `tests/results/20261226_135451/` and `results.json`.

| case | greedy text | logits max diff | KLD(llama ‖ nyala) | argmax | status |
|---|---|---:|---:|---|---|
| qwen3-0.6b-Q4_K_M / cpu / prompt 0 | differs after char 57 | 1.35 | 0.0185 | same | INFO |
| qwen3-0.6b-Q4_K_M / cuda / prompt 0 | exact | 0.00110 | ~0 | same | PASS |
| qwen3-0.6b-Q4_K_M / cpu / prompt 1 | exact | 1.07 | 0.0001 | same | INFO |
| qwen3-0.6b-Q4_K_M / cuda / prompt 1 | exact | 0.0169 | ~0 | same | PASS |
| qwen3-0.6b-Q8_0 / cpu / prompt 0 | exact | 0.369 | 0.0015 | same | INFO |
| qwen3-0.6b-Q8_0 / cuda / prompt 0 | exact | 0.0218 | 0.000003 | same | PASS |
| granite MoE / cpu / prompt 0 | exact | 1.12 | 0.0249 | same | INFO |
| granite MoE / cuda / prompt 0 | exact | 0.0121 | 0.000001 | same | PASS |
| granite MoE / cpu / prompt 1 | exact | 1.45 | 0.103 | same | WARN |
| granite MoE / cuda / prompt 1 | exact | 0.596 | 0.0260 | same | FAIL |

Interpretation:
* On CUDA, logits are effectively identical to llama.cpp for dense Qwen3 and
  for Granite MoE prompt 0, and greedy text is identical in all CUDA cases.
* Granite MoE prompt 1 ("Q: What is 2+2?\nA:") gives identical greedy text for
  24 tokens and the same argmax, but larger logit differences. Most likely
  cause: a near-tie in top-8 expert selection (MoE routing is discrete, small
  numeric differences flip one expert). This is an open item: it fails the
  strict check (KLD <= 0.01) and is recorded as FAIL, not hidden.
* CPU logits differ more from llama.cpp CPU. Note llama.cpp's own CPU and CUDA
  logits differ on this machine (`KLD ~0.013` for Qwen3 Q4_K_M), because ggml's
  quantized CPU kernels are sensitive to small numeric changes. On CPU our
  KLD vs llama.cpp is 0.0001-0.10 and greedy text can differ from CUDA/llama
  after several tokens (e.g. Qwen3 prompt 0: "Republic of France" vs "country").

## 3. Environment notes

* CUDA: driver 12.7, runtime in the bundle 12.4; prebuilt `ggml-cuda.dll`
  (sm 70-120), GPU RTX 4060 Laptop 8 GB (CC 8.9).
* CPU: `ggml-cpu-alderlake.dll` selected by the loader from the variant DLLs;
  `CPU_REPACK` q4_K_8x8 kernels used for quantized weights.
* `-c 0` auto-fit example: Qwen3-0.6B Q4_K_M on CUDA picks context 27648
  (weights 373 MiB, KV 3024 MiB, ~256 MiB headroom reserved).
