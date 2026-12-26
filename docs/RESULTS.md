# nyala results

All numbers are measured on this laptop (RTX 4060 Laptop 8 GB, i7-13620H,
64 GB RAM, Windows 11). They are not claims about other hardware.

**Measurement noise.** This laptop gives large run-to-run differences when
other apps use the CPU or GPU: CUDA nyala prefill moved between 10.5k and
16.1k tok/s across process runs with no code change, and one full benchmark
run taken while many browser processes were open (`bench/results/20261226_210113`)
was much lower for both engines. Treat small differences as noise and compare
ranges, not single runs. Ranges below show every run we kept.

## 1. Benchmark: nyala vs llama.cpp

Method: `bench/run_bench.py`.
* nyala: `bench --bench-tokens 256 -n 64 -c 1024 -b 256 --flash-attn 1`,
  synthetic token ids, one same-shape warm-up before timing, median of 3 runs.
  The timed decode excludes the first decode step (graph build/capture).
* llama.cpp: `llama-bench -p 256 -n 64 -r 3 -t 6` with `-dev none` (pure CPU,
  `-ngl 0`) or `-ngl 99` (CUDA).
* A correction: `llama-bench -ngl 0` without `-dev none` still runs matmuls on
  CUDA through op-offload (~3380 tok/s pp256), so earlier CPU numbers in this
  file were wrong and are replaced here.

Corrected run `bench/results/20261226_194944/`:

| model | device | engine | flash | prefill tok/s | decode tok/s | nyala/llama prefill | nyala/llama decode |
|---|---|---|---:|---:|---:|---:|---:|
| qwen3-0.6b-Q4_K_M | cpu | nyala | 1 | 783.0 | 85.7 | 0.99x | 0.82x |
| qwen3-0.6b-Q4_K_M | cpu | llama.cpp | 1 | 792.0 | 104.0 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cpu | nyala | 0 | 643.3 | 57.5 | - | - |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 1 | 10568.4 | 292.3 | 0.66x | 0.76x |
| qwen3-0.6b-Q4_K_M | cuda | llama.cpp | 1 | 16103.6 | 384.9 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 0 | 8757.5 | 200.6 | - | - |
| qwen3-0.6b-Q8_0 | cpu | nyala | 1 | 324.4 | 65.0 | 1.01x | 0.89x |
| qwen3-0.6b-Q8_0 | cpu | llama.cpp | 1 | 320.0 | 72.9 | 1.00x | 1.00x |
| qwen3-0.6b-Q8_0 | cuda | nyala | 1 | 10798.4 | 214.3 | 0.57x | 0.76x |
| qwen3-0.6b-Q8_0 | cuda | llama.cpp | 1 | 18969.5 | 280.5 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | nyala | 1 | 198.8 | 57.6 | 1.03x | 0.83x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | llama.cpp | 1 | 193.4 | 69.6 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | nyala | 1 | 5447.3 | 218.4 | 0.77x | 0.84x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | llama.cpp | 1 | 7048.9 | 260.2 | 1.00x | 1.00x |

Earlier clean run `bench/results/20261226_135551/` (before offload/KV/MoE
graph changes; CUDA rows only, CPU rows were measured incorrectly there):

| model | nyala CUDA pp / tg | llama CUDA pp / tg |
|---|---|---|
| qwen3 Q4_K_M | 16094 / 330 | 16722 / 385 |
| qwen3 Q8_0 | 18614 / 249 | 20764 / 285 |
| granite Q4_K_M | 6992 / 243 | 7622 / 262 |

So over all clean runs: CPU prefill 0.99-1.03x, CPU decode 0.82-0.89x;
CUDA prefill 0.66-0.96x, CUDA decode 0.76-0.86x of llama-bench. The CUDA
prefill gap is not stable enough on this laptop to call it a trend.

Flash attention effect (Qwen3-0.6B Q4_K_M, run 194944):
* CPU: prefill 643 -> 783 tok/s (+22%), decode 57.5 -> 85.7 tok/s (+49%).
* CUDA: prefill 8758 -> 10568 tok/s (+21%), decode 201 -> 292 tok/s (+46%).

## 2. Partial offload (PR #22, CUDA, pp256 / tg64)

Qwen3-0.6B Q4_K_M, last N layer units on GPU (`-ngl`):

| config | GPU weights | CPU weights | pp | tg |
|---|---|---|---|---|
| all GPU | 251 MiB | 122 MiB | 11175 | 211 |
| -ngl 20 | 170 MiB | 203 MiB | 1731 | 147 |
| -ngl 14 | 117 MiB | 256 MiB | 1074 | 126 |
| -ngl 8 | 64 MiB | 308 MiB | 756 | 110 |
| -ngl 0 (cuda device) | 0 | 373 MiB | 487 | 83 |

Granite 3.1 3B-A800M Q4_K_M, first N layers' routed experts on CPU
(`--n-cpu-moe`):

| config | GPU weights | CPU weights | pp | tg |
|---|---|---|---|---|
| full GPU | 1863 MiB | 59 MiB | 5509 | 192 |
| --n-cpu-moe 10 | 1310 MiB | 612 MiB | 761 | 126 |
| --n-cpu-moe 20 | 781 MiB | 1141 MiB | 411 | 95 |
| --n-cpu-moe 32 | 119 MiB | 1803 MiB | 273 | 71 |
| --cpu-moe | 119 MiB | 1803 MiB | 270 | 72 |

`--cpu-moe` frees ~1.7 GiB of VRAM and is still faster than pure CPU
(Granite CPU run: 198.8 / 57.6 tok/s). Splitting a dense model gains VRAM,
not speed.

## 3. Quantized KV cache (PR #24, CUDA, ctx 1024, Qwen3-0.6B Q4_K_M)

| KV type | KV | pp256 | tg16 |
|---|---|---|---|
| f16 | 112 MiB | 10523 | 172 |
| q8_0 | 60 MiB | 11293 | 171 |
| q4_0 | 32 MiB | 10718 | 165 |

Speed differences are inside noise; the gain is memory (q8_0 halves, q4_0
quarters KV). Logits vs llama.cpp with the same KV type, greedy argmax:
* Qwen3 CUDA q8_0 KLD 0.012, same argmax, same greedy text as f16.
* Qwen3 CPU q8_0 KLD 0.10, same argmax.
* Granite CUDA q8_0 KLD 0.027, same argmax.
* Qwen3 CUDA q4_0 KLD 0.82, **different argmax** and different greedy text.
  This matches the known result that q4_0 K loses quality without a Hadamard
  rotation; q8_0 is the recommended quantized type.

### 3b. Hadamard rotation for quantized KV (issue #28)

Qwen3-0.6B Q4_K_M, prompt "The capital of France is", greedy 24 tokens.
`KLD vs f16 ref` compares the last-prompt-token logits with llama.cpp's f16
KV reference on the same device; `llama q4_0` is llama.cpp's own q4_0 KV run.

| device | KV | rot | KLD vs f16 ref | text start |
|---|---|---|---:|---|
| CUDA | f16 | auto off | 0.0165 | Paris. The capital of France is also ... |
| CUDA | q8_0 | off | 0.0331 | Paris. The capital of France is also the Republic... |
| CUDA | q8_0 | on | 0.0184 | Paris. The capital of France is also the country... |
| CUDA | q4_0 | off | 3.83 | the largest city in France... |
| CUDA | q4_0 | on | 5.55 | a place where the government ... |
| CPU | q8_0 | off | 0.0676 | Paris. The capital of France is also the country... |
| CPU | q8_0 | on | 0.0206 | Paris. The capital of France is also the Republic... |
| CPU | q4_0 | off | 3.07 | a city of the world... |
| CPU | q4_0 | on | 2.12 | the capital of France, and ... |

Reference llama.cpp runs: q8_0 KLD vs f16 ref 0.0158 (CUDA) / 0.0221 (CPU);
q4_0 KLD vs f16 ref 5.91 (CUDA) / 3.93 (CPU). So q4_0 is lossy in llama.cpp
too; rotation helps nyala q4_0 match llama q4_0 on CUDA (KLD 0.82 -> 0.25
between the two q4_0 runs) but does not make q4_0 a quality choice.

Speed cost of rotation (`bench` pp256/tg64, q8_0 KV, median of 5 interleaved
runs, Qwen3-0.6B Q4_K_M):

| device | rot off pp / tg | rot on pp / tg |
|---|---|---|
| CPU | 757.5 / 88.1 | 716.8 / 87.7 |
| CUDA | 11473 / 201.8 | 11002 / 201.7 |

Decode is unchanged inside noise. Prefill runs 4-5% lower with rotation on,
with overlapping run ranges; the F32 Hadamard matmuls are the likely cost.
Granite MoE (head_dim 64) also loads and runs with q8_0 KV on CPU, CUDA, and
split offload (`-ngl 10`).

### 3c. Server KV prefix cache (issue #29)

`tests/serve_prefix.py`, Qwen3-0.6B Q4_K_M, ctx 1024, greedy, `serve` with
prefix cache on and off. "TTFT" is the wall time of a request with max_tokens=1
on a 542-token prompt (HTTP round trip included).

| device | check | cache off | cache on |
|---|---|---:|---:|
| CPU | 542-token prompt, 1 token | 807-898 ms | 27.3 ms (540 cached tokens) |
| CPU | 401-token prompt, 8 tokens | 663-670 ms | 111 ms (399 cached tokens) |
| CUDA | 542-token prompt, 1 token | 93.2 ms | 38.6 ms (540 cached tokens) |
| CUDA | 401-token prompt, 8 tokens | 84 / 74 ms | 85 / 74 ms (noise) |

Other checks (both devices): repeated prompt reports cached_tokens=3 of 5 and
same text; multi-turn chat reuses 28 of 44 prompt tokens; a different prompt
evicts the entry (next cached_tokens=0); long-prompt greedy text is identical
with cache on and off; cache on/off chat texts are identical.

Numerical note: a prefix-cached prefill reads prefix KV rows that were computed
in an earlier, differently shaped batch. On CPU the K/V projection rows differ
by 0-5 bytes of F16 (<= 0.0005), and logits differ from a cold prefill with KLD
0.0055 (Qwen3 CPU) and 0.002-0.007 (Granite CUDA), argmax same. This can flip a
near-tie greedy token on a short prompt (`country` vs `Republic` after 57-64
matched characters); it is not caused by the cache logic (chunked prefill
without cache shows the same diff). The last two prompt tokens are recomputed
as a prefill batch; the cache is single-entry and is cleared on error/restart.

### 3d. Auto-fit planner (issue #11)

`tests/auto_fit.py`, RTX 4060 Laptop 8 GB, free device memory 7099 MiB,
margin 512 MiB, default ctx 4096. "allowed" is the budget after the margin.

| model | cap | allowed | chosen plan | est GPU weights + KV | actual |
|---|---|---:|---|---:|---:|
| Qwen3-0.6B Q4 | none | 6587 | 29/29 units, f16, ctx 4096 | 251 + 448 = 699 | 250.9 + 448.0 |
| Qwen3-0.6B Q4 | none, `-c 0` | 6587 | 29/29 units, f16, ctx 32768 (grown) | 251 + 3584 = 3835 | 250.9 + 3584.0 |
| Qwen3-0.6B Q4 | 800 | 288 | 17/29 units, q8_0 (rot), ctx 4096 | 143 + 136 = 279 | 143.4 + 136.0 |
| Granite 3B-A800M | none | 6587 | 33/33 units, ncmoe 0, f16, ctx 4096 | 1863 + 256 = 2119 | 1862.7 + 256.0 |
| Granite 3B-A800M | 1200 | 688 | 33/33 units, ncmoe 27/32, f16, ctx 4096 | 411 + 256 = 667 | 410.8 + 256.0 |
| Granite 3B-A800M | 900 | 388 | 33/33 units, ncmoe 32/32, f16, ctx 4096 | 119 + 256 = 375 | 119.0 + 256.0 |

Estimates match the engine's actual GPU allocation within about 1 MiB on every
case. Greedy text from a `--fit` run equals an explicit run with the chosen
`-ngl`, `--n-cpu-moe`, `--kv-type` and `-c` flags. A 100 MiB cap fails cleanly
on `--device cuda` ("device budget too small") and falls back to CPU on
`--device auto`; `--fit` on `--device cpu` logs that no GPU placement is needed;
`serve --fit --max-vram-mib 1200` starts and passes `/health`. The planner keeps
the requested KV type (and q8_0 as a near-f16 fallback) over lowering layers or
using q4_0; a 512 MiB margin is reserved instead of modeling compute buffers.

### 3e. Greedy n-gram speculative decoding (issue #19)

`bench -p <prompt> -n 96 --temp 0 --spec 8 --json`, median of 5 interleaved
runs (Granite: 3 runs), ctx 1024, batch 256. "accept" = accepted drafts /
drafted tokens; target model only (no draft model).

| model | device | prompt | spec off tg tok/s | spec on tg tok/s | ratio | accept |
|---|---|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4 | CUDA | number sequence | 217.2 | 614.4 | 2.83x | 1.000 |
| Qwen3-0.6B Q4 | CUDA | repeated code | 220.2 | 597.7 | 2.71x | 1.000 |
| Qwen3-0.6B Q4 | CUDA | prose (self-repeating) | 188.6 | 341.2 | 1.81x | 0.924 |
| Qwen3-0.6B Q4 | CPU | number sequence | 100.7 | 249.1 | 2.47x | 1.000 |
| Granite 3B-A800M | CUDA | repeated code | 203.7 | 640.9 | 3.15x | 1.000 |

Tuning on repeated code (CUDA, 3 runs each): draft length 4 -> 566.7 tok/s,
8 -> 597.7, 16 -> 590.0; `--spec-min-match 2` with length 8 -> 597.4. On CPU
with the number sequence, length 16 -> 292.9 tok/s vs 95.4 without. Draft
length 8 and suffix match 3 are good defaults.

`tests/spec_decode.py` checks: CPU greedy text with `--spec 8` and with
`--spec 4 --spec-min-match 2` is exact on repeated code and number prompts; CUDA
is exact on those copy-heavy prompts; context-boundary generation (`-c 256
-n 200`) matches exactly and does not fail when the verify batch no longer fits
(falls back to single-token decode); bench speedup on the number prompt is
2.29-3.00x across CPU/CUDA in the test run; `serve --spec 8` returns text equal
to the CLI and the prefix cache still reports cached tokens after a speculative
request.

Numerical note: the verify batch (`spec_max+1` tokens) has a different shape
from the single-token decode graph, so its logits differ by tiny rounding. On
prose, after 126 matched characters the CPU greedy run with `--spec 4
--spec-min-match 2` flipped a near tie (`Republic of France` vs `French
Republic`), and a CUDA run with `--spec 8` flipped after 64 chars; copy-heavy
prompts match exactly on CPU and CUDA. Draft lookup scans at most the last
1024 tokens; batches are padded to `spec_max+1`, so a short draft still pays
the full verify size. Sampled requests (`temperature > 0`) ignore `--spec`.

### 3f. Prefill batch-size sweep

`bench pp256/tg64`, Qwen3-0.6B Q4, median of 3 per batch size:

| device | b=64 | b=128 | b=256 | b=512 | b=1024 |
|---|---:|---:|---:|---:|---:|
| CUDA pp | 6970 | 9209 | 12465 | 12406 | 12691 |
| CPU pp | 738 | 726 | 747 | 744 | 741 |
| Granite CUDA pp | 3189 | 4422 | 6503 | 5922 | 6076 |

Decode is flat across batch sizes (CUDA 201-215, CPU 86-92). The CLI default
was raised from 128 to 256 (commit 064ebcc).

## 4. Correctness vs llama.cpp

Method: `tests/verify.py` (greedy 24 tokens; last-prompt-token logits via
`build/ref_logits.exe`, both engines on the same runtime DLLs; CPU reference
runs with the model restricted to the CPU device).
Latest run: `tests/results/20261226_230552/` (5 PASS, 5 INFO, 0 FAIL, 0 WARN).

| case | greedy text | logits max diff | KLD(llama ‖ nyala) | argmax | status |
|---|---|---:|---:|---|---|
| qwen3 Q4_K_M / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q4_K_M / cuda / prompt 0 | differs after char 64 | 0.297 | 0.0010 | same | PASS |
| qwen3 Q4_K_M / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q4_K_M / cuda / prompt 1 | exact | 0.266 | 0.000013 | same | PASS |
| qwen3 Q8_0 / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q8_0 / cuda / prompt 0 | exact | 0.0218 | 0.000003 | same | PASS |
| granite MoE / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| granite MoE / cuda / prompt 0 | exact | 0.445 | 0.0022 | same | PASS |
| granite MoE / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| granite MoE / cuda / prompt 1 | exact | 0.371 | 0.0037 | same | PASS |

Notes:
* CPU logits are bit-identical to llama.cpp CPU now (the earlier CPU
  differences came from the reference run not being pure CPU).
* CUDA logits are close to llama.cpp; 4 of 5 CUDA greedy texts are exact.
  Qwen3 Q4 prompt 0 differs at a near tie ("country of France" vs "country.")
  after 64 characters, while logits stay close (KLD 0.0010).
* Granite MoE prompt 1 earlier failed the strict check (KLD 0.026). Two
  experiments found the cause: `GGML_CUDA_DISABLE_FUSION=1` dropped KLD to
  0.0014, and matching llama.cpp's graph construction (up before gate, routing
  weights expanded first, `ggml_swiglu_split`) brought it to 0.0037 with fusion
  on (PR #25). It now passes.

Additional split checks (not in verify.py):
* Qwen3 Q4_K_M CUDA vs llama.cpp with the same split (`-ngl 14/20/99`):
  KLD 0.0056 / 0.015 / 0.001, argmax same in all three.
* Granite `--n-cpu-moe 10` greedy text matches llama.cpp exactly.
* CUDA `-ngl 0` gives the same greedy text as the pure CPU run.

## 5. Progress during this session (same machine, Qwen3-0.6B Q4_K_M)

| step | CUDA decode tok/s | CUDA pp256 tok/s | notes |
|---|---:|---:|---|
| eager graph per eval, manual attention | ~95 | ~1400 (unwarmed) | initial version |
| persistent decode graph + padded KV buckets (`set_rows`) | ~240 | ~7000 | CUDA graph replay works |
| flash attention + persistent prefill graph + bench warm-up | ~330 | ~16100 | clean run |
| CPU: manual eager -> repack + FA + persistent graphs | 87 -> 80 | 341 -> 650 | CPU prefill improved 1.9x |
| persistent CPU thread pool | no change | no change | within noise; kept for parity |
| partial offload, KV quantization, swiglu_split graph | ~280-330 | ~10.5-16k | large noise on this laptop |

Unsuccessful or neutral experiments kept on record:
* Persistent CPU threadpool: attached and logged, but A/B showed no gain
  outside noise (~±10%). Kept, not claimed as a speedup.
* q4_0 KV cache: saves 4x KV but changes the argmax; do not use without a
  rotation fix.
* Dense partial offload: works and saves VRAM, but CPU layers make prefill
  and decode slower; it is a fit feature, not a speed feature.

## 6. Environment notes

* CUDA: driver 12.7, runtime in the bundle 12.4; prebuilt `ggml-cuda.dll`
  (sm 70-120), GPU RTX 4060 Laptop 8 GB (CC 8.9).
* CPU: `ggml-cpu-alderlake.dll` selected by the loader from the variant DLLs;
  `CPU_REPACK` q4_K_8x8 kernels used for quantized weights.
* `-c 0` auto-fit example: Qwen3-0.6B Q4_K_M on CUDA with f16 KV picks context
  27648; with `-ngl 14` it picks 32768; `serve -c 0` now auto-fits too
  (PR #23).
* Header note: the pinned `reference/llama_b13656_mix/include/llama.h` matches
  the runtime up to `moe_cache_size`; the runtime has extra fields before the
  booleans in `llama_context_params`, so writing `cp.op_offload` corrupts the
  struct (crashed `ref_logits`). The fix avoids writing that field and forces
  CPU by device list.
