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

Latest run `bench/results/20261227_151012/` (after the tied embedding head
fix, with llama-3.2-1b and qwen2-0.5b added to the suite):

| model | device | engine | flash | prefill tok/s | decode tok/s | nyala/llama prefill | nyala/llama decode |
|---|---|---|---:|---:|---:|---:|---:|
| qwen3-0.6b-Q4_K_M | cpu | nyala | 1 | 655.9 | 78.0 | 1.01x | 0.82x |
| qwen3-0.6b-Q4_K_M | cpu | llama.cpp | 1 | 648.7 | 94.8 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cpu | nyala | 0 | 548.3 | 52.7 | - | - |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 1 | 17272.7 | 339.1 | 1.03x | 0.90x |
| qwen3-0.6b-Q4_K_M | cuda | llama.cpp | 1 | 16848.0 | 378.7 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 0 | 13778.2 | 228.2 | - | - |
| qwen3-0.6b-Q8_0 | cpu | nyala | 1 | 285.1 | 57.8 | 1.01x | 0.87x |
| qwen3-0.6b-Q8_0 | cpu | llama.cpp | 1 | 282.9 | 66.8 | 1.00x | 1.00x |
| qwen3-0.6b-Q8_0 | cuda | nyala | 1 | 18389.6 | 253.9 | 0.93x | 0.90x |
| qwen3-0.6b-Q8_0 | cuda | llama.cpp | 1 | 19877.5 | 283.5 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | nyala | 1 | 175.6 | 54.2 | 1.00x | 0.89x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | llama.cpp | 1 | 175.2 | 60.6 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | nyala | 1 | 7410.6 | 249.8 | 0.90x | 0.96x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | llama.cpp | 1 | 8240.0 | 259.4 | 1.00x | 1.00x |
| llama-3.2-1b-Q4_K_M | cpu | nyala | 1 | 343.6 | 47.2 | 0.96x | 0.94x |
| llama-3.2-1b-Q4_K_M | cpu | llama.cpp | 1 | 357.1 | 50.4 | 1.00x | 1.00x |
| llama-3.2-1b-Q4_K_M | cuda | nyala | 1 | 12227.6 | 237.2 | 0.95x | 0.95x |
| llama-3.2-1b-Q4_K_M | cuda | llama.cpp | 1 | 12806.7 | 249.9 | 1.00x | 1.00x |
| qwen2-0.5b-Q4_K_M | cpu | nyala | 1 | 288.4 | 89.7 | 0.95x | 0.93x |
| qwen2-0.5b-Q4_K_M | cpu | llama.cpp | 1 | 304.1 | 96.3 | 1.00x | 1.00x |
| qwen2-0.5b-Q4_K_M | cuda | nyala | 1 | 16287.8 | 369.1 | 0.91x | 0.93x |
| qwen2-0.5b-Q4_K_M | cuda | llama.cpp | 1 | 17873.9 | 394.9 | 1.00x | 1.00x |

Previous run `bench/results/20261227_145343/` (after the tied embedding head
fix, 3g; before the new architectures were added; other apps were active on
the laptop during this run, so absolute CPU values are lower, but both engines
are interleaved and hit the same load):

| model | device | engine | flash | prefill tok/s | decode tok/s | nyala/llama prefill | nyala/llama decode |
|---|---|---|---:|---:|---:|---:|---:|
| qwen3-0.6b-Q4_K_M | cpu | nyala | 1 | 653.1 | 77.4 | 1.00x | 0.82x |
| qwen3-0.6b-Q4_K_M | cpu | llama.cpp | 1 | 650.9 | 94.7 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cpu | nyala | 0 | 556.7 | 52.2 | - | - |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 1 | 17049.5 | 337.5 | 1.03x | 0.90x |
| qwen3-0.6b-Q4_K_M | cuda | llama.cpp | 1 | 16506.6 | 375.5 | 1.00x | 1.00x |
| qwen3-0.6b-Q4_K_M | cuda | nyala | 0 | 13579.4 | 230.7 | - | - |
| qwen3-0.6b-Q8_0 | cpu | nyala | 1 | 267.6 | 56.5 | 0.96x | 0.90x |
| qwen3-0.6b-Q8_0 | cpu | llama.cpp | 1 | 277.8 | 62.8 | 1.00x | 1.00x |
| qwen3-0.6b-Q8_0 | cuda | nyala | 1 | 18549.3 | 254.3 | 0.98x | 0.93x |
| qwen3-0.6b-Q8_0 | cuda | llama.cpp | 1 | 18874.6 | 273.8 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | nyala | 1 | 174.7 | 53.8 | 1.00x | 0.92x |
| granite-3.1-3b-a800m-Q4_K_M | cpu | llama.cpp | 1 | 175.3 | 58.6 | 1.00x | 1.00x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | nyala | 1 | 7460.8 | 248.5 | 0.90x | 0.95x |
| granite-3.1-3b-a800m-Q4_K_M | cuda | llama.cpp | 1 | 8313.2 | 261.0 | 1.00x | 1.00x |

Earlier corrected run `bench/results/20261226_194944/` (before the tied head
fix):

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

So over all clean runs: CPU prefill 0.95-1.03x, CPU decode 0.82-0.94x;
CUDA prefill is 0.90-1.03x after the tied-head fix (0.66-0.96x before) and
CUDA decode is 0.90-0.96x after the fix (0.76-0.86x before). The remaining
CUDA decode gap is about 4-10%. The CPU decode gap was mostly a measurement
artifact: see 3h (parity at the same KV depth).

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
| Qwen3-0.6B Q4 | none | 6587 | 29/29 units, f16, ctx 4096 | 373 + 448 = 821 | 372.7 + 448.0 |
| Qwen3-0.6B Q4 | none, `-c 0` | 6587 | 29/29 units, f16, ctx 32768 (grown) | 373 + 3584 = 3957 | 372.7 + 3584.0 |
| Qwen3-0.6B Q4 | 800 | 288 | 10/29 units, q8_0 (rot), ctx 4096 | 204 + 76 = 280 | 203.9 + 76.5 |
| Granite 3B-A800M | none | 6587 | 33/33 units, ncmoe 0, f16, ctx 4096 | 1922 + 256 = 2178 | 1921.8 + 256.0 |
| Granite 3B-A800M | 1200 | 688 | 33/33 units, ncmoe 28/32, f16, ctx 4096 | 411 + 256 = 667 | 411.5 + 256.0 |
| Granite 3B-A800M | 900 | 388 | 33/33 units, ncmoe 31/32, q8_0 (rot), ctx 4096 | 236 + 136 = 372 | 236.4 + 136.0 |

Estimates match the engine's actual GPU allocation within about 1 MiB on every
case. The tied embedding head on GPU (3g) added `token_embd.weight` to the GPU
plan: Qwen3 full GPU now needs 373 MiB (was 251 MiB) and the 800 MiB cap keeps
10 layers instead of 17; Granite puts its 59 MiB `token_embd.weight` on the
GPU too and the 900 MiB cap needs q8_0 KV. These are the new measured plans
from the run after that change. Before the change the plans were 251+448,
143+136 (17/29 units), 1863+256, 411+256 (27/32), 119+256. Greedy text from a `--fit` run equals an explicit run with the chosen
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

### 3e-bis. Draft-model speculation (`--spec-model`, issue #19)

Target Qwen3-4B-Instruct-2507 Q4_K_M, draft Qwen3-0.6B, CUDA, `bench -p` with
96 generated tokens, greedy. Prose prompt = "Explain why the sky is blue in
two sentences."; code prompt = repeated `def add(a, b)` text.

| draft | K | prompt | tg tok/s (target alone) | tg tok/s (draft spec) | ratio | accept |
|---|---:|---|---:|---:|---:|---:|
| Qwen3-0.6B Q4 | 4 | prose | 76.5 | 90.5 | 1.18x | 0.350 |
| Qwen3-0.6B Q4 | 6 | prose | 76.5 | 79.8 | 1.04x | 0.266 |
| Qwen3-0.6B Q4 | 8 | prose | 76.5 | 67.4 | 0.88x | 0.199 |
| Qwen3-0.6B Q8 | 2 | prose | 76.5-74.5 | 99.0-98.4 | 1.29-1.33x | 0.567 |
| Qwen3-0.6B Q8 | 3 | prose | 76.5 | 95.5 | 1.25x | 0.467 |
| Qwen3-0.6B Q8 | 4 | prose | 76.5 | 92.6 | 1.21x | 0.436 |
| Qwen3-0.6B Q8 | 6 | prose | 76.5 | 77.5 | 1.01x | 0.318 |
| Qwen3-0.6B Q4 | 4 | code | 76.5 | 127.0 | 1.66x | 0.516 |

A better draft (Q8) raises acceptance and prefers a smaller K; the Q4 draft is
faster per token and wins at K=4-6. K too large loses: draft cost grows linearly
while acceptance per draft falls. On CPU the gain is small (Q4 draft, prose,
K=3: 16.6 -> 18.5 tok/s; K=2 was slower at 14.5 tok/s) because the 5-7 row
verify batch is relatively expensive on CPU.

Correctness: 48-token greedy text on the repeated-code prompt is exact between
target-alone and draft spec (accept 0.516, and 1.000 on the copy-heavy version
with three repeats). On prose the text diverges after the first near-tie token
(same verify-batch shape rounding as n-gram spec, 3e): target alone said
"strongest at the front of the sun", draft spec said "strongest in the direction
of the sun". A draft model with a different vocabulary (Llama-3.2-1B vs Qwen3)
is rejected with `error: --spec-model must use the same vocabulary as the
target model`.

Hybrid drafter and adaptive draft length (same target/draft, CUDA, bench -n 96;
see PR #39). The n-gram drafter is tried first; the draft model runs only when
no n-gram match exists. Draft length K starts at 2, grows after two
full-accept steps, shrinks after a full reject, and is capped by `--spec N`:

| prompt | flags | tg tok/s | notes |
|---|---|---:|---|
| repeated code (3x) | `--spec 8` | 562.3 | n-gram only |
| repeated code (3x) | `--spec 8 --spec-model Q4` | 583.2 | hybrid: 88/88 accepted, 0 draft-model proposals; was 127.0 draft-only |
| repeated code (3x) | `--spec 4 --spec-model Q4` | 349.8 | hybrid: 76/76 accepted |
| prose | `--spec 2 --spec-model Q8` | 97.4-98.1 | same as fixed K=2 (99.0) |
| prose | `--spec 6 --spec-model Q8` | 94.5-95.2 | fixed K=6 was 77.5 (+22%) |
| prose | `--spec 6 --spec-model Q4` | 96.4-96.9 | fixed K=6 was 79.8 (+21%) |
| prose | `--spec 8 --spec-model Q4` | 87.7-91.1 | draft_k settled at 4 |

48-token greedy text on the repeated-code prompt is exact between target-only
and hybrid runs. The adaptive policy makes a large `--spec N` safe: with the
Q4 draft it lands near 95-97 tok/s at `--spec 6` instead of losing 17% with a
fixed K=6. `tests/spec_decode.py` PASS (18 checks, log
`logs/spec_decode_hybrid.log`).

Implementation: `main.cpp` loads the draft into a second `Loaded`/`Engine`
(all layers on the same device when it fits, else CPU), checks token-for-token
vocabulary equality, prefills the prompt on the draft (outside target prefill
timing), then per step lets the draft decode K greedy tokens starting at the
pending target token and verifies `[next, d0..dK-1]` on the target. The draft
engine is rewound to the committed length; when all K are accepted it evaluates
the last accepted draft so that KV row exists. `serve` still uses n-gram only.

### 3h. CPU decode gap investigation (issue #35)

Qwen3-0.6B Q4_K_M, CPU, 6 threads, f16 KV, `-c 1024`. Per-step graph compute
time from `NYALA_PROFILE=1` (bench-tokens 16, n 600, median after warmup):

| decode position | KV bucket (padded n_kv) | ms/token | tok/s |
|---|---:|---:|---:|
| 16..255 | 256 | 11.16 | 89.6 |
| 256..511 | 512 | 13.08 | 76.5 |
| 512..614 | 768 | 14.39 | 69.5 |

So CPU decode loses about 1.9 ms per 256 cached tokens: the CPU flash-attention
kernel pays for every padded KV column. llama-bench `tg64` runs at depth 0
(empty cache; `llama_memory_clear` before each rep), while nyala `bench
--bench-tokens 256` decodes at position 256+ (bucket 512). Compared at the
same depth with llama-bench's own depth flag:

| test | tok/s |
|---|---:|
| llama-bench CPU `tg64` (depth 0) | 90.7-95.2 |
| nyala CPU decode at pos 16..255 (bucket 256) | 89.6 |
| llama-bench CPU `tg64 @ d256` | 77.03 ± 0.25 |
| nyala CPU bench-tokens 256 -n 64 (3 runs) | 74.4, 76.8, 77.3 |

At the same KV depth CPU decode is at parity (0.96-1.00x). At depth 0 nyala is
0.96x. The remaining few percent is per-node dispatch/barrier cost.

Changes kept from this investigation:
* **No cast nodes before `set_rows`**: `ggml_set_rows` converts F32 rows to the
  cache type inside the kernel on CPU and CUDA (same as llama.cpp). Removes 2
  nodes per layer; Qwen3-0.6B decode graph 1013 -> 957 nodes. Verified with
  `tests/verify.py` (9 PASS / 9 INFO / 0 FAIL, stamp `20261227_160136`; all CPU
  texts exact, CUDA KLD unchanged 0.000000-0.000063).
* **Cached CPU graph plan**: CPU-only mode calls `ggml_backend_graph_plan_create`
  once per persistent graph and then `ggml_backend_graph_plan_compute`, instead
  of re-planning all nodes on every call (llama.cpp re-plans per call).
  Interleaved A/B, Qwen3 Q4 CPU bench (3 pairs): plan on 77.6 / 77.9 / 76.6 vs
  plan off 75.5 / 76.4 / 76.3 tok/s (about +1.5-2%); prefill unchanged. Set
  `NYALA_CPU_PLAN=0` to turn it off.
* **Tried and reverted: smaller KV bucket padding (32 instead of 256)**: CPU
  decode stayed at 76-77 tok/s (the CPU flash-attention kernel cost steps at
  256-column tiles), prefill dropped slightly, and CUDA decode fell to
  270-306 tok/s from 339 (graph rebuild / capture every 32 tokens). Kept 256.
* **CPU poll settings, CPU op fusion, tied-head repack**: no effect (5d).

### 3g. Tied embedding head on GPU and async logits readback

`NYALA_DEBUG=1` showed two CPU nodes in the Qwen3-0.6B CUDA graph: `node_0
(GET_ROWS)` and `node_1012 (MUL_MAT)`. Qwen3-0.6B ties its embeddings (no
`output.weight`), so the output head reused `token_embd.weight`, and
`tensor_dev` always placed that tensor on CPU. Every decode step ran the
151,936-vocab output matmul on CPU (~90-122 MiB of weights), and the CUDA
graph had a CPU split. Speculative verify batches (9 rows) paid that CPU matmul
for every row.

Fix: `token_embd.weight` now follows `head_dev` (the device of the output
head), the fit planner counts it in head bytes, and GPU logits/inputs use
pinned host staging with async copies (`ggml_backend_tensor_get_async` into a
host buffer type allocation + one scheduler sync; `ggml_backend_tensor_set_async`
for inputs). The verify graph fetches all rows once into `v_logits_host`.

Measured (Qwen3-0.6B Q4_K_M, CUDA):
* GPU weights 251 -> 373 MiB, CPU weights 122 -> 0 MiB; graph nodes 1013/1013
  on CUDA (was 1013 CUDA + 2 CPU).
* Decode `graph_compute`: ~5.2 ms -> 2.6-2.9 ms/token steady state at bucket
  512 (`NYALA_PROFILE=1`; a 63-step bench mean is 3.94 ms because the GPU
  clock ramps up). Decode `output_get` drops to tens of microseconds.
* Greedy spec decode on repeated code with 9-token verify batches: ~598 ->
  1000-1260 tok/s (the verify batch amortizes the larger GPU head); in
  `tests/spec_decode.py` the CUDA number-sequence bench went 349.5 -> 1736.8
  tok/s (4.97x, 100% acceptance) and CPU 90.5 -> 232.8 (2.57x).
* CPU mode is unchanged (token_embd stays on CPU; logits remain bit-identical
  to llama.cpp).
* Correctness on CUDA improved a lot: Qwen3 Q4 KLD 0.0010 -> 0.000000,
  Granite MoE KLD 0.0022/0.0037 -> 0.000001/0.000008, all 5 CUDA greedy texts
  exact (section 4).
* Auto-fit plans and estimates changed as listed in 3d.
* Bench vs llama-bench: see section 1.

This is a correctness first, then speed fix: the CPU head was both a
numerical mismatch and a per-token host bottleneck.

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
Latest run: `tests/results/20261227_150242/` (9 PASS, 9 INFO, 0 FAIL, 0 WARN),
after the tied embedding head fix (3g) and with llama-3.2-1b and qwen2-0.5b
added.

| case | greedy text | logits max diff | KLD(llama ‖ nyala) | argmax | status |
|---|---|---:|---:|---|---|
| qwen3 Q4_K_M / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q4_K_M / cuda / prompt 0 | exact | 0.00110 | 0.000000 | same | PASS |
| qwen3 Q4_K_M / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q4_K_M / cuda / prompt 1 | exact | 0.01685 | 0.000000 | same | PASS |
| qwen3 Q8_0 / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| qwen3 Q8_0 / cuda / prompt 0 | exact | 0.02182 | 0.000003 | same | PASS |
| granite MoE / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| granite MoE / cuda / prompt 0 | exact | 0.01205 | 0.000001 | same | PASS |
| granite MoE / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| granite MoE / cuda / prompt 1 | exact | 0.05295 | 0.000008 | same | PASS |
| llama-3.2-1b Q4_K_M / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| llama-3.2-1b Q4_K_M / cuda / prompt 0 | exact | 0.07656 | 0.000063 | same | PASS |
| llama-3.2-1b Q4_K_M / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| llama-3.2-1b Q4_K_M / cuda / prompt 1 | exact | 0.06583 | 0.000002 | same | PASS |
| qwen2-0.5b Q4_K_M / cpu / prompt 0 | exact | 0.00000 | 0 | same | INFO |
| qwen2-0.5b Q4_K_M / cuda / prompt 0 | exact | 0.00000 | 0.000000 | same | PASS |
| qwen2-0.5b Q4_K_M / cpu / prompt 1 | exact | 0.00000 | 0 | same | INFO |
| qwen2-0.5b Q4_K_M / cuda / prompt 1 | exact | 0.00000 | 0.000000 | same | PASS |

Qwen3-30B-A3B (qwen3moe) is not in `verify.py`: it does not fit a full CUDA
run on the 8 GB card, and the CPU reference load+run is heavy. Checked by hand:
greedy 16 tokens on CPU match llama-completion exactly ("Paris. The capital of
the United States is Washington, D.C. The capital"), and `--fit` CUDA output
equals explicit `-ngl 49 --n-cpu-moe 34 -c 4096 --kv-type f16` output exactly.

Notes:
* CPU logits are bit-identical to llama.cpp CPU now (the earlier CPU
  differences came from the reference run not being pure CPU), including the
  new llama/qwen2 paths (biases and RoPE frequency factors).
* CUDA logits are very close to llama.cpp and all 9 CUDA greedy texts are
  exact. Before 3g, Qwen3 Q4 prompt 0 differed at a near tie ("country of
  France" vs "country.") after 64 characters, with KLD 0.0010, because the
  tied head ran on CPU; after moving it to the GPU the same case is exact with
  KLD 0.000000 (max diff 0.0011). Earlier run: `tests/results/20261226_230552`
  (Qwen3 Q4 CUDA KLD 0.0010 / 0.000013, Granite 0.0022 / 0.0037).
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

## 5b. Architecture coverage (llama, qwen2, qwen3moe)

Added dense `llama` (Llama-3.2-1B-Instruct Q4_K_M, 0.81 GB) and `qwen2`
(Qwen2-0.5B-Instruct Q4_K_M, 0.40 GB), plus `qwen3moe`
(Qwen3-30B-A3B-Instruct-2507 Q4_K_M, 18.6 GB):

* `llama`: RMSNorm, GQA, RoPE NORM (interleaved), Llama 3.x frequency factors
  from `rope_freqs.weight` (copied per layer so partial offload keeps the
  factor on the layer's device), optional attention/output/FFN biases, SwiGLU,
  tied or untied output. No QK-norm.
* `qwen2`: RMSNorm, GQA, RoPE NEOX, q/k/v attention biases, optional output
  bias, SwiGLU, tied or untied output. No QK-norm.
* `qwen3moe`: Qwen3 attention (QK-norm, RoPE NEOX) plus MoE FFN (128 experts,
  top-8, softmax over all experts then renormalize, no shared expert), untied
  output head.

Bench (`bench/results/20261227_151012`, pp256/tg64, median of 3): see section 1.
llama-3.2-1b: CPU 344 / 47.2 tok/s (llama.cpp 357 / 50.4), CUDA 12228 / 237.2
(llama.cpp 12807 / 249.9). qwen2-0.5b: CPU 288 / 89.7 (304 / 96.3), CUDA 16288 /
369.1 (17874 / 394.9). Auto-fit plans: llama full GPU 17/17 units f16 ctx 4096
(est 763 + 128 MiB, actual 762.8 + 128); qwen2 25/25 units f16 ctx 4096 (est
374 + 48, actual 373.7 + 48).

Qwen3-30B-A3B (30.5 B params, 3.3 B active) on the 8 GB laptop GPU with
`--fit`: plan 49/49 layer units, 34/48 expert layers on CPU, f16 KV, ctx 4096
(est 5933 + 384 MiB, actual 5932.8 + 384.0). Bench pp256/tg64:

| config | prefill tok/s | decode tok/s | notes |
|---|---:|---:|---|
| nyala CPU | 57.9 | 16.7 | 17.7 GiB RAM weights |
| llama-bench CPU (`-dev none -ngl 0`) | 60.8 | 19.3 | |
| nyala CUDA `--fit` | 122.0 | 30.7 | 5933 MiB GPU weights + 384 MiB KV, 34/48 expert layers CPU |
| llama-bench CUDA `-ngl 99 -ot exps=CPU` | 113.4 | 25.5 | all expert tensors CPU |

So the 30B-class MoE model runs on the 8 GB card at ~31 tok/s decode using
~6.3 GiB of VRAM plus 11.8 GiB of RAM, 1.8x faster decode than pure CPU, and
~20% faster than llama.cpp's all-experts-CPU configuration because the planner
keeps 14 expert layers in VRAM. Auto-fit with `--max-vram-mib 4000` (allowed
3488 MiB) plans 49/49 units, 43/48 expert layers CPU, f16 KV ctx 4096 (est
2819 + 384, actual 2818.8 + 384.0). Partial offload on llama (`-ngl 8`) works
(447 MiB GPU + 316 MiB CPU weights) and keeps the greedy text exact.

## 5b-bis. Gemma 3 (issue #15): 1B and 4B, sliding-window attention

Added `gemma3`: QK-norm, GeGLU, four norms per layer, sliding-window pattern
5 local : 1 global with per-layer RoPE base (1e4 local, 1e6 global) and linear
RoPE scaling on global layers when `rope.scaling.type = linear` (4B/12B
factor 8). SWA is implemented with a second mask input per graph (causal mask
for global layers, windowed mask for local layers). Initially the KV cache
stayed full-context for all layers; a later change (section 5b-ter) packs the
local layers into a ring cache.

Correctness: `tests/verify.py` has gemma3-1b-Q4_K_M (latest stamp
`20261227_172834`, 12 PASS / 12 INFO / 0 FAIL with the ring-wrap prompt).
Gemma3-1B CPU logits are bit-identical to llama.cpp and greedy text is exact;
CUDA KLD 0.000004 / 0.000011 on short prompts (text exact) and 0.001812 on the
~870-token ring-wrap prompt (text and argmax exact). Gemma3-4B Q4_K_M
24-token greedy text equals llama-completion on CPU and on CUDA (including the
linear RoPE scaling on the global layers).

Bench (pp256/tg64, single run; nyala `bench --bench-tokens 256` decodes at
depth 256 while llama-bench `tg64` runs at depth 0, so the tg ratios below are
slightly pessimistic for nyala). `bench` used to stop at EOS (only 1 decode
step on Gemma 3), so these numbers were re-measured after the fix that makes
`bench` always generate all `-n` tokens:

| model | device | nyala pp / tg | llama.cpp pp / tg | nyala ratio |
|---|---|---:|---:|---|
| gemma3-1b Q4_K_M | CPU | 181.6 / 47.8 | 187.4 / 34.5 | 0.97x / 1.39x |
| gemma3-1b Q4_K_M | CUDA | 11174 / 199.0 | 10350 / 200.4 | 1.08x / 0.99x |
| gemma3-4b Q4_K_M | CPU | 106.1 / 16.0 | 56.5 / 11.8 | 1.88x / 1.36x |
| gemma3-4b Q4_K_M | CUDA (ctx 8192) | 4066 / 77.0 | 4142 / 77.8 | 0.98x / 0.99x |

Gemma 3 has a large share of sliding-window layers. llama.cpp's CPU path is
notably slower than nyala on this architecture (1.4-1.9x here), while CUDA is
at parity. Single runs, so treat as indicative.

`--fit` on Gemma3-4B: 35/35 units, f16 KV. Before the ring cache, ctx 512 was
2368 + 68 MiB. KV was 136 KiB per token (34 layers, 4 KV heads, head_dim 256)
with the full-context mask-only SWA.

## 5b-ter. Gemma 3 / GPT-OSS sliding-window ring cache

llama.cpp gives SWA layers their own smaller cache with position-driven cell
reuse (`llama_kv_cache_iswa`, SWA size `pad(n_swa + n_ubatch, 256)`). nyala now
packs local layers into a ring of `R = min(n_ctx_pad, pad(swa_window +
max(n_batch,128) - 1, 256))` rows: row = `pos % R` (second index input
`k_idxs_swa`), and the window mask over `min(bucket, R)` rows maps row `r` to
position `p = r + floor((q - r)/R)*R`, visible iff `q - p < W`. `R >= W +
batch - 1` is needed because a batch writes all rows before attention reads;
it also makes speculative rollback safe (stale rows from rejected drafts are
always outside the window). The fit planner, `-c 0` auto context and
`model_auto_ctx` now use per-layer row counts (`kv_rows[il]`).

Correctness: verify stamp `20261227_172834` adds a ~870-token Gemma3-1B
prompt (ring = 768 rows, wraps four times): CPU logits bit-identical to
llama.cpp (`maxdiff 0.00000`, `KLD 0`), CUDA text exact. GPT-OSS long prompt
(345 tokens at ctx 512) matches llama CUDA text exactly. Gemma3-4B and 1B with
1100+ token prompts (`-c 2048`, ring wraps: 1B/768 rows) greedy text equals
llama-completion on CPU and CUDA.

Long-context decode with the ring (Gemma 3, CUDA, Q4_K_M, pp/tg = tok/s):

| depth | 1B nyala tg | 1B llama tg | 4B nyala tg | 4B llama tg |
|---|---:|---:|---:|---:|
| 0 | 199.0 | 203.8 | 77.0 | 77.9 |
| 2048 | 205.3 | 202.9 | 74.0 | 73.8 |
| 4096 | 202.2 | 200.6 | 72.8 | 72.8 |

llama = `llama-bench -p 1 -n 64 -d D -fa 1 -ngl 99`; nyala = `bench
--bench-tokens D -n 64`. Before the ring, Gemma3-4B decode at depth 4096
would have attended over 4096 rows on the 29 local layers.

KV memory with the ring (CUDA, ctx 8192, f16): Gemma3-1B 48.5 MiB (213 MiB
full-context), Gemma3-4B 305.0 MiB (1067 MiB full-context, 3.5x smaller).
`--fit -c 0` on Gemma3-4B now reaches **ctx 131072** on the 8 GB card: plan
35/35 GPU layers, 2368 MiB weights + 2705 MiB KV, 1514 MiB spare; engine
loads it (`kv_gpu=2705`).

Also fixed while adding Gemma 3: CUDA quantized KV buffers reserve one guard
row per tensor (`ggml_backend_buft_get_alloc_size` > `ggml_nbytes`). The engine
packed KV tensors by raw nbytes, so quantized KV + CUDA could overflow the last
tensor (assert in `ggml_backend_tensor_alloc`). KV placement now uses the
buffer type's alloc size; q8_0 KV with rotation works on Gemma3-1B CUDA and
Qwen3-0.6B CUDA.

## 5b-quater. GPT-OSS-20B MXFP4 (`gpt-oss` architecture)

Added `gpt-oss` (also read as `gptoss`): GQA 64/8 heads, head_dim 64, Q/K/V/O
biases, attention sinks (`attn_sinks.weight`, `ggml_flash_attn_ext_add_sinks` /
`ggml_soft_max_add_sinks`), alternating SWA 128 (even layers, ring cache) and
full attention, YaRN RoPE (freq_scale 1/32, ext_factor 1, n_ctx_orig 4096,
beta 32/1, mscale by ggml), RMSNorm + post-attention norm, MoE 32 experts
top-4 with MXFP4 weights, per-expert biases (`ggml_add_id`), top-4 chosen on
raw logits + bias, softmax over the 4 selected logits, `ggml_swiglu_oai(gate,
up, 1.702, 7.0)`. Expert weights and biases follow `--n-cpu-moe`. Model: 12.1 GB
`ggml-org/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf`.

Correctness (`tests/gpt_oss.py --long`, CUDA, `--fit` vs `llama-completion
-ncmoe 13 -fa 1`): short prompt 16-token greedy text exact; 345-token prompt
exact (ring for gpt-oss at -c 512 is 512 rows). On CPU the first tokens match
llama.cpp, then the text follows whichever flash-attention/softmax path
llama-completion uses (nyala matches each llama setting on its own path).

Bench (CUDA, 6 threads, fa=1, MXFP4, single runs):

| placement | nyala pp / tg | llama-bench pp / tg | nyala ratio |
|---|---:|---:|---|
| hybrid, 13 of 24 expert layers on CPU | 92.5 / 33.6 | 274.4 / 36.8 | 0.34x / 0.91x |
| hybrid, 24 experts on CPU | 34.5 / 15.8 | 181.1 / 23.9 | 0.19x / 0.66x |
| CPU only | 32.0 / 13.8 | 38.6-48.0 / 13.8 | 0.67-0.83x / 1.00x |

`--fit -c 0` chooses 13/24 CPU expert layers, f16 KV and grows ctx to 12032
(weights 6292 MiB, KV 294 MiB, spare 1 MiB); plan and engine agree
(`kv_gpu=294`). This runs a 20.9B-parameter model on the 8 GB card at ~33
tok/s decode.

Why prefill is slow: nyala's batched CPU expert matmuls (`mul_mat_id` with
MXFP4 weights) take about 3x longer per layer than llama.cpp's on the same
machine and runtime; decode (memory bound) is close. Tried: CPU_REPACK in
hybrid mode (all MXFP4 expert tensors repacked, 5244 MiB) made prefill slower
for both gpt-oss (85 vs 95 pp) and Qwen3-30B-A3B (89 vs 120 pp), so hybrid
CPU tensors stay un-repacked (`NYALA_NO_REPACK` switch removed). Note llama.cpp
hybrid is also faster than its own CPU-only mode at the same code (`--repack 1`
CPU-only pp 38.6 vs `--repack 0` pp 48.0 for gpt-oss CPU-only), so the gap is
in the CPU expert GEMM path, not in graph structure. Open item. CPU-only
gpt-oss is 32/13.8 vs llama 38.6-48.0/13.8.

Also fixed: `bench` no longer stops at EOS (one decode step only), and the
`--fit -c 0` growth for non-SWA models double-counted `ngl-1` in the KV size
(Qwen3-0.6B printed `est gpu_kv=100352 MiB`; now 3584 MiB).

Bug fixed while testing: CUDA quantized KV buffers reserve one guard row per
tensor (`ggml_backend_buft_get_alloc_size` > `ggml_nbytes`). The engine packed
KV tensors by raw nbytes, so quantized KV + CUDA could overflow the last tensor
(assert in `ggml_backend_tensor_alloc`). KV placement now uses the buffer type's
alloc size; q8_0 KV with rotation works on Gemma3-1B CUDA (decode 156.9 tok/s
on a short prompt) and Qwen3-0.6B CUDA.

## 5c. Larger dense model: Qwen3-4B-Instruct-2507 on the 8 GB card

Weights 2.32 GiB (4.02 B params). `--fit`: 37/37 units, f16 KV ctx 4096, est
2376 + 576 MiB, actual 2375.9 + 576.0 MiB, spare 3635 MiB. `--fit -c 0` grows
the context to 29696 (KV 4176 MiB, spare 35 MiB). Greedy 24 tokens match
llama.cpp CUDA exactly.

| config | prefill tok/s | decode tok/s |
|---|---:|---:|
| nyala CUDA `--fit` (pp256/tg64) | 3532.9 | 76.5 |
| llama-bench CUDA `-ngl 99` | 2656.8 | 78.4 |
| nyala CPU | 95.5 | 15.1 |
| llama-bench CPU (`-dev none -ngl 0`) | 98.4 | 16.7 |

So prefill on CUDA is 1.33x llama-bench in this run while decode is 0.98x
(the decode gap shrinks as the head becomes a smaller share of the model).
With the 0.6B draft model, decode on prose rises to 98-99 tok/s (see 3e-bis).

## 5d. Negative or neutral experiments (this round)

* Repacked copy of a tied output head on CPU (the llama.cpp duplication trick):
  implemented as `output_head.weight` when the tied `token_embd` type can be
  repacked, dropped otherwise. All our tied models store `token_embd.weight` as
  Q6_K (Qwen3-0.6B, Llama-3.2-1B) or Q8_0 (Qwen2-0.5B), and the x86 CPU_REPACK
  buffer does not repack those types, so the copy was never created (tensor
  counts and memory unchanged). Reverted; no measurable CPU decode change.
* CPU threadpool poll (`NYALA_CPU_POLL=0/1/50`, default, and `NYALA_CPU_POOL=0`):
  Qwen3 Q4 CPU decode stayed at 75-79 tok/s in all settings (3 runs each);
  prefill differences were inside run noise (599-672 tok/s). Not the gap.
* CPU fusion check (`GGML_CPU_DISABLE_FUSION=1`): decode 77.0-78.3 vs
  77.4-78.7 with fusion on (no change), prefill 609-626 vs 641-655 (small,
  noisy). The runtime already fuses what it can on our graph.
* Removing the F16 cast before `set_rows` for F16 KV caches: not tried beyond
  the header check because `ggml_set_rows` requires matching element types
  (src and dst are both template type T); left as 2 cast nodes per layer.
* Draft model with large K (8) or on CPU was slower than no speculation; a
  draft model of the same size class and vocabulary is still required.

## 5e. Generalized layer builder, Gemma 2 and OLMo 2

* One feature-flag layer builder (`build_layer_generic`) replaces the separate
  builders for qwen3, qwen2/llama, gemma3 and granite/qwen3moe. Model choices
  became `HParams` flags: `f_attn_norm`, `f_qk_norm`, `f_qk_norm_full`,
  `f_geglu`, `f_post_attn_norm`, `f_post_ffn_norm`, `attn_logit_softcap`,
  `final_logit_softcap`. `gpt-oss` keeps its own builder. `is_swa`/`has_swa`
  are no longer architecture lists; any model with `swa_window > 0 &&
  swa_pattern > 1` gets the ring cache. The fit planner picks the default
  sliding-window pattern from the architecture.
* Adding `gemma2` and `olmo2` needed only a metadata block, validation flags
  and the arch entry (no new layer code). Gemma 2 attention softcap uses
  `ggml_flash_attn_ext`'s logit-softcap argument on CUDA and `scale -> tanh ->
  scale` before softmax on the CPU manual path.
* Correctness (CPU + CUDA, 24 greedy tokens, two prompts; stamp
  `20261227_195610`): gemma2-2b-it Q4_K_M and OLMo-2-0425-1B-Instruct Q4_K_M:
  4 PASS / 4 INFO / 0 FAIL. CPU logits are bit-identical to llama.cpp
  (`maxdiff 0.00000`, `KLD 0`); greedy text is exact on CPU and CUDA. CUDA
  `KLD` is 0.000000-0.000005, argmax equal on all cases.
* Full `verify.py` run after the refactor on the original 7 models
  (`20261227_195737`): 12 PASS / 12 INFO / 0 FAIL, CPU `KLD 0` and exact text
  everywhere, no regression.
* Bench on CUDA (pp256/tg64, single runs, `-b 256`):
  - gemma2-2b Q4_K_M: 4725 pp / 103.0 tg vs llama-bench 5701 / 107.4
    (0.83x / 0.96x), `--fit` plans 27/27 units fully on GPU.
  - olmo2-1b Q4_K_M: 8954 pp / 190.9 tg vs llama-bench 9978 / 243.2
    (0.90x / 0.78x; decode noise is large, an earlier run gave 221.3), `--fit`
    17/17 units fully on GPU.

## 5f. Scheduler op-offload autotune (`--op-offload auto|on|off`)

Research finding: llama.cpp runs hybrid MoE prefill fast because CPU expert
weights stay in a host buffer and the scheduler's `op_offload` moves
weight-using ops with a large batch to the GPU, copying weights once per
ubatch. nyala's scheduler had `op_offload=false`, so a hybrid model never used
its GPU for expert matmuls in prefill.

nyala now creates the scheduler with `op_offload` from `--op-offload`. In
`auto` (default), `Engine::autotune` evaluates a real prefill batch of
`min(256, n_batch, n_ctx)` synthetic tokens (warm-up plus two timed runs, faster
kept, for off and on) and picks on only when `t_on < t_off * 0.97`. Models with
single-device placement skip the probe. The probe size matters: a 32-token
probe chose wrong for gpt-oss, and a 128-token probe landed on the crossover
(measured on one run: 128 tokens off 1149 ms vs on 1178 ms, bench at 256 tokens
224 vs 108 tok/s), so the probe uses the real chunk size up to 256.
`NYALA_OP_OFFLOAD=1|0` overrides the probe. Run-to-run noise on this laptop is
large; the two-run minimum reduces, but does not remove, probe noise.

Measured (CUDA, -t 6, ctx 1024, pp256/tg64 unless noted):

| model / mode | op-offload | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| gpt-oss-20b MXFP4 `--fit -c 512` | off | 99.3 | 36.2 |
| | on | 243.5 | 36.8 |
| | auto (picked on) | 244.3 | 37.0 |
| gpt-oss-20b `--fit -c 0` (ctx 12032) | on | 239.5 | 35.1 |
| granite-3.1-3b `--cpu-moe` | off | 241 | 63.9 |
| | on | 791 | 71.0 |
| | auto (picked on) | 780 | 71.2 |
| qwen3-0.6b Q4 `-ngl 14` | off | 844 | 140 |
| | on | 4125 | 134 |
| qwen3-30b-a3b Q4 `--fit` (34 expert layers on CPU) | off | 125 | 30.8 |
| | on | 115 | 32.7 |
| | auto (picked off) | 119 | 32.1 |

* gpt-oss prefill is now 244 vs llama-bench 274 tok/s (0.89x, was 0.36x),
  decode 37.0 vs 36.8 (1.01x). `tests/gpt_oss.py` passes with
  `NYALA_OP_OFFLOAD=1` (greedy text exact, short and 345-token prompts).
  `--fit -c 0` still loads (ctx 12032, 309 MiB device free) and keeps the
  prefill gain.
* The auto probe picked the better mode in all cases: on for gpt-oss and
  granite `--cpu-moe`, off for qwen3-30b-a3b. Re-run after moving the probe to
  256 tokens with two timed runs: gpt-oss auto picked on (probe off 2785.1 ms,
  on 1021.8 ms) and measured 242.1 / 36.2 tok/s; granite `--cpu-moe` auto
  picked on (1067.5 vs 310.5 ms), 747.4 / 72.2 tok/s; qwen3-30b `--fit` auto
  picked off (1972.4 vs 2173.5 ms), 111.9 / 29.8 tok/s.
* Negative result: qwen3-30b-a3b loses about 8% prefill with op-offload on.
  Each batch uploads 11.4 GB of expert weights; this batch does not pay it
  back. op-offload is a trade-off between upload bytes per batch and batch
  size, not a universal win. Auto keeps it off.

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

## 7. Competitive benchmark: nyala vs llama.cpp vs Ollama (same weights)

Method: `bench/compete.py`, run `bench/results/20261227_203944_compete`.
Same GGUF files for all three engines (qwen3:0.6b and gemma3:1b in Ollama are
Q4_K_M; local files match), ctx 4096, prompt ~256 tokens, 64 generated tokens,
greedy, threads 6, median of 3 runs. nyala uses `-b 256` and flash attention.
llama-bench uses `-fa 1` and its own defaults (batch 2048 / ubatch 512); prefill
is `pp256` from depth 0, decode is `tg64 -d 256` (starts at depth 256, same as
nyala's bench). Ollama 0.40.21 (llama.cpp b12973 child process) is driven over
`/api/generate` with `num_ctx 4096`, temperature 0 and a unique prompt prefix
per run so its prompt cache cannot turn prefill into a cache hit. Ollama's
reported `prompt_eval_duration` / `eval_duration` give tok/s.

| model | device | engine | prefill tok/s | decode tok/s | nyala/llama | nyala/ollama |
|---|---|---|---:|---:|---:|---:|
| qwen3-0.6b Q4_K_M | CUDA | nyala | 17403 | 364.3 | 0.89x pp / 1.00x tg | 0.82x pp / 1.38x tg |
| | | llama.cpp | 19497 | 363.5 | | |
| | | ollama | 21153 | 264.8 | | |
| qwen3-0.6b Q4_K_M | CPU | nyala | 635 | 75.5 | 0.98x pp / 0.96x tg | 1.07x pp / 1.02x tg |
| | | llama.cpp | 646 | 78.5 | | |
| | | ollama | 594 | 73.7 | | |
| gemma3-1b Q4_K_M | CUDA | nyala | 12216 | 210.7 | 0.95x pp / 1.03x tg | 2.06x pp / 1.19x tg |
| | | llama.cpp | 12874 | 205.2 | | |
| | | ollama | 5917 | 176.6 | | |
| gemma3-1b Q4_K_M | CPU | nyala | 171.3 | 47.6 | 0.96x pp / 0.93x tg | 0.91x pp / 0.93x tg |
| | | llama.cpp | 179.2 | 51.1 | | |
| | | ollama | 188.8 | 51.2 | | |

Reading the table:
* **Decode:** nyala is at parity with llama.cpp on CUDA (1.00-1.03x) and
  1.19-1.38x faster than Ollama on CUDA (Ollama runs stock llama-server
  defaults: -b 512, no backend sampling tuned for this shape, no speculation).
  On CPU, nyala is 0.93-0.96x of llama.cpp and 0.93-1.02x of Ollama.
* **Prefill:** nyala is 0.89-0.95x of llama.cpp and 0.82-2.06x of Ollama
  depending on model/device. Ollama reached 21153 tok/s on qwen3-0.6b CUDA
  (21% above nyala); we did not isolate the cause yet (stock llama-server
  b12973 with batch 512, possibly a different GGUF conversion of the same
  model, prompt_eval accounting). This is the largest open gap.
* **Noise:** laptop run-to-run variation is large (section header notes); the
  table is one clean run, medians of 3, with nothing else on the GPU.
* **Ollama's model memory** (`ollama ps`) showed 100% GPU for the CUDA runs and
  0% for the CPU runs; nyala used the same GGUF weights.

## 8. Broad improvements this round

### 8a. Device-side greedy argmax (all architectures, all GPUs)

Before: every decode step copied the full vocabulary logits row (151936 floats
= 594 KiB for Qwen3-0.6B; 201088 = 804 KiB for gpt-oss) from GPU to host and
scanned it on the CPU. The verify graph for speculative decoding copied
`n_tokens * n_vocab` floats per step (9 rows = 5.3 MiB on Qwen3-0.6B).

Now the decode graph ends with `ggml_argmax(logits)` (I32[1]) and greedy GPU
decode fetches 4 bytes (`Engine::eval(..., greedy_argmax=true, &tok)`). The
verify graph adds `ggml_argmax` over all rows and fetches `n_tokens` int32;
`Engine::argmax_row` reads them. Draft-model proposals and catch-up evals use
the same path. CPU keeps the existing logits path.

Measured on Qwen3-0.6B Q4_K_M, CUDA, ctx 4096, pp256/tg64:

| case | before | after |
|---|---:|---:|
| decode tok/s (bench, median of 3) | 333.1 | 360.4 / 373.3 / 373.2 |
| llama-bench same depth (`tg64 -d 256`) | 339.1 | 343.2 (reference) |
| repeated-code bench, n=96, `--spec 8` | 390 tok/s (spec off) | 2506 tok/s (6.4x; 88/88 drafts accepted) |
| `tests/spec_decode.py` repeated bench | 598 (earlier round) | 1875 tok/s (5.29x over 354 baseline) |

Correctness: full `tests/verify.py` after the change = 16 PASS / 16 INFO / 0 FAIL
(stamp `20261227_203505`, all 9 models; CPU bit-identical, CUDA KLD unchanged).
`tests/spec_decode.py`, `tests/serve_prefix.py cuda`, `tests/gpt_oss.py` pass.

### 8b. Speculation gating

A failed verify step evaluates `1 + drafts` tokens for one accepted token.
Both CLI and `serve` now pause drafting for 32 tokens after two full rejects
(reset on any accept). Measured Qwen3-0.6B CUDA, prose prompt, n=128:
`--spec 0` 378.8 tok/s vs `--spec 8` 346.5 tok/s (0.91x, 17/64 drafts accepted;
64 drafts over 8 verify steps shows the gate limiting retries). Gating applies
to the n-gram drafter only; the draft-model path keeps its adaptive K (measured
after device argmax: Qwen3-4B target + Qwen3-0.6B Q8 draft on prose, 77.9 ->
100.4 tok/s, 1.29x; `tests/spec_decode.py` PASS). Greedy text on
this fresh-prose prompt differed from the non-speculative run at a near tie
(known caveat: verify batch shape differs from the single-token graph). Because
of the prose cost and near-tie flips, speculation stays opt-in (`--spec N`).

### 8c. Memory at equal or better speed

Qwen3-4B-Instruct-2507 Q4_K_M, CUDA, ctx 8192, after a 4096-token prefill,
decode 16 tokens (single run):

| KV | KV MiB | prefill tok/s | decode tok/s |
|---|---:|---:|---:|
| f16 | 1152 | 2910 | 65.1 |
| q8_0 + Hadamard rotation | 612 | 2725 | 69.6 |

q8_0 with rotation uses 47% less KV (about half) and decodes at least as fast
at 4k depth; its logits stay close to f16 (earlier KLD 0.018 vs 0.033 without
rotation on Qwen3-0.6B). `--fit` on the 8 GB card plans 37/37 GPU layers:
`-c 8192` uses 1152 MiB f16 KV; `-c 0` grows context to 29696 with f16 KV
(4176 MiB) in 35 MiB spare. Ollama 0.40 defaults to 4096 context on GPUs under
24 GiB, so out of the box nyala reaches ~7x more context on this card.

Memory comparison with llama.cpp b13656: for sliding-window models both use a
ring cache of the same size (Gemma3-4B at 131072 ctx: llama.cpp KV buffers
2560 + 145 MiB; nyala 2705 MiB at the same context), so ring KV is parity, not
an advantage. llama.cpp `-c 131072` also loaded on the 8 GB card in our check.

### 8d. Research notes that shaped this round

* Ollama 0.40 spawns upstream llama-server per GGUF model, default context 4096
  on <24 GiB GPUs, one request at a time (OLLAMA_NUM_PARALLEL=1), no
  speculation for plain GGUF models unless MTP/EAGLE sidecars exist.
* llama.cpp b13656 has SWA ring KV, 256-row KV padding, backend sampling
  (`-bs`, device argmax), graph reuse and fused FA kernels; several 2026 PRs
  in the upstream tree target the same overheads we measured (logits copy,
  grouped launches, MoE kernels).
* Competitive engines (Strata, FreeToken, Kindi) report large gains mainly on
  MoE overflow / long-context / speculative workloads; single-stream dense
  engine differences are usually within ~15%. This matches our measurements.

## 9. Image generation and editing (FLUX.2 klein 4B, unified API)

Measured on Dec 27 2026, RTX 4060 Laptop 8 GB, i7-13620H, 64 GB RAM, Windows.
Backend: stable-diffusion.cpp `master-1352-400a530` (MIT) as a managed local
subprocess; weights FLUX.2 klein 4B Q4_0 (2.29 GiB), Qwen3-4B-Instruct-2507
Q4_K_M text encoder (2.33 GiB), FLUX.2 VAE (0.31 GiB), all Apache-2.0.
Sampling: 4 steps, CFG 1.0, euler (recipe defaults).

| Work | Path | Result |
| --- | --- | --- |
| txt2img 512x512 | direct sd-server probe | 4.4 s generate (first load included), 4.7 s wall |
| txt2img 1024x1024 | `nyala image` (cold: starts server, loads model) | 9.37 s generate, 10.02 s wall |
| reference edit 1024x1024 | `nyala image --image ...` | 17.08 s generate, 17.86 s wall |
| txt2img 512x512 | `POST /v1/images/generations` (first, loads model) | 4.8 s |
| txt2img 512x512 | `POST /v1/images/generations` (warm) | 2.2-2.3 s |
| reference edit 512x512 | `POST /v1/images/edits` (warm) | 3.7-3.8 s |
| masked inpaint 512x512 | `POST /v1/images/edits` + `mask`, strength 0.75 | 2.3 s |

A text model (Qwen3-0.6B Q4) stayed resident in VRAM and answered a chat
request in 0.18-0.49 s in the same `nyala serve` process before and between
image requests; the image backend is started lazily on first use (about 1 s).
Concurrency check: with a sync 768x768 6-step image generation running in a
worker thread (5.8 s), a chat completion on the same server answered in 0.15 s
while the image was still generating (`tests/image_api.py`, 12/12 pass).

Quality checks (viewed): watercolor lighthouse (1024²), studio teapot (512²),
reference edits "red porcelain teapot" and "night scene with full moon" kept
the composition and followed the prompt; masked edit put a sunflower in a
glass vase inside the teapot and kept the unmasked area.

Negative / neutral findings:
- Inpaint strengths other than the default were not swept; one run at 0.75
  worked on klein 4B. Reference edit takes ~2x a txt2img at 1024² because the
  reference image is encoded through the VAE and text encoder path.
- The `z-image-turbo` recipe is defined but not downloaded or verified here
  (the download model files were not fetched in this round).
- `nyala pull` was verified for recipe presence checks and the generic code
  path compiles; a fresh multi-GB Hugging Face download through `nyala pull`
  was not re-run end to end (the weights were fetched directly while building
  the integration).

Not yet measured: a fair image-engine shootout (same weights/steps, wall time
and peak VRAM) against sd.cpp CLI, ComfyUI and other image engines; see issue #45.

## 10. LLM checks this round (Dec 27, 2026)

- Qwen3-0.6B Q4 CUDA `bench` temp 0 vs temp 0.7 (n=128, ctx 2048): decode
  362.3 vs 367.3 tok/s, prefill 15418 vs 17895 tok/s. The sampled path (full
  logits readback + CPU sampling) shows no measurable penalty against the
  argmax path at this size, so no sampled-decode optimization was added.
- Qwen3-0.6B Q4 CUDA pp256: nyala 16946 tok/s vs llama-bench 16763.8 tok/s in
  one interleaved run; repeated nyala runs spread 15400-17900 tok/s.
- GPT-OSS-20B MXFP4 `--fit` (ctx 4096, ncmoe 13, op-offload on) prefill at
  batch 256/512/1024: ~231-237 tok/s, decode ~32-35 tok/s. Differences are
  within run-to-run noise, so no automatic batch-size switch was added.
- Issue #44 (prefill gap) stays open until a lower-variance harness (median of
  interleaved runs) can show a repeatable gap.

## 11. Image engine benchmark, cross-modal memory and server responsiveness

### 11a. Fair image benchmark (same GPU, weights and sampling)

`bench/image_compete.py` (FLUX.2 klein 4B Q4_0, 4 steps, CFG 1.0, euler,
512x512 and 1024x1024, 3 reps, median; text model idle on CPU during this
benchmark so the GPU is free for image work; peak VRAM from nvidia-smi at
100 ms):

| Path | 512 wall | 512 gen | 1024 wall | 1024 gen | edit 512 wall | Peak VRAM 512 / 1024 |
| --- | --- | --- | --- | --- | --- | --- |
| nyala API | 1.96 s | 1.92 s | 7.14 s | 7.05 s | 3.48 s | 5266 / 6550 MiB |
| sd-server direct (startup model) | 2.02 s | 1.95 s | 7.19 s | 7.10 s | 3.55 s | 5175 / 6459 MiB |
| sd-server direct + model per request | 2.04 s | 1.94 s | - | - | - | - |
| nyala image CLI cold (2 reps) | 5.75 s | - | - | - | - | 5175 MiB |
| sd-cli one-shot cold (2 reps) | 6.02 s | - | - | - | - | 4653 MiB |

First run (earlier same day, before the poll change): nyala API 512 wall
2.33 s (gen 2.08), 1024 wall 7.62 s (gen 7.47), edit 4.15 s; direct 512 2.08 s,
1024 7.24 s, edit 3.54 s. The 200 ms job-poll sleep in `image_generate` added
0.25-0.6 s. With 20 ms polling for the first 3 s (then 100 ms) and 40 ms
service-readiness polling, Nyala matches direct sd-server within noise.

Cold CLI is within noise of sd-cli (both include CUDA init and model load);
warm server requests are ~2x faster than the cold one-shot path. Nyala's peak
VRAM is ~90 MiB (1.4%) above direct sd-server; the cause was not isolated
(probably sampling variation or the thread/residency options).

Not measured: ComfyUI, Fooocus, diffusers, other wrappers (not installed).

### 11b. Cross-modal VRAM management

* `--image-idle-ttl SEC` (default 300) passes `--weight-residency-ttl` to
  sd-server. Tested with `--image-idle-ttl 8` and Qwen3-0.6B resident (1356 MiB
  VRAM): after a 512x512 generation total VRAM was 5642 MiB; 10 s later it was
  back to 1356 MiB. The next generation worked and took 4.15 s wall vs 2.1 s
  warm; reload costs about 2 s.
* Qwen3-4B-Instruct-2507 Q4 on CUDA (3043 MiB VRAM) plus image generation in
  one `nyala serve` on 8 GB: chat answered in 0.40 s; 512x512 wall 5.25 s (gen
  4.58 s, total VRAM 5754 MiB); 1024x1024 wall 8.22 s (gen 8.14 s, total VRAM
  5134 MiB). No OOM. sd-server automatically offloaded more weights to RAM
  when the text model used 3 GB, which slows 512x512 but keeps 1024x1024 close
  to the free-GPU time (7.6 s vs 8.1 s).

### 11c. Server responsiveness under text load

Every connection now runs on a worker thread; text requests serialize on one
engine lock. During a 1.66 s chat generation (900 max tokens, Qwen3-0.6B):
`/health` 18 ms, `/v1/models` 15 ms, `/v1/system` 17 ms, all HTTP 200. Two
concurrent text completions both succeeded (queued). `tests/serve_concurrent.py`
2/2 pass; `tests/serve_prefix.py cuda` PASS; `tests/image_api.py` 12/12 pass.

## 12. Automatic hardware defaults and model download validation

### 12a. Thread count default = physical CPU cores

The old default (`-t 6`) was a fixed number. Nyala now detects physical CPU
cores at startup (`GetLogicalProcessorInformationEx`, with a logical/2
fallback) and uses that when `-t` is not given. On the i7-13620H (10 cores,
16 threads), CPU Qwen3-0.6B Q4, ctx 2048, pp128/tg64, two interleaved runs:

| Runs | default (10 cores) decode | `-t 6` decode | default prefill | `-t 6` prefill |
| --- | --- | --- | --- | --- |
| 1 | 86.0 tok/s | 80.9 tok/s | 755 tok/s | 686 tok/s |
| 2 | 78.7 tok/s | 75.8 tok/s | 698 tok/s | 637 tok/s |
| Sweep | 10 = 85.0 best; 12 = 81.2; 8 = 80.0; 6 = 79.0; 4 = 75.8 (single run) | | | |

Gain over the old default: +4-6% decode and +10% prefill. Benchmarks and tests
still pass an explicit `-t` so their comparisons stay controlled.

### 12b. `nyala pull` verified with real downloads

- Direct URL: `pull https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf`
  downloaded 19,077,344 bytes; `nyala generate` on the file produced text
  (llama architecture, load 230 ms).
- Hugging Face resolver: `pull hf://ggml-org/tiny-llamas:q4_0` listed the tree
  through the HF API, selected the one matching file
  (`stories15M-q4_0.gguf`) and downloaded it to
  `<models-dir>/tiny-llamas/`. Quant matching is case-insensitive.
- Both test downloads were removed after the check.

Still not re-run: a fresh multi-GB image-model download through `nyala pull`
(recipe metadata and the presence check are verified; URLs of both recipes
were checked with HTTP HEAD, and the bad FLUX.1-schnell VAE URL in
`z-image-turbo` was replaced with the public Comfy-Org file).

## 13. Phase: image speed, high-resolution accessibility, MoE and prefill checks

### 13a. Image attention kernel, tiling and high resolution

sd-server was probed directly with one flag per process (FLUX.2 klein 4B Q4_0,
1024x1024, 4 steps, same seed; second generation per process, warm):

| `--attn-type` | sample (warm) | `vae_decode` | image mean abs diff vs auto |
| --- | ---: | ---: | ---: |
| auto (flash) | 4.89 s | 1.40 s | 0 |
| flash | 4.95 s | 1.54 s | 0.00 |
| spark | 4.96 s | 1.47 s | 0.00 |
| sage | 4.39 s | 1.42 s | 2.46 / 255 |
| sage2 | 4.47 s | 1.48 s | 2.78 / 255 |
| sage2++ | 4.42 s | 1.47 s | 2.46 / 255 |
| int8 | 4.47 s | 1.47 s | 13.58 / 255 |
| off | 10.62 s | 1.41 s | 4.25 / 255 |
| sage3 | failed: needs SM120a kernels | - | - |

The sage2++ output keeps the same composition and prompt fidelity by eye
(mean diff 2.5/255 is mostly fur/texture micro-detail). int8 changes pixels
more (13.6/255) for the same sample time, so sage2++ is the default. Other
flags: `--segmented-compute off` and `--offload-to-cpu` did not help (6.52 s
vs 6.39 s, 7.16 s vs 6.39 s DGL total); `--max-vram 5` forced weight
streaming and took 15.6 s (cold) for 1024x1024.

High resolution (warm wall, 4 steps):

| Settings | 1536x1536 | 2048x2048 |
| --- | ---: | ---: |
| auto attention | 19.75 s, 7477 MiB peak | failed in VAE decode (needs ~10.8 GB) |
| sage2++ | 17.14 s (-13%), 7477 MiB | sampling only 31.6 s, decode OOM |
| sage2++ + VAE tiling | 21.28 s, 6405 MiB | 46.2 s, 6108 MiB peak |

Nyala now sends `--attn-type sage2++` by default, falls back once to the
backend default attention if the kernel fails (tested with `--image-attn
sage3`: warning logged, retry succeeded, 5.60 s cold CLI), retries once with
VAE tiling on a decode/allocation failure, and enables VAE tiling
automatically above 2.5 megapixels (override `"vae_tiling": true|false` in
the HTTP body). 1600x1600 through `serve` with Qwen3-0.6B resident (1.36 GB)
succeeded in 23.4 s via automatic tiling. Final `bench/image_compete.py`
(3 reps): nyala API 1.88 s (512), 6.57 s (1024), 16.41 s (1536), 3.39 s
(edit 512); sd-server default 2.02 / 7.23 s; sd-server with sage2++ 1.95 /
6.65 / 16.42 s; nyala CLI cold 5.66 s vs sd-cli 5.94 s (5.79 s with sage2++).
`tests/image_api.py` 12/12 pass with the new defaults.

### 13b. MoE larger-model accessibility vs llama.cpp (8 GB, hybrid offload)

Both engines run the same GGUF with routed expert layers on CPU, t=6,
b=256/ub=256, p=256, n=64, greedy. Nyala uses `--fit`; llama-bench uses
`-ngl 99 -ncmoe N -fa 1` (llama-bench has no explicit context flag).

| Model | Plan / placement | nyala pp / tg | llama-bench pp / tg | nyala ratio |
| --- | --- | ---: | ---: | ---: |
| gpt-oss-20b MXFP4 (20.9 B) | nyala 13/24 expert layers CPU, op_offload on; llama ncmoe 13 | 235.9 / 23.4 | 283.6 ± 29.3 / 20.3 ± 2.5 | 0.83x / 1.15x |
| Qwen3-30B-A3B Q4_K_M (30.5 B) | nyala 34/48 expert layers CPU, op_offload on; llama ncmoe 34 | 113.4 / 26.1 | 146.6 ± 12.8 / 21.4 ± 1.9 | 0.77x / 1.22x |

Nyala's `--fit` picks the same expert split as the hand-tuned llama-bench
flags and runs both 20-30 B MoE models on the 8 GB card. Decode is faster than
llama.cpp in these single nyala runs; prefill is still 17-23% slower. The
prefill gap is inside the op-offload/CPU expert GEMM path (autotune measured
off 5199 ms vs on 1043 ms for a 256-token gpt-oss prefill, so `on` is already
used). No prefill change was made this round; the gap stays an open item.

### 13c. Text prefill batch sweep (noise finding)

Qwen3-4B-Instruct-2507 Q4_K_M, CUDA, t=6, 2048-token synthetic prompt, 8
decode tokens:

| `-b` | prefill tok/s | decode tok/s |
| ---: | ---: | ---: |
| 256 | 3108.9 | 71.4 |
| 512 | 3186.4 | 71.2 |
| 1024 | 3383.6 | 70.5 |

Larger prefill batches gain +2.5% (512) and +8.8% (1024) on a 2048-token
prompt but need more compute memory and change the SWA ring sizing (which
assumes n_batch >= 256), so the default stays 256. The batch-size gain is
small next to the attention/context work, so it was not adopted this round.

## 14. Product direction: automatic planning, web UI, multi-engine fallback

Dec 27, 2026. Goal of this round: shift from inference research to a product:
zero-config optimization, one local UI/API for text and images, and using
another engine where the built-in one cannot do the job.

### 14a. Automatic planning and `nyala plan`

Environment: RTX 4060 Laptop 8 GB (7099 MiB free at plan time), i7-13620H,
threads 6 when passed explicitly, `--max-vram-mib` caps used for small-plan
checks.

| Model / flags | Result |
| --- | --- |
| Qwen3-0.6B Q4_K_M, `--device cuda` (no flags) | auto: 29/29 layer units on GPU, 0/28 experts on CPU, f16/f16 KV, ctx **8192** (was 4096), est GPU weights 373 + KV 896 MiB, spare 5318 MiB |
| Qwen3-0.6B Q4_K_M, `--max-vram-mib 800` | auto: 10/29 units on GPU, q8_0/q8_0 KV (rotation auto), ctx 4096, est 203.9 + 76.5 MiB |
| Qwen3-30B-A3B Q4_K_M, `--device cuda` (no flags) | auto: 49/49 units on GPU, 34/48 expert layers on CPU, f16 KV, ctx 4096, est 5933 + 384 MiB, spare 270 MiB (previously needed `--fit`; plain load fails on 8 GB) |
| Granite-3.1-3B-A800M, `--device auto --max-vram-mib 100` | auto: budget too small, falls back to CPU, generate succeeds on CPU |
| Qwen3-0.6B, `--device cpu` | auto: CPU only, ctx 4096, f16 KV |

Greedy text from the auto run (`-c 1024`, 8 tokens) equals an explicit run with
the planned flags (`-ngl`, `--n-cpu-moe`, `--kv-type`, `-c`): both produced
`" Paris. The capital of France is also"`. `--no-auto` and explicit `-ngl`
skip the planner (no `[auto]` line). `tests/auto_plan.py`: 9/9 PASS.
`tests/auto_fit.py` (existing `--fit` checks): 15/15 PASS. The planner only
reads GGUF metadata and tensor directories; its time is small next to model
load and was not measured separately.

### 14b. Built-in web UI and product API

One self-contained HTML page (24 KB, inline CSS/JS, no external requests) is
served at `GET /` (also `/ui`, `/index.html`; `/favicon.ico` returns 204).
Checked in desktop Chromium (dark scheme, 1600x900):

* Chat tab: sent "Say hello in five words."; the reply streamed into the
  assistant bubble (Qwen3-0.6B Q4_K_M, CUDA, ctx 1024). No console errors.
* Image tab: 512x512, 4 steps, prompt "A red cube on a white table"; async job
  completed in 4.6 s and the PNG rendered in the result pane with a Download
  link. FLUX.2 klein 4B Q4_0, sage2++ attention.
* System tab: showed text model, engine, device, context, KV, plan reason
  ("model fits fully on the GPU (29/29 layer units, f16 KV, ctx 1024, 6102 MiB
  spare)"), placement, memory estimate, runtime, image models, local models.

API checks (`tests/product_api.py`, 11/11 PASS): UI aliases and self-contained
page; `/v1/system` plan fields; `/v1/models/local` (17 GGUFs, 2 recipes, 6
catalog entries); streaming chat SSE concatenation equals the non-stream greedy
content (8 chunks, finish `length`); async image submit returns 202 with
`status_url` and polling returns a completed job with valid PNG bytes; bad JSON
returns 400, wrong method 405. Also fixed `nyala models --json`, which emitted
invalid JSON before (`"files":3/3` without quotes). `nyala pull <name>` aliases
were resolved from the Hugging Face tree (`qwen3-0.6b`, `gemma3-1b`,
`qwen3-4b`, `qwen3-30b-a3b`, `gpt-oss-20b`, `lfm2-350m`); `pull lfm2-350m`
reused the already downloaded files.

### 14c. Automatic llama.cpp fallback for text in `serve`

LFM2-350M Q4_K_M (`arch=lfm2`, 216 MiB) is rejected by the built-in engine
(`unsupported architecture 'lfm2'`). With `llama-server.exe` from the same
`b13656-mix-68a3149` bundle available (local `runtime/llama/` copy, 1.2 GB, not
committed), `nyala serve -m LFM2-350M-Q4_K_M.gguf -c 1024 -t 6` started the
fallback automatically:

* `/v1/system` reported `text_backend: llama.cpp`,
  `fallback_reason: "unsupported architecture 'lfm2'"`, `context: 1024`.
* `/v1/chat/completions` (greedy, max_tokens 6): `"Hi! How can I help"`.
  llama-server timings for that request: prompt 12 tokens at 409 tok/s,
  generation 6 tokens at 474 tok/s (RTX 4060, `-ngl 17` from the plan).
* Streaming SSE returned the same text as the non-stream request; `/v1/completions`
  and `/v1/models/local` worked; the UI stayed available.
* Killing `nyala` also terminated the fallback child (Job Object); no
  llama-server process remained.
* `--text-backend nyala` on LFM2 fails with the built-in error and no fallback;
  a missing `--llama-server` path fails with a hint naming the binary and paths.

`tests/fallback.py`: 13/13 PASS (auto fallback, forced `--text-backend llama`
with Qwen3-0.6B, built-in-only rejection, missing binary hint). The forced
Qwen3-0.6B completion check compares non-stream text with streamed text and both
were non-empty. Limits: fallback is `serve`-only; it ignores Nyala's prefix
cache, n-gram speculation and `--n-cpu-moe` split, and uses one server slot.

## 15. Phase: intelligent automatic engine and method selection

Environment: RTX 4060 Laptop 8 GB, i7-13620H, 64 GB RAM, Windows; models
Qwen3-0.6B Q4_K_M, Qwen3-4B Q4_K_M, LFM2-350M Q4_K_M, flux2-klein-4b (Q4
diffusion + Q4 text encoder). All numbers are from this laptop and include
run-to-run noise from other desktop processes.

### 15a. Text engine selection and cache

`nyala tune -m Qwen3-0.6B-Q4_K_M.gguf --workload chat` (ctx 1024, cuda, t=6)
after the final changes:

| Run | built-in prefill/decode | llama.cpp prefill/decode | chat score built-in / llama | choice |
|---|---|---|---|---|
| clean run | 4933.4 / 285.8 tok/s | 1078.1 / 291.9 tok/s | 398.3 / 373.6 | nyala |
| serve probe (product_api) | 9691.8 / 292.3 tok/s | 4255.1 / 345.6 tok/s | 412.3 / 477.1 | nyala (+15.7%, below the 25% switch margin) |

Qwen3-0.6B on CPU (`--device cpu`): built-in 737.1 / 107.0 (score 144.0) vs
llama.cpp 544.8 / 108.0 (score 142.1) -> nyala. Qwen3-4B Q4_K_M, workload
long: built-in 2069.4 / 74.6 (score 326.0) vs llama.cpp 1249.2 / 76.9 (score
308.5) -> nyala. The built-in engine wins these probes; llama.cpp is kept for
unsupported architectures, explicit `--text-backend llama`, and cases where it
wins clearly.

Cache reuse: first `serve` start on a fresh store logged `[auto] engine probe`
and `source=bench`; the second start logged `[auto] engine nyala (cache,
bench)` and `source=cache` with no probe (llama-server child not started).
`--engine-bench off` stored/used `source=heuristic`; a later `--engine-bench
on` upgraded it to `basis=bench`.

Recovery: `serve --text-backend llama` on Qwen3-0.6B, then
`taskkill /F /IM llama-server.exe`; the next non-stream chat returned HTTP 200
and the log showed `[serve] recovered: llama.cpp restarted`; `/v1/system`
reported `source=recovered`, `fail_llama=1`.

Cached incompatibility: LFM2-350M start 1 recorded `failed_nyala=true` with
`unsupported architecture 'lfm2'`; start 2 logged `built-in engine unavailable
(cached)` and served through llama.cpp without loading the built-in engine.

Negative finding / robustness: a one-shot probe made right after other GPU
work reported built-in 184.0 / 3.7 tok/s vs llama 48.2 / 5.8 tok/s (both far
below normal, likely external GPU contention). With the old 10% margin this
cached `llama` for that key and the next serve used llama.cpp (Qwen3 thinking
output then differed). Fix: both probes keep the better of two timed samples
and the switch margin is 25%. After the fix the same tests choose the built-in
engine again. Remaining limit: a disturbance that lasts through both samples
could still affect the stored result; `nyala tune` re-measures on demand.

### 15b. Image attention selection and failure memory

`nyala tune --tune-image --recipe flux2-klein-4b --tune-attn
sage2++,sage3,flash`: `sage2++` and `flash` both worked at 256x256 1 step
(server-side job time roughly 350-730 ms; the faster of the two swapped between
runs, so the tiny probe ranks close kernels inconsistently); `sage3` failed
(`needs SM120a` / cannot load component) and was saved in `failed_attn`.
`serve --image-attn auto` read the tuned kernel (log `[image] attention:
sage2++ (source=tuned)`), generated a 512x512 1-step image (HTTP 200) and
reported it in `/v1/system.image_selection` together with the failed list.
After appending the tuned kernel to `failed_attn`, the next serve start skipped
it and used the next tuned working kernel (`flash`, `source=tuned`), logged as
`tuned fallback: fastest working kernel not marked failed`.

### 15c. Learned VAE tiling threshold

With a fresh store, a 2048x2048 1-step image ran with the default auto tiling:
33.97 s wall (32.37 s generate), log `[image] VAE tiling on for 2048x2048
(auto)`. 2048x2048 is already above the default 2.5 MP threshold, so no OOM
retry occurred. The learned-threshold path was verified by setting
`tiling_over_px=100000`, `tiling_learned=true` in the store: a 512x512
1-step request auto-tiled (`[image] VAE tiling on for 512x512 (auto)`) and
`/v1/system.image_selection` reported the learned threshold. A natural OOM
retry below 2.5 MP (for example 1536x1536 with a resident text model) was not
reproduced in this round; that path is covered by the retry code and needs a
real memory failure to store the threshold.

### 15d. Tests

`tests/smart_image.py` 7/7 PASS (about 1 min 50 s; creates a temporary models
root with a junction to `models/sd` so the real store is not changed).
Re-run after the probe/margin change: `tests/smart_text.py` 11/11,
`tests/product_api.py` 11/11, `tests/auto_plan.py` 9/9, `tests/auto_fit.py`
15/15, `tests/fallback.py` 13/13 PASS. `tests/image_api.py` needs an external
serve on port 8091 and was not re-run this round.

### 16. Image execution options: linear i8 and step caches (issue #64)

#### 16a. Exploration (sd-server flags and request cache fields)

flux2-klein-4b, RTX 4060 Laptop 8 GB, prompt "a red fox walking through fresh
snow at sunrise", euler, cfg 1.0. 1024x1024, 4 steps, seed 3, sage2++ (wall
seconds, mean absolute RGB diff vs the raw baseline of the same server):

| option | wall (s) | vs raw | mean diff /255 | PSNR (dB) |
|---|---:|---:|---:|---:|
| raw baseline | 7.25 | - | 0 | - |
| `--linear-type i8` | 6.07 | -16% | 11.4 | 20.6 |
| `spectrum` warmup=2 | 5.74 | -21% | 10.3 | 23.6 |
| `linear_i8 + spectrum` warmup=2 | 4.57 | -37% | 14.2 | 20.2 |

At 512x512, 4 steps, seed 3: raw 2.02 s; `spectrum` warmup=2 1.65 s (diff
10.7/255); `dbcache` threshold=0.15,warmup=2 1.64 s (diff 10.3); `dbcache`
threshold=0.5,warmup=1 1.31 s (diff 24.5); `linear_i8` 1.87 s vs its own raw
baseline; `linear_i8+spectrum` 1.51 s (diff 14.7 vs raw). Earlier run with seed
2: raw 6.67 s, linear i8 5.48 s (-18%, diff 7.16/255), spectrum warmup=2 5.64 s
(diff 8.44), dbcache threshold=0.15,warmup=2 5.65 s (diff 7.62), dbcache
threshold=0.5,warmup=1 4.63 s (diff 25.2). Pixel differences depend on the
seed, but the ranking and the quality ordering were stable.

Negative findings: step caches with their default options skipped 0 of 4 steps,
including EasyCache even with threshold=1.0 (its default warmup is too high
for a 4-step model here); cache-dit and taylorseer defaults reused nothing;
`ucache` is unsupported for DiT; a cache needs `warmup=2` (or warmup=1 with a
higher threshold) to reuse a step in a 4-step generation. `--conv-direct on`,
`--segmented-compute off` and `--batched-cfg off` measured within noise (diff
0; no speedup). The quality difference of the useful options is real (PSNR
about 20-24 dB), so the gate matters and `--image-opt quality` keeps exact raw
pixels.

#### 16b. Tune, selection and fallback

`nyala tune --tune-image --recipe flux2-klein-4b --tune-attn flash --tune-opt
linear_i8,spectrum` ran the attention probe, then measured baseline,
`spectrum` and `linear_i8` at 512x512 4 steps with two timed runs per option
and WIC-decoded pixel diffs. Runs: baseline 1.94-2.10 s (diff 0), `spectrum`
1.68-1.71 s (diff 9.1-9.2), `linear_i8` 1.70-1.81 s (diff 8.4-8.6), except one
run disturbed by external load (baseline 5.5 s, spectrum 10.2 s) where the
auto choice still followed the measured times. Both `spectrum` and
`linear_i8` passed the 12/255 gate; `auto_opt` matched the faster one. In 
separate runs `--image-opt auto` selected `spectrum` (raw server, cache fields
in payload) and `linear_i8` (sd-server restarted with `--linear-type i8`),
both returning HTTP 200 images; `/v1/system.image_selection` and the log
`[image] execution: <name> (source=tuned)` matched the stored measurements.
`--image-opt quality` forced baseline/raw, explicit `--image-linear i8
--image-cache-mode spectrum --image-cache-option warmup=2` produced an image
with source `user` and the option in the sd-server command/payload. Injecting
a bogus cache mode as the fastest tuned option: the first request returned an
image after one retry (`bogus_cache` added to `opt_failed`, selection source
`fallback`), the warning was logged, and the failed option was saved in the
store.

#### 16c. Negative finding: llama-server MoE expert cache

llama-server on Qwen3-30B-A3B Q4_K_M (`-c 1024 -t 6 -ngl 99 -ncmoe 34 -fa on
-b 256`): best samples ~57.6/33.2 tok/s prefill/decode plain. `--moe-cache-mib
auto` logs a warning that the tensor placement is unsupported ("not using a MoE
cache") and measured 59.1/35.4; `--moe-cache-mib 1024` fails context init
("MoE cache is too small") and the server still served without cache;
`--fit on --moe-cache-mib auto` also did not use the cache. So MoE expert
caching is not usable with `-ncmoe` in this llama-server bundle and was not
integrated.

#### 16d. Tests

`tests/image_opt.py` 9/9 PASS (about 2 min; temp models root with junction to
`models/sd`): unknown --tune-opt rejection, tune measurement and pixel diff,
quality-gate choice, store entry, serve auto selection (both linear i8 and
spectrum observed across runs), quality level, explicit overrides, runtime
fallback and persistence of `opt_failed`. `tests/smart_image.py` 7/7 PASS
after passing `--tune-opt off` for its attention-only run (about 1 min 50 s).

### 17. Automatic greedy speculation in serve (issue #65)

`serve` now turns on n-gram speculation for greedy requests by default (8 draft
tokens) unless `--spec` is passed; `--spec 0` disables it. Exploration on
Qwen3-0.6B Q4_K_M CUDA, `bench -p ... -n 96 --temp 0 --json`, ctx 1024:

| prompt | spec 0 tok/s | spec 8 min-match 3 | spec 8 min-match 5 |
|---|---:|---:|---:|
| repeated code | 346.3 | 1952.9 (5.6x; 88/88 accepted) | 1763.4 (88/88 accepted) |
| sky explanation | 337.7-359.2 | 757.2-855.7 (2.2-2.4x; 64/72 accepted) | 728.8 (2.1x; 64/64) |
| fresh fox story | 352.9-355.4 | 265.4-272.2 (0.75-0.77x; 2/16 accepted) | 367.2 (+3%; 0 drafts) |

First design with suffix match 3 was a negative result on fresh prose: two
rejected 8-token verify batches cost about 24% of decode speed. The automatic
mode therefore uses suffix match 5 (still copies repeated code/text/numbers)
while explicit `--spec N` keeps the documented default suffix length 3.

`GET /v1/system` reports `speculation: {enabled, draft_tokens, kind,
automatic, min_match}` and the log prints `[serve] greedy speculation:
automatic n-gram drafter, 8 draft tokens, suffix match 5 (use --spec 0 to
disable)`. `tests/spec_decode.py` 19/19 PASS: added serve without `--spec`
(greedy completions equal the CLI baseline, chat streaming equals non-stream,
system reports enabled/automatic/8/min_match 5, log shows auto + `[spec]`) and
serve with `--spec 0` (disabled, exact baseline text, no `[spec]` lines).
`tests/product_api.py` 11/11 PASS. The System tab row "Greedy speculation" was
not visually checked.

### 18. Workload-aware text engine probe length (issue #66)

The text probes used a fixed 2-unit prompt (69 tokens), which gave the built-in
engine a large prefill lead from low overhead. The probe prompt now repeats the
same unit according to workload and context (12 generated tokens, ctx 1024):
103 tokens for `chat`, 239 for `even`, 477 for `long`; both engines receive the
same text and report identical `prompt_tokens` in `nyala tune --json` and in the
serve log reason (`benchmark (long, probe 477 tokens): ...`).

Qwen3-4B-Instruct-2507 Q4_K_M, CUDA, auto plan, one tune run per workload
(prefill/decode tok/s; score):

| workload | probe | built-in | llama.cpp | delta | choice |
|---|---:|---|---|---|---|
| chat | 103 | 2374 / 76.5 (107.8) | 2496 / 79.9 (112.6) | llama +4% | nyala |
| even | 239 | 3594 / 75.9 (148.7) | 3150 / 78.4 (153.1) | llama +3% | nyala |
| long | 477 | 3330 / 76.4 (350.0) | 3433 / 77.1 (353.6) | llama +1% | nyala |

With the old 69-token probe the long run measured built-in 2069/74.6 vs
llama.cpp 1249/76.9 (RESULTS 15a: built-in +65% prefill). The longer probe
shows llama.cpp prefill is not slower at realistic prompt sizes; both engines
are within a few percent, so the 25% switch margin keeps the built-in engine.

Qwen3-0.6B Q4_K_M, CUDA, ctx 1024: at 103 tokens built-in 11013/280.6 vs
llama.cpp 4286/341.8 (llama +19% score, below the 25% margin -> nyala). At 477
tokens built-in prefill was 9.8-16.0k tok/s and llama.cpp 3.2-14.4k tok/s; the
long-workload llama score ratio varied across runs: 1.04, 1.16, 1.38 (three
tune runs) and 1.257 (a serve probe, scores 1206.7 vs 1516.7), so llama.cpp was
selected when the ratio crossed 1.25 (one of the tune runs and that serve
probe) and the built-in engine stayed otherwise. Negative/limit finding: for
small fast models the long-workload choice sits near the switch margin because
run-to-run prefill/decode variance is large; a stable policy would need more
samples or a higher margin. The probe change was kept because it removes the
strong short-prompt bias against llama.cpp.

`tests/smart_text.py` 12/12 PASS: new check "workload-aware probe prompt length"
(chat 103/103, long 477/477 tokens for both engines, long >= 3x chat, reason
shows `probe 477 tokens`); the serve long-workload checks now compare the chosen
backend with the reported scores and the 25% margin instead of assuming the
built-in engine. `tests/product_api.py` 11/11 PASS after the probe change
(default chat probe 103 tokens still selects the built-in engine for
Qwen3-0.6B; streaming chat equals non-stream, image job completes).

### 19. External Ollama text engine (issue #70)

Nyala now uses an installed Ollama server as a third text engine. When `-m` is
not a local GGUF file, `serve` discovers Ollama (default
`http://127.0.0.1:11434`, `--ollama-url` or `OLLAMA_HOST`), resolves an
installed model, benchmarks it through native `/api/generate` timings, and
proxies OpenAI chat/completions (JSON and SSE) to Ollama. `nyala engines`
lists reachability, version and model names; `/v1/system` reports
`text_backend: ollama` with `engine_selection.ollama` scores and model info.

Measured on this machine: Ollama 0.40.21, qwen2.5:3b Q4_K_M, RTX 4060 Laptop,
float probe prompt 103 tokens (chat), 12 generated tokens. Fresh serve probes:
8.9-10.3k tok/s prefill, 101-115 tok/s decode, score 143.97-162.90 across two
runs; the difference between runs shows Ollama's own timing variance. Native
timings exclude model load time, so the warm-up request does not skew the
score. Restarted serve with the same store reported source `cache`, the same
score and reason, and served a chat request without a new probe. Test chat
with a wrong client model name was rewritten to qwen2.5:3b (response model
`qwen2.5:3b`, content "Hi"); SSE streaming returned 17 chunks with
`[DONE]`; `/v1/completions` returned "Hello! How can".

Limits/negative findings: Ollama manages its own context (`/v1/system` context
is 0, shown as "managed by Ollama"), sampling defaults and model store, so
Nyala's context, KV and speculation flags do not apply to this engine. The
integration is loopback `http://` only. Ollama cannot load an arbitrary local
GGUF file through its API without importing it into the user's Ollama store,
which Nyala does not change; therefore local GGUF paths only benchmark the
built-in and llama.cpp engines, and Ollama is selected for models that exist
only in Ollama. `tests/ollama_engine.py` 16/16 PASS (skips cleanly when Ollama
is not reachable); `tests/smart_text.py` 12/12 and `tests/product_api.py` 11/11
still PASS. The System tab engine/choice rows for Ollama were updated in code
but not visually checked.

### 20. Automatic prefill batch selection (issue #72)

Automatic planning now chooses the prefill batch from the plan memory budget.
When no `-b` was given and the plan is fully GPU-resident (all layer units on
GPU, no CPU expert layers), ctx >= 512 and at least 4 GiB stay spare after
weights + KV, the batch rises from 256 to 512. The plan JSON and `nyala plan`
report `batch`; explicit `-b` and CPU, partially offloaded or tight-budget
plans keep 256.

Measured prefill on Qwen3-0.6B Q4_K_M and Qwen3-4B Q4_K_M, CUDA, synthetic
prompt 480 tokens (`nyala bench --bench-tokens 480`):

| model | ctx | threads | batch 256 | batch 512 | batch 1024 |
|---|---:|---:|---|---|---|
| Qwen3-0.6B | 1024 | 6 | 10367 tok/s | 14049 (+35%) | 13828 |
| Qwen3-4B | 1024 | 6 | 3165 tok/s | 3358 (+6%) | 3460 |
| Qwen3-0.6B run 1 | 8192 | 10 | 14470 tok/s | 18712 (+29%) | - |
| Qwen3-0.6B run 2 | 8192 | 10 | 10585 tok/s | 11456 (+8%) | - |
| Qwen3-4B | 8192 | 10 | 3162 tok/s | 3157 (flat) | - |

Decode at ctx 1024: Qwen3-0.6B 298.1 (256), 305.5 (512), 262.2 (1024) tok/s;
Qwen3-4B 77.2, 74.9, 76.5 tok/s. At ctx 8192 Qwen3-0.6B decode was
343.9/276.8 (256) vs 300.9/260.4 (512); Qwen3-4B 75.2 (256) vs 70.6 (512).
A short 103-token prompt showed no reliable prefill difference (6195 vs 5000
tok/s), as expected when both batches process one prompt chunk. Limits: run
variance is large (two ctx 8192 runs gave +29% and +8%), batch 1024 gave no
extra gain over 512 and lowered decode on Qwen3-0.6B, and Qwen3-4B saw no
prefill gain, so the 4 GiB spare threshold gives 512 to Qwen3-0.6B (5318 MiB
spare) and keeps 256 for Qwen3-4B (3059 MiB spare). `tests/auto_batch.py` 7/7
PASS (plan JSON batch, explicit -b, CPU, tight budget, Qwen3-4B);
`tests/auto_plan.py`, `tests/auto_fit.py`, `tests/product_api.py` and
`tests/smart_text.py` still PASS after the change.

## 21. Same-model Ollama candidate (local GGUF) — issue #74

`serve` and `tune` can now pair a local GGUF with an installed Ollama model
whose `/api/show` `model_info` matches the GGUF signature (architecture,
block count, embedding/feed-forward length, attention head counts, key/value
length and `general.file_type` quantization), or with an explicit
`--ollama-model NAME`. The matched model joins built-in and llama.cpp as a
third probe candidate with the same workload-aware prompt; challengers must
beat the built-in engine by 25% and the highest score wins.

Live measurement with Ollama 0.40.21 and Qwen3-0.6B Q4_K_M (CUDA, ctx 1024,
chat workload, 103-token probe): built-in 11950.8 tok/s prefill, 331.6 tok/s
decode (score 468.2); llama.cpp 9671.4 / 398.9 (score 560.0); Ollama
`qwen3:0.6b` 23694.5 / 328.4 (score 466.4). The built-in engine stayed
selected because neither challenger beat `468.2 * 1.25 = 585.2` (llama.cpp
was 560.0, Ollama 466.4). The Ollama match reported `GGUF file_type 15,
28 layers, 1024 embd`. `Qwen3-0.6B-Q8_0.gguf` correctly did not match the
Q4_K_M Ollama model.

Mock-Ollama test (`tests/ollama_local_select.py`, 12/12 PASS): metadata
auto-match, three-engine `tune` selecting a much faster fake Ollama
(score 3810 vs built-in 448), `serve` reusing the cached decision and
rewriting the `model` field, cached restart with no new native probe, runtime
fallback to the built-in engine after the mock stopped (`source: recovered`,
`fail_ollama: 1`), and clear rejection of an unmatched quantization under
forced `--text-backend ollama`. Existing `tests/ollama_engine.py` 16/16,
`tests/smart_text.py`, `product_api`, `auto_plan`, `auto_fit` and
`auto_batch` remain PASS. `smart_text.py` now fixes `--batch 256` for its
cache tests because automatic batch can change with free GPU memory (for
example when Ollama has a model loaded), changing the plan key. Limits:
matching is metadata-exact and conservative (no fuzzy cross-quantization or
different-shape matching); Ollama is loopback-only; Ollama settings such as
context and sampling remain Ollama's.

## 22. Shared storage: local import and hard-link dedupe — issue #76

`nyala import PATH.gguf [--name NAME]` adds a local GGUF to the model store
with a hard link when the source is on the same NTFS volume (no extra disk
space) and copies it across volumes. `nyala dedupe [--apply] [--models]
[--runtime]` finds identical files by size, full-file 64-bit FNV-1a hash and
byte comparison; the default is a dry-run report, `--apply` replaces extra
copies with hard links through a temporary rename.

Measured in this workspace with the real runtime folders:

* `nyala dedupe --runtime` scanned 55 files (3,753,317,888 bytes) and found 15
  duplicate groups, 1,256,662,272 bytes (1.17 GiB) reclaimable:
  `cublasLt64_12.dll` 451.6 MiB x3, `cublas64_12.dll` 95.4 MiB x3,
  `ggml-cuda.dll` 634.1 MiB x2, and 12 smaller ggml CPU/tool DLLs shared
  between `runtime/ggml` and `runtime/llama`.
* `nyala dedupe --runtime --apply` linked all 15 copies with 0 skipped and 0
  errors; re-running the dry run reported 0 reclaimable bytes and 18 already
  linked entries. `runtime/llama` apparent size fell from 1.2 GiB to 26 MiB
  while its files still work through the links.
* `nyala dedupe --models` scanned 19 files (51.9 GB) and found 3 groups, all
  already hard linked (0 bytes reclaimable): `models/sd` shares its VAE,
  FLUX.2 Klein diffusion model and Qwen3-4B text encoder with the text/image
  folders.
* `tests/storage.py` 9/9 PASS on temporary directories: import hard link
  (nlink 2, saved bytes reported), repeat import `already`, inside-store no-op,
  rejection of bad names/missing/non-GGUF/different-content conflicts, dedupe
  dry-run/apply/idempotent re-run, and runtime DLL dedupe across three folders.

Limits: NTFS hard links only (copy fallback across volumes); identical bytes
only (no cross-quantization or partial-shard dedupe); import is for `.gguf`
text files, image models still come from `nyala pull`; the command never
deletes files, so dedupe of a file the user later edits in place would affect
its linked copies. Runtime dedupe was applied locally to this workspace's
gitignored runtime folders; fresh checkouts still need one
`nyala dedupe --runtime --apply`.

## 23. Image low-VRAM CPU offload and memory recovery — issue #78

`--image-low-vram auto|on|off` (default `auto`) controls sd-server CPU offload
(`--offload-to-cpu --backend clip=cpu,vae=cpu`: weights in RAM, text encoder
and VAE on CPU, diffusion on GPU). `auto` enables it when recipe weights plus
1 GiB overhead exceed the GPU's total VRAM, or retries with it after an image
memory error; `--image-max-vram VALUE` forwards `--max-vram` to sd-server.
On a memory error the retry order is VAE tiling, CPU weight offload, then the
raw execution baseline; a successful offload retry in `auto` mode is saved in
the image experience store (`low_vram: true`), while a failed retry is not.

Measured on the RTX 4060 Laptop (8 GB), flux2-klein-4b, 256x256, 2 steps,
seed 1, CUDA (CLI `nyala image`):

| mode | wall | generate |
|---|---:|---:|
| default (`auto`, weights fit total VRAM) | 3.46 s | 2.70 s |
| `--image-low-vram on` | 11.45 s | 10.63 s |

CPU offload works and returns a valid image, but is about 3.3x slower on this
card, so it is used only for smaller cards, explicit `on`, or recovery.
`--image-max-vram 3` was accepted by sd-server and generated successfully. An
injected 0.5 GiB cap failed the GPU memory precheck; Nyala retried VAE tiling,
then CPU weight offload (logging both warnings and the learned reason), and
did not persist `low_vram: true` because the offload retry also failed.

`tests/image_offload.py` PASS (4 checks): invalid mode rejected; forced `on`
generates and logs the offload decision; `auto` keeps a fitting recipe on GPU
without offload; injected memory failure runs the tiling -> offload retry
sequence. Limits: the proactive auto decision uses total VRAM, not free VRAM,
so a partly used large GPU relies on reactive retry; offload costs latency;
`--image-max-vram` is passed through and its exact behavior depends on
sd-server. `image_api.py` is an external-server script and was not applicable
without a manually started server; CLI and serve image fields were not
re-validated visually.

## 24. Hugging Face pull matching and competitive benchmark refresh — issue #80

`nyala pull hf://repo:QUANT` now requires the quant to be a whole filename
token (boundaries `-`, `_`, `.`, `/`, `\` or string ends), so `Q4_XS` does not
match `IQ4_XS`; when nothing matches it lists up to ten `.gguf` files in the
repository. `--dry-run` prints the planned URL/destination pairs (also for
direct URLs and image recipes) without downloading. `tests/pull_hf.py` 7/7
PASS against the public API: `Q4_XS` rejected with file list, `IQ4_XS` selects
one file, `Q4_K_M` selects one file, uncensored
`mradermacher/Llama-3.2-1B-Instruct-abliterated-GGUF:Q4_K_M` dry-run selects
its Q4_K_M file, flux2-klein recipe dry-run plans 3 files, direct URL dry-run,
invalid target error.

`bench/compete.py` now resolves `llama-bench.exe` from `runtime/llama/` first
(copy the matching prebuilt wrapper there), then `NYALA_LLAMA_DIR`, then the
old research folder; uses nyala's automatic plan/batch by default (`--batch N`
forces a batch); unloads any Ollama model before each nyala run; skips missing
engines cleanly.

Refreshed run `bench/results/20261228_171821_compete`, RTX 4060 Laptop 8 GB,
i7-13620H, threads 6, ctx 4096, pp~256, tg 64, greedy, median of 2, same GGUF
weights for all engines:

| model | device | engine | prefill tok/s | decode tok/s | nyala/llama | nyala/ollama |
|---|---|---|---:|---:|---:|---:|
| qwen3-0.6b Q4_K_M | CUDA | nyala | 16737 | 367.3 | 0.89x pp, 1.00x tg | 1.38x pp, 1.42x tg |
| | | llama.cpp | 18842 | 368.8 | | |
| | | Ollama | 12162 | 258.3 | | |
| qwen3-0.6b Q4_K_M | CPU | nyala | 652 | 76.7 | 0.98x pp, 0.96x tg | 1.07x pp, 1.02x tg |
| | | llama.cpp | 666 | 79.7 | | |
| | | Ollama | 611 | 74.9 | | |
| gemma3-1b Q4_K_M | CUDA | nyala | 11598 | 210.3 | 0.96x pp, 1.02x tg | 2.28x pp, 1.21x tg |
| | | llama.cpp | 12029 | 205.6 | | |
| | | Ollama | 5082 | 173.9 | | |
| gemma3-1b Q4_K_M | CPU | nyala | 175.8 | 49.3 | 0.94x pp, 0.98x tg | 0.92x pp, 0.95x tg |
| | | llama.cpp | 186.4 | 50.6 | | |
| | | Ollama | 190.7 | 51.7 | | |

Reading: CUDA decode is at parity with llama.cpp and 1.21-1.42x Ollama;
CUDA prefill is 0.89-0.96x llama.cpp and 1.38-2.28x Ollama in this run.
CPU decode is 0.96-0.98x llama.cpp; CPU prefill is 0.94-0.98x llama.cpp and
0.92-1.07x Ollama. Ollama prefill varies strongly between runs (qwen3 CUDA
was 21153 tok/s in the earlier run, 12162 here), so the Ollama prefill ratio
is not stable; the earlier run is kept as history. Limits: median of 2 runs
is noisier than 3; `llama-bench.exe` is a prebuilt local tool not in git;
Ollama timing comes from its native durations and uses its own batch/settings.
