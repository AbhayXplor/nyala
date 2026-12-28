# Changelog

## 1.0.0-rc1 (unreleased)

### Release readiness
- V1 release candidate preparation (issue #82): version string `1.0.0-rc1`,
  updated CLI description and friendly build/launcher preflight errors.
- Rewritten README for a product presentation: original Nyala logo and brand
  assets, live UI screenshots, installation and quick start, architecture,
  developer API examples, a fair comparison using measured results and honest
  limits. Full CLI/API reference moved to `docs/CLI.md`.
- Original geometric nyala emblem in `assets/nyala-logo.svg`/`.png`; built-in
  web UI uses the same mark in the header and as its favicon.
- Repository guardrails: `tests/repo_check.py` (required release files, doc
  and asset links, version consistency, no tracked binaries/weights) and
  GitHub Actions workflow `.github/workflows/ci.yml` running on
  `windows-latest`.
- Benchmark and test scripts now use project-local `runtime/llama/` by default
  (with `NYALA_LLAMA_DIR` override) instead of a sibling research folder.
- Rewritten V1 `docs/RELEASE_CHECKLIST.md` with completed readiness checks and
  explicit owner-approved launch gates; issue/milestone triage completed
  (issues #15 and #19 closed as done; non-blocking work moved to Post-V1
  milestones; launch gate tracked in issue #83).
- Public release and security audit: Nyala's own code relicensed from MIT to
  Apache License 2.0 (`LICENSE`, `NOTICE`, README, CONTRIBUTING and
  `docs/ATTRIBUTION.md` updated). All third-party MIT licences and copyright
  notices are preserved unchanged. Added `SECURITY.md`, pinned CI actions to
  commit SHAs, enabled GitHub secret scanning, push protection, Dependabot
  alerts and private vulnerability reporting, and added licence/notice checks
  to `tests/repo_check.py`.

### Added
- Hugging Face pull improvements and competitive benchmark refresh (issue #80):
  `nyala pull hf://repo:QUANT` now matches the quant as a whole filename token
  (`Q4_XS` no longer matches `IQ4_XS`), lists up to ten available `.gguf`
  files when no quant matches, and supports `--dry-run` to print planned URLs
  and destinations without downloading. `tests/pull_hf.py` PASS (7 checks,
  network with clean offline skip). `bench/compete.py` prefers the
  project-local `runtime/llama/llama-bench.exe`, supports automatic nyala
  batch (`--batch 0` default), unloads Ollama before nyala runs and skips
  missing engines cleanly. Refreshed measurement (`20261228_171821_compete`,
  median of 2, qwen3-0.6b and gemma3-1b Q4_K_M): nyala CUDA decode matches
  llama.cpp (1.00-1.02x) and is 1.21-1.42x Ollama; CUDA prefill is 0.89-0.96x
  llama.cpp and 1.38-2.28x Ollama; CPU is 0.94-0.98x llama.cpp decode.
- Image low-VRAM CPU offload and recovery (issue #78): `--image-low-vram
auto|on|off` (default `auto`) and `--image-max-vram VALUE` (forwarded as
  sd-server `--max-vram`). `on`, a learned entry, or `auto` when recipe weights
  + 1 GiB exceed the GPU's total VRAM starts sd-server with `--offload-to-cpu
  --backend clip=cpu,vae=cpu` (weights in RAM, text encoder and VAE on CPU) and
  logs `[image] low VRAM offload: ...`. On an image memory error the request
  retries with VAE tiling, then CPU weight offload, then the raw baseline;
  a successful offload retry in `auto` mode is saved as `low_vram` in the image
  experience store. `image_selection` reports `offload` and `offload_reason`.
  `tests/image_offload.py` PASS (4/4): forced on generates and logs the
  decision, auto leaves a fitting 8 GB recipe on GPU, an injected memory
  failure retries tiling then offload without falsely learning success, and
  invalid modes are rejected. Measured 256x256, 2 steps, flux2-klein-4b on the
  8 GB RTX 4060: baseline 3.46 s (2.70 s generate) vs CPU offload 11.45 s
  (10.63 s generate), about 3.3x slower; offload is therefore reserved for
  low-VRAM cards, explicit `on`, or memory-error recovery. `--image-max-vram 3`
  passed through to sd-server succeeded; a 0.5 GiB cap triggered the retry
  sequence as expected.
- Shared storage commands (issue #76): `nyala import PATH.gguf [--name NAME]`
  adds a local GGUF to the model store with a hard link when it is on the same
  NTFS volume (zero extra disk space) or copies across volumes; an existing
  identical destination is reused, different content is never overwritten, and
  `--name` rejects path traversal. `nyala dedupe [--apply] [--models]
  [--runtime] [--json]` finds identical model weights and runtime DLL/EXE
  files by size, full-file FNV-1a hash and byte comparison; dry-run reports
  groups and reclaimable bytes, `--apply` replaces extra copies with hard
  links through a safe temporary rename. `tests/storage.py` 9/9 PASS. Measured
  on this workspace: runtime dry-run found 15 duplicate groups and
  1,256,662,272 bytes (1.17 GiB) reclaimable across `runtime/ggml`,
  `runtime/llama` and `runtime/sd` (cublasLt 451.6 MiB x3, cublas 95.4 MiB x3,
  ggml-cuda 634.1 MiB x2, plus ggml CPU/tool DLLs); `--apply` linked 15 copies
  with 0 errors and a re-run reported 0 reclaimable. Model store dry-run found
  only already-linked copies (0 bytes reclaimable).
- Same-model Ollama candidate for local GGUF files: `serve` and `tune` now
  match a local GGUF against installed Ollama models via `/api/show`
  `model_info` (architecture, block count, embedding/feed-forward length,
  attention head counts, key/value length, `general.file_type`
  quantization), or accept an explicit `--ollama-model NAME`. A match joins
  the built-in engine and llama.cpp as a third benchmark candidate with the
  same workload-aware probe prompt; challengers must beat the built-in engine
  by 25% and the highest score wins. Ollama requests are proxied with the
  model rewritten; if Ollama fails at runtime, `serve` switches to the best
  local engine, retries the request and records `source: recovered` and
  `fail_ollama` in the experience store. Cache keys include the matched
  Ollama model/URL/version. `tests/ollama_local_select.py` 12/12 with a mock
  Ollama server (auto-match, three-engine tune, model rewrite, cached restart,
  runtime fallback, unmatched quantization rejection); `tests/ollama_engine.py`
  16/16, `tests/smart_text.py`, `product_api`, `auto_plan`, `auto_fit`,
  `auto_batch` PASS. Live check on Qwen3-0.6B Q4_K_M matched `qwen3:0.6b`:
  built-in 11951 prefill / 331.6 decode (score 468.2), llama.cpp 9671 / 398.9
  (560.0), Ollama 23695 / 328.4 (466.4); built-in stayed selected because
  neither challenger beat 1.25x and llama.cpp was below the margin.
- Product direction: intelligent automatic optimization, one local API/UI for
  text and images, and multi-engine fallback where it helps.
- Automatic prefill batch selection (issue #72): automatic and `--fit` planning
  now raise the prefill batch from 256 to 512 when no `-b` was given, the plan
  is fully GPU-resident (no CPU expert layers), ctx >= 512 and at least 4 GiB
  stay spare after weights + KV. `AutoPlan.batch`, plan JSON and `nyala plan`
  show the chosen batch; `-b`, CPU, partially offloaded and tight-budget plans
  keep their value. Measured 480-token prefill on Qwen3-0.6B: 10367 -> 14049
  tok/s at ctx 1024 (+35%), 10585-14470 -> 11456-18712 tok/s at ctx 8192
  (+8-29%, noisy); Qwen3-4B saw no gain (3059 MiB spare stays at 256) and
  batch 1024 gave no extra over 512 with lower decode (262 vs 305 tok/s).
  `tests/auto_batch.py` 7/7; auto_plan, auto_fit, product_api, smart_text pass.
- External Ollama text engine (issue #70): when `-m` is not a local GGUF file
  and `--text-backend` is `auto` or `ollama`, serve discovers the local Ollama
  server (`--ollama-url`, env `OLLAMA_HOST`, default
  `http://127.0.0.1:11434`), resolves an installed model name, benchmarks it
  once through native `/api/generate` timings with the same workload-aware
  probe prompt, and caches the score under a key with URL, model, Ollama
  version, hardware and workload. Requests to `/v1/completions` and
  `/v1/chat/completions` (JSON and SSE) are proxied to Ollama's
  OpenAI-compatible endpoints with the `model` field rewritten to the resolved
  model. `/v1/system` reports `text_backend: ollama`, `engine_selection.ollama`
  with the score, top-level `ollama` info and speculation off; `nyala engines`
  lists Ollama reachability, version and models. No binaries or downloads are
  added. Measured (qwen2.5:3b, Ollama 0.40.21, RTX 4060): probe ~8.9-10.3k
  tok/s prefill, ~101-115 tok/s decode, score 144-163 across runs; cached
  restart reuses the score and still serves streaming chat. Forced local
  backend with a model name, forced ollama with a local file, and missing
  models fail with clear errors. `tests/ollama_engine.py` 16/16 (skips cleanly
  when Ollama is absent); `tests/smart_text.py` 12/12 and
  `tests/product_api.py` 11/11 still pass.
- Workload-aware text engine probe length (issue #66): the built-in and
  llama.cpp probes now prefill the same prompt sized by workload: ~103 tokens
  for `chat`, ~239 for `even`, ~477 for `long` at context >= 1024 (shortened
  for small contexts). `nyala tune --json` adds `prompt_tokens` and
  `gen_tokens` per engine, and the selection reason, log and `/v1/system`
  show the probe token count. On Qwen3-4B the long probe changed prefill from
  2069 vs 1249 tok/s (69-token probe, built-in +65%) to 3330 vs 3433 tok/s
  (477 tokens, llama +3%), so the built-in engine still wins under the 25%
  switch margin. On Qwen3-0.6B long prompts, built-in prefill ~10-16k vs
  llama.cpp ~9-14k tok/s put the llama weighed score near the 25% margin
  (ratios 1.04-1.38 across runs; llama was chosen when it crossed), so the
  long-workload choice can vary near the margin. `tests/smart_text.py` 12/12.
- Automatic greedy n-gram speculation in serve (issue #65): when `--spec` is
  not given, serve uses n-gram speculation with 8 draft tokens and suffix match
  5 for greedy requests (temperature 0); `--spec 0` disables it and `--spec N`
  sets the draft length (explicit `--spec` keeps the 3-token suffix default
  unless `--spec-min-match` is given). Sampled requests stay on the normal
  path. `GET /v1/system.speculation` (`enabled`, `draft_tokens`, `kind`,
  `automatic`, `min_match`) and the System tab show the setting; the startup
  log says automatic/explicit/off. On Qwen3-0.6B CUDA greedy, copy-heavy text
  got 1.8-5.6x decode with speculation; a fresh story prompt was 0.75-0.77x
  with suffix match 3 (rejected drafts) and 367 tok/s vs 353-355 baseline
  (+3%) with the automatic suffix match 5, while a self-repeating answer was
  729 vs 345 tok/s (2.1x). `tests/spec_decode.py` 19/19 (adds serve auto,
  streaming equality, --spec 0 disable); `tests/product_api.py` 11/11.
- Quality-gated image execution options (issue #64): `nyala tune --tune-image`
  now also benchmarks sd-server execution options at 512x512 4 steps against
  the raw baseline: `--linear-type i8`, step caches (`spectrum` warmup=2,
  `dbcache` threshold=0.15/warmup=2 and threshold=0.5/warmup=1) and their
  combinations. Output PNGs are decoded with Windows WIC and compared by mean
  absolute RGB difference (0..255). `--tune-opt off|all|a,b,...` limits this step.
  The experience entry stores `opt_tuned`, per-option `ms`/`diff`/`error` and
  `opt_failed`. New `--image-opt auto|balanced|quality|speed` (default `auto`)
  picks the fastest successful tuned option with mean diff <= 12/255
  (`speed`: <= 25/255; `quality`: raw baseline). Explicit `--image-linear`,
  `--image-cache-mode` and `--image-cache-option` override the choice. The
  linear type is passed as an sd-server startup flag (a running local server
  restarts when it changes); cache mode/option travel in each job payload. A
  failed optimized option is remembered in `opt_failed`, the request retries
  once with the raw baseline, and later runs skip it. `/v1/system.image_selection`
  adds `opt_level`, `opt_name`, `opt_source`, `linear`, `cache_mode`,
  `cache_option`, `opt_diff`, `opt_ms`, `opt_failed`; the System tab shows an
  Image execution row. Measured (flux2-klein-4b, 1024x1024 4 steps, seed 3):
  raw 7.25 s; linear i8 6.07 s (-16%, mean diff ~10-11/255); spectrum warmup=2
  5.74 s (-21%, diff 10.3); i8+spectrum 4.57 s (-37%, diff 14.2, speed gate only);
  dbcache threshold=0.5,warmup=1 4.63 s (-36%, diff 25.2). At 4 steps the
  default step-cache options reused 0 steps, so warmup options are required.
  `tests/image_opt.py` 9/9.
- Smart image method selection and product surface (issues #60, #61):
  `--image-attn auto` (new default) resolves the image attention kernel from
  the experience store: the tuned best kernel (`nyala tune --tune-image
  [--recipe RECIPE] [--tune-attn a,b,...] [--json]`, 256x256 1-step benchmark of
  working kernels), else a learned kernel, else the `sage2++` default order
  (`sage2++`, `flash`, `sage`, `sage2`, backend default). Kernels that fail on
  this hardware are saved in `failed_attn` and skipped on later runs (explicit
  `--image-attn` is still honored); the current request falls back once to the
  backend default. VAE tiling now uses a learned threshold: default 2.5 MP,
  lowered to just below the failed size when a tiling retry was needed and
  saved per hardware + recipe. `GET /v1/system` adds `image_selection`
  (requested/active kernel, source tuned/learned/default/user/fallback, tuned
  flag, learned tiling threshold, failed kernels, reason); the System tab shows
  text and image selections plus tune commands. New `nyala engines [--json]`
  lists text/image engines, optimization methods and experience entries. On
  the RTX 4060 8 GB with flux2-klein-4b, tuning 3 kernels took about 15 s:
  `sage2++` and `flash` both worked (~0.35-0.73 s per 256x256 1-step image,
  fastest varies by run), `sage3` failed (needs SM120a) and was remembered; a
  next start with the tuned kernel marked failed skipped it and chose the next
  tuned working kernel; a 2048x2048 1-step image completed in 34.0 s with the
  default auto tiling (33.97 s wall). `tests/smart_image.py` 7/7.
- Text probe robustness: both engine probes now take two timed samples and keep
  the better one, and llama.cpp must win by >= 25% (not 10%). Reason: a short
  external GPU disturbance (another app) made a one-shot probe report 3.7 tok/s
  for the built-in engine and 5.8 for llama.cpp; the old logic cached llama.cpp
  for that key and the next serve used it. Two samples and the larger margin
  keep the decision stable and keep chat behavior (llama-server applies its own
  chat template, e.g. Qwen3 thinking) consistent. `nyala tune` re-measures on
  demand.
- Smart text engine selection and recovery (issue #59): `nyala tune -m MODEL
  [--workload auto|chat|long|even] [--json]` benchmarks the built-in engine and
  a managed `llama-server.exe` on the same prompt, scores them with workload
  weights (chat 0.3 prefill/0.7 decode, long 0.8/0.2, even 0.5/0.5, harmonic
  mean of the weighted rates) and saves the winner to
  `models/.cache/nyala_experience.json`. Entries are keyed by hardware, model,
  plan, workload, nyala build and llama-server build, expire after 30 days and
  are capped at 64. `serve --text-backend auto` now selects smartly: cached
  decision reused with no benchmark; first run benchmarks once for models
  <= 4 GiB (`--engine-bench auto|on|off`, `--workload`); llama.cpp must beat the
  built-in engine by >= 25% to be chosen (switch cost, chat-template behavior
  parity and noise margin); built-in
  incompatibility (e.g. LFM2) is remembered so the next start goes straight to
  llama.cpp. llama-server now gets plan-mapped flags (`-ngl 99` full GPU,
  `-ncmoe`, `-ctk/-ctv`, `-fa`, `-b`, `-c`, `-t`, `-np 1 --no-webui`). Runtime
  recovery: a failed llama.cpp request restarts the child and retries once;
  if that fails the built-in engine (when compatible) takes over; repeated
  failures quarantine the engine; the retry returns the recovered response.
  `GET /v1/system` adds `engine_selection` (engine, source
  bench/cache/heuristic/fallback/recovered, scores, fail counters) and
  `experience`. Measured here (RTX 4060 8 GB, Qwen3-0.6B Q4, ctx 1024):
  built-in 4.3-7.9k tok/s prefill / 290-345 decode vs llama.cpp 0.9-2.2k /
  250-366; built-in wins both workloads. Forced llama.cpp + killed child:
  next chat returned 200 via restart (`source=recovered`, `fail_llama=1`).
  Tests: `tests/smart_text.py` 11/11; `auto_plan`, `auto_fit`, `product_api`,
  `fallback` still pass.
- Automatic planning by default (issue #55): without placement flags, `generate`,
  `bench` and `serve` run the fit planner (`--auto`, default on; explicit
  `-ngl`/`--n-cpu-moe`/`--kv-*` flags skip it; `--no-auto` restores old manual
  defaults). Full GPU when it fits; hybrid experts on CPU when not; q8_0 KV (with
  rotation) before q4_0; context 4096 baseline raised to 8192 only when placement,
  KV type and >= 768 MiB spare stay the same; CPU fallback on `--device auto`
  when the GPU budget is too small. New `nyala plan -m MODEL [--json]` shows the
  decisions and reason without loading weights. `GET /v1/system` now includes
  `plan`, `threads`, `batch`. On the 8 GB laptop: Qwen3-0.6B plans 29/29 units,
  f16 KV, ctx 8192 (5318 MiB spare); Qwen3-30B-A3B plans 49/49 + 34/48 experts
  on CPU with no flags (it needed `--fit` before); granite with a 100 MiB cap
  falls back to CPU cleanly. Greedy text matches the equivalent explicit-flag
  run; `tests/auto_plan.py` 9/9, `tests/auto_fit.py` 15/15.
- Built-in web UI (issue #56): `nyala serve` serves one self-contained page at
  `GET /` (also `/ui`, `/index.html`) with streaming chat, image generation and
  reference edits (async jobs, cancel, download), and system/plan/model status.
  No external assets, works offline. New `GET /v1/models/local` (local GGUF list,
  image recipe readiness, pull catalog). Fixed `models --json` emitting invalid
  JSON (`files` value was unquoted). Text model short names for `nyala pull`:
  `qwen3-0.6b`, `gemma3-1b`, `qwen3-4b`, `qwen3-30b-a3b`, `gpt-oss-20b`,
  `lfm2-350m`. Checked in desktop Chromium: chat streamed a reply, a 512x512
  4-step image generated in 4.6 s and rendered in the Image tab, System tab
  showed the plan and models. `tests/product_api.py` 11/11.
- Automatic llama.cpp fallback for text in `serve` (issue #57): when the built-in
  engine cannot load the model (e.g. unsupported architecture), `serve` starts a
  managed `llama-server.exe` subprocess and proxies `/v1/completions` and
  `/v1/chat/completions` (JSON and SSE streaming) to it. Image routes, UI,
  `/v1/models/local` and `/v1/system` stay Nyala's (`text_backend: llama.cpp`,
  `fallback_reason`). Flags: `--text-backend auto|nyala|llama`, `--llama-server
  PATH`, env `NYALA_LLAMA_SERVER`, default `runtime/llama/llama-server.exe`;
  child log at `models/.cache/llama-server.log`; killed on exit via Job Object.
  LFM2-350M Q4_K_M (arch `lfm2`, unsupported by the built-in engine) served and
  streamed through the fallback on the RTX 4060; greedy stream equals non-stream.
  `tests/fallback.py` 13/13.
- MoE comparison on 8 GB (hybrid CPU experts): nyala `--fit` picks the same
  split as hand-tuned llama-bench flags for gpt-oss-20b (13/24 layers on CPU:
  nyala 235.9 pp / 23.4 tg vs llama 283.6 / 20.3 tok/s) and Qwen3-30B-A3B
  (34/48 layers: nyala 113.4 / 26.1 vs llama 146.6 / 21.4). Nyala decode is
  faster; prefill remains 17-23% slower (op-offload/CPU expert GEMM gap, open).
- Text batch sweep: Qwen3-4B 2048-token prompt prefill 3109 tok/s at `-b 256`,
  3186 at 512, 3384 at 1024 (+8.8%), decode flat (71.4 -> 70.5); default kept
  at 256 (small gain, higher compute memory, SWA ring assumes 256).
- Image speed and high-resolution accessibility: `--image-attn` (default
  `sage2++`; `auto` = sd.cpp default) with automatic one-time fallback to the
  backend default if a kernel is unsupported, and automatic VAE tiling for
  images above 2.5 megapixels (per-request `"vae_tiling": true|false`
  override; retry with tiling if a decode/allocation fails). Measured on 8 GB:
  1024x1024 warm wall 6.57 s vs 7.23 s sd-server default (-9%), 1536x1536
  16.4 s vs 19.8 s (-17%), 2048x2048 now completes (46.2 s, 6.1 GB peak;
  fails at VAE decode without tiling). `--image-attn sage3` on sm_89 logs a
  warning and succeeds via fallback. Tests: `tests/image_api.py` 12/12 pass.
- Hardware default: CPU threads auto-detect physical cores at startup when `-t`
  is omitted (i7-13620H: 10 cores). CPU Qwen3-0.6B Q4: decode 86.0/78.7 vs
  80.9/75.8 tok/s at the old `-t 6`, prefill 755/698 vs 686/637; the sweep
  picked 10 (85.0) over 12 (81.2) and 6 (79.0).
- Verified `nyala pull` with real downloads: direct URL (19 MB TinyLlama) and
  `hf://ggml-org/tiny-llamas:q4_0` (tree listing + quant match + download).
- Image API latency: job polling drops from 200 ms to 20 ms for the first 3 s
  (then 100 ms) and readiness polling from 150 ms to 40 ms. Same-GPU benchmark
  (`bench/image_compete.py`, 3 reps): nyala API 512x512 wall 2.33 -> 1.96 s and
  1024x1024 7.62 -> 7.14 s, matching direct sd-server (2.02 / 7.19 s); edit
  4.15 -> 3.48 s (direct 3.55 s). Cold CLI ~= sd-cli within noise. Peak VRAM
  5.27 / 6.55 GB vs 5.18 / 6.46 GB direct.
- Cross-modal memory management: `--image-idle-ttl SEC` (default 300) unloads
  image weights from VRAM/RAM after idle time; measured 5642 -> 1356 MiB after
  an 8 s TTL, reload ~2 s. Qwen3-4B CUDA + image gen works in one server on
  8 GB (1024x1024 8.2 s; 512x512 5.3 s with 3 GB used by text).
- Server responsiveness: every connection runs on a worker thread; text
  requests serialize on one engine lock. During a 1.66 s text generation
  `/health`, `/v1/models`, `/v1/system` answered in 15-18 ms;
  `tests/serve_concurrent.py` (2/2 pass), `serve_prefix.py cuda` PASS.
- Image request sampling overrides: `sampler`, `scheduler`, `flow_shift`,
  `distilled_guidance`, `clip_skip`. z-image-turbo recipe steps set to 9 and
  its VAE URL fixed to a public Comfy-Org file (still not downloaded/tested).
- Concurrent text + image serving: image and job routes in `serve` run on
  worker threads; lazy sd-server startup is serialized, and sd-server queues
  concurrent image jobs. A chat request answered in 0.15 s while a 768x768
  6-step image job was generating (5.8 s wall) on the same server.
  `tests/image_api.py` now has 12 checks (adds async timing and overlap).
- Image platform (text + image from one binary and API): `src/image.cpp` runs
  stable-diffusion.cpp `sd-server.exe` (MIT, separate managed subprocess) with
  lazy startup, job-object cleanup, HTTP job polling and recipes. Unified
  endpoints `POST /v1/images/generations`, `POST /v1/images/edits` (reference
  edit via `image`; inpaint via `mask`), `GET /v1/jobs/{id}`,
  `POST /v1/jobs/{id}/cancel`, `GET /v1/system`; `/v1/models` lists text and
  installed image recipes. New CLI: `nyala image` (txt2img, edit, inpaint),
  `nyala pull <recipe|hf://user/repo:QUANT|URL>` (resumable curl downloads),
  `nyala models`. Recipes: `flux2-klein-4b` (Apache-2.0, 4 steps CFG 1.0) and
  `z-image-turbo`. Measured on RTX 4060 Laptop 8 GB: FLUX.2 klein 4B Q4_0
  1024x1024 4 steps in 9.37 s generate / 10.0 s wall cold; 512x512 warm
  generation 2.2 s via API, warm reference edit 3.7 s, 1024x1024 edit 17.1 s.
  `tests/image_api.py` covers text + image + edit + async jobs + errors. Docs:
  `docs/IMAGE.md`.
- Backend-side greedy argmax: the decode graph has an `ggml_argmax` node and
  the GPU path reads back one `int32` instead of the full vocabulary logits row
  (0.6-0.8 MB per token for 151k-202k vocabularies). The verify graph does the
  same per row. Greedy CUDA decode on Qwen3-0.6B Q4 (ctx 4096, pp256/tg64):
  333 -> 360-373 tok/s vs llama-bench 339 at the same depth (llama-bench
  `tg64 -d 256`) and Ollama 286; repeated-code speculative bench (n=96,
  `--spec 8`): 390 -> 2506 tok/s (6.4x). Draft-model proposals and sync
  evals also use the argmax path. CPU keeps the existing logits path.
- Speculation gating: after two full verify rejects in a row, n-gram drafting
  pauses for 32 tokens (CLI and `serve`), so prose does not pay repeated
  failed-verify cost. The draft-model path is not gated (Qwen3-4B target +
  Qwen3-0.6B Q8 draft on prose: 77.9 -> 100.4 tok/s, 1.29x).
- `bench/compete.py`: competitive harness for nyala, llama.cpp (llama-bench,
  prefill from depth 0 and decode at `-d 256`) and Ollama 0.40 (HTTP API,
  unique prompt each run to defeat its prompt cache) on the same GGUF weights.
  First clean run (`20261227_203944_compete`): CUDA decode 1.00x/1.03x of
  llama.cpp and 1.38x/1.19x of Ollama (qwen3-0.6b / gemma3-1b); CUDA prefill
  0.89x/0.95x of llama.cpp and 0.82x/2.06x of Ollama; CPU decode 0.93-0.96x of
  llama.cpp.
  KV memory at speed: Qwen3-4B CUDA ctx 8192 after 4096-token prefill: q8_0 KV
  with rotation 612 MiB / 69.6 tok/s decode vs f16 1152 MiB / 65.1 tok/s;
  `--fit -c 0` grows context to 29696 on the 8 GB card (Ollama default 4096).
- Generic feature-flag layer builder (`build_layer_generic`): dense and
  softmax-routed MoE architectures share one layer path driven by `HParams`
  flags (`f_attn_norm`, `f_qk_norm`, `f_qk_norm_full`, `f_geglu`,
  `f_post_attn_norm`, `f_post_ffn_norm`, `attn_logit_softcap`,
  `final_logit_softcap`) instead of one builder per architecture. `gpt-oss`
  keeps its own builder. `is_swa`/`has_swa` no longer list architectures.
  Existing models stay bit-identical on CPU (verify.py: `KLD 0`).
- `gemma2` architecture: embedding scale, GeGLU, sandwich norms, attention
  logit softcap 50, final logit softcap 30, sliding-window pattern 2 (even
  layers local), tied output, RoPE NEOX. `olmo2` architecture: no pre-attention
  or pre-FFN norm, RMS norm over the full Q/K projections, post-attention and
  post-FFW norms, SwiGLU, RoPE NEOX, optional sliding window. Both use only a
  model.cpp descriptor block (no new layer code). Verify: gemma2-2b Q4_K_M and
  olmo2-1b Q4_K_M PASS on CPU and CUDA (CPU logits bit-identical, `KLD 0`;
  CUDA `KLD <= 0.000005`, greedy text exact). Fit planner now takes the
  default sliding-window pattern from the architecture.
- `--op-offload auto|on|off` (also `NYALA_OP_OFFLOAD=1|0`): lets the ggml
  scheduler copy CPU expert weights to the GPU for large-batch ops (the
  llama.cpp hybrid prefill mechanism). `auto` (default) runs a load-time
  autotune probe on a real prefill batch (`min(256, -b, -c)` tokens, warm-up
  plus two timed runs, faster kept) and picks on only if it is at least 3%
  faster than off. Measured (CUDA, -t 6):
  gpt-oss-20b MXFP4 `--fit -c 512` prefill 99.3 -> 243.5 tok/s (2.45x),
  decode 36.2/36.8; with `--fit -c 0` (ctx 12032): 239.5/35.1. Granite 3.1-3B
  `--cpu-moe`: 241 -> 791 tok/s prefill, decode 63.9 -> 71.0. Qwen3-0.6B
  `-ngl 14`: 844 -> 4125 tok/s prefill. Qwen3-30B-A3B `--fit`: 125 -> 115
  tok/s (upload of 11.4 GB is not amortized), auto picks off. `gpt_oss.py`
  passes with op-offload on.
- `gpt-oss` architecture (GPT-OSS-20B MXFP4, 12.1 GB `ggml-org` GGUF; also
  read as `gptoss`): attention sinks, alternating sliding-window 128 / full
  attention, YaRN RoPE, Q/K/V/O biases, post-attention norm, MXFP4 MoE 32
  experts top-4 with per-expert biases (`ggml_add_id`), top-4 softmax,
  `ggml_swiglu_oai(1.702, 7.0)`. `tests/gpt_oss.py --long` PASS: CUDA greedy
  text exact vs llama-completion (-ncmoe 13) for a short and a 345-token
  prompt. `--fit -c 0`: 13/24 CPU expert layers, ctx 12032, 20.9B params on
  the 8 GB card; bench pp256/tg64 nyala 92.5/33.6 vs llama 274.4/36.8
  (prefill gap in batched CPU expert matmuls is open).
- Sliding-window ring KV cache for local layers (Gemma 3, GPT-OSS): each layer
  has its own row count; local layers use `R = min(n_ctx_pad, pad(swa_window +
  max(n_batch,128) - 1, 256))` rows, row = `pos % R`, window mask maps ring row
  to its latest position. Cuts local-layer KV and attention at long context:
  Gemma3-4B ctx 8192 KV 305 MiB vs 1067 MiB (3.5x), decode at depth 4096
  72.8 tok/s = 1.00x llama; `--fit -c 0` on Gemma3-4B reaches ctx 131072 on
  the 8 GB card (2705 MiB KV). Fit planner and `-c 0` auto context account
  for the ring. `verify.py` adds an ~870-token Gemma3-1B ring-wrap prompt:
  PASS 12 PASS / 12 INFO / 0 FAIL (stamp `20261227_172834`, CPU bit-identical).
- `tests/ref_logits.cpp` (logit reference) now feeds the prompt in batches of
  64 instead of one batch, so prompts longer than one batch work.
- Fix: `bench` no longer stops at EOS; it always generates all `-n` tokens
  (Gemma 3 previously measured a single decode step).
- Fix: `--fit -c 0` context growth double-counted `ngl-1` in the KV size for
  non-SWA models (wrong printed `est gpu_kv`; growth now uses per-layer KV).
- `gemma3` architecture (Gemma-3-1B-It Q4_K_M, Gemma-3-4B-It Q4_K_M):
  QK-norm, GeGLU, four norms per layer, sliding-window mask on 5 of 6 layers
  with per-layer RoPE base and optional linear RoPE scaling on global layers,
  embedding scale sqrt(n_embd). `tests/verify.py` now includes gemma3-1b
  (PASS: 11 PASS / 11 INFO / 0 FAIL, stamp `20261227_162616`; CPU logits
  bit-identical, CUDA KLD 0.000004/0.000011, text exact). Gemma3-4B greedy text
  equals llama-completion on CPU and CUDA. Bench pp256/tg64 (single run):
  Gemma3-1B CPU 165.7/47.4 vs llama.cpp 187.4/34.5; CUDA 11843/201.3 vs
  10350/200.4. Gemma3-4B CPU 101.7/15.4 vs 56.5/11.8; CUDA --fit 3970/77.1 vs
  4142/77.8. SWA layers keep a full KV cache (mask-only window).
- Fix: KV cache buffer packing now uses `ggml_backend_buft_get_alloc_size`.
  CUDA quantized buffers reserve a guard row per tensor, so quantized KV (q8_0
  with rotation) could overflow and hit an assert on CUDA for some shapes
  (found with Gemma3 head_dim 256); q8_0 KV + CUDA now works.
- Hybrid speculative drafter for `--spec-model`: the n-gram drafter is tried
  first (free) and the draft model runs only when no n-gram match exists; after
  n-gram steps the draft engine catches up on committed tokens in one batch.
  Draft-length adaptation: K starts at 2, grows after two full-accept steps,
  shrinks after a full reject, capped by `--spec N`. Measured CUDA, Qwen3-4B
  target, bench -n 96: repeated code with Qwen3-0.6B Q4 draft and `--spec 8`:
  76.5 -> 583 tok/s (was 127 draft-only); prose with `--spec 6`: Q8 draft
  94.5-95.2 tok/s (fixed K=6: 77.5), Q4 draft 96.4-96.9 (fixed K=6: 79.8).
  `[spec]` log adds `ngram_drafts`, `draft_drafts`, `draft_k`.
- Fix: free the cached CPU graph plan whenever its graph is freed (the plan
  cache from the CPU parity change could be reused after a decode/verify graph
  switch on CPU, which crashed speculative runs; found by `tests/spec_decode.py`).
- CPU decode parity work (issue #35): drop the F32->F16 cast before `set_rows`
  (the kernel converts inside; decode graph 1013 -> 957 nodes on Qwen3-0.6B) and
  cache the CPU graph plan (`ggml_backend_graph_plan_create/compute`; about
  +1.5-2% CPU decode, `NYALA_CPU_PLAN=0` disables). The reported 0.82-0.94x CPU
  decode gap was mostly a depth mismatch: llama-bench `tg64` runs at empty
  cache, while nyala `bench --bench-tokens 256` decodes at depth 256. At the
  same depth (`tg64 -d 256`: 77.0 tok/s) nyala decodes 74.4-77.3 tok/s
  (0.96-1.00x). CPU decode drops about 1.9 ms per 256 cached tokens in both
  engines. `NYALA_DEBUG=1` now prints weight/repack byte counts.
  `tests/verify.py` PASS (stamp `20261227_160136`).
- Draft-model speculative decoding for greedy CLI runs (`--spec N --spec-model
  PATH`, `generate` and `bench`): a second small model with the same vocabulary
  proposes K tokens greedily, the target verifies them with the existing batch
  graph, the draft engine rewinds on rejection and evaluates the last accepted
  draft when all are accepted. Vocabulary mismatch is rejected with a clear
  error. Measured CUDA Qwen3-4B target + Qwen3-0.6B draft on prose: 76.5 ->
  99.0 tok/s (1.29x, 0.567 acceptance) with the Q8 draft at K=2; repeated code:
  76.5 -> 127.0 tok/s (1.66x, 0.516 acceptance, exact text). CPU gain is small
  (K=3: 16.6 -> 18.5 tok/s). `tests/spec_decode.py` covers text equality,
  speedup and vocabulary rejection. Also validated Qwen3-4B-Instruct-2507
  Q4_K_M on the 8 GB card: full GPU with `--fit`, 3533 tok/s CUDA prefill vs
  llama-bench 2657 (1.33x), decode 76.5 vs 78.4 (0.98x).
- New architectures: `llama` (Llama-3.2-1B-Instruct; RMSNorm, GQA, RoPE NORM
  with per-layer copies of `rope_freqs.weight`, optional attention/output/FFN
  biases, tied or untied output), `qwen2` (Qwen2-0.5B-Instruct; q/k/v attention
  biases, optional output bias, RoPE NEOX, tied or untied output) and `qwen3moe`
  (Qwen3-30B-A3B-Instruct-2507; Qwen3 attention with QK-norm + MoE FFN, 128
  experts top-8, no shared expert, untied head). Both new dense models match
  llama.cpp: CPU logits bit-identical, CUDA greedy text exact, KLD <= 0.000063
  for Llama and 0 for Qwen2. qwen3moe runs a 30.5 B param model on the 8 GB
  laptop GPU via `--fit` (49/49 units, 34/48 expert layers on CPU, 5933 MiB
  GPU weights) at 122 tok/s prefill / 30.7 tok/s decode vs 57.9 / 16.7 pure CPU
  and 113.4 / 25.5 for llama-bench with all experts on CPU. Tests updated
  (`tests/verify.py` 6 models, `tests/auto_fit.py` llama/qwen2/qwen3moe plans,
  `bench/run_bench.py` suite).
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
