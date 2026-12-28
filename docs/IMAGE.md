# Image generation and editing

Nyala serves text and image models from one binary, one model store and one
HTTP API. Text inference runs in Nyala's own ggml engine. Image inference is
delegated to [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)
(MIT), which Nyala starts and stops as a managed local subprocess
(`sd-server.exe`). No stable-diffusion.cpp code is linked into Nyala. See
[ATTRIBUTION.md](ATTRIBUTION.md).

## Setup

1. Put the stable-diffusion.cpp Windows CUDA runtime in `runtime/sd/`:

   ```bash
   mkdir -p runtime/sd
   curl -L -o runtime/sd/sd-cuda.zip \
     https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1352-400a530/sd-master-400a530-bin-win-cuda12-x64.zip
   python -c "import zipfile; zipfile.ZipFile('runtime/sd/sd-cuda.zip').extractall('runtime/sd')"
   ```

   The CUDA runtime DLLs (`cudart64_12.dll`, `cublas64_12.dll`,
   `cublasLt64_12.dll`) must be in `runtime/sd/` as well. Nyala's existing
   `runtime/ggml/` copies work (hard link or copy them). `runtime/` is
   gitignored; none of this is committed.

2. Download an image model. Recipes place files under `models/sd/` in the
   categories that stable-diffusion.cpp expects:

   ```bash
   bash scripts/nyala.sh pull flux2-klein-4b   # ~5 GiB, Apache-2.0 weights
   bash scripts/nyala.sh models                # shows text models and image recipes
   ```

   `flux2-klein-4b` = `diffusion_models/flux-2-klein-4b-Q4_0.gguf` (2.29 GiB),
   `text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (2.33 GiB) and
   `vae/flux2-vae.safetensors` (0.31 GiB). `z-image-turbo` is defined as a
   second recipe (8 steps, CFG 1.0) and uses the same text encoder and layout.

   Generic downloads work too:

   ```bash
   bash scripts/nyala.sh pull hf://unsloth/Qwen3-4B-GGUF:Q4_K_M
   bash scripts/nyala.sh pull hf://unsloth/Qwen3-4B-GGUF/Qwen3-4B-Q4_K_M.gguf
   bash scripts/nyala.sh pull https://example.com/model.gguf
   ```

## CLI

```bash
# text to image (1024x1024 by default for flux2-klein-4b, 4 steps)
bash scripts/nyala.sh image --recipe flux2-klein-4b \
    -p "a watercolor painting of a lighthouse on a cliff at sunrise" \
    --seed 7 -o lighthouse.png

# reference edit (FLUX.2 klein): keep the picture, change what the prompt says
bash scripts/nyala.sh image --recipe flux2-klein-4b \
    -p "make it a night scene with a full moon and glowing lighthouse beam" \
    --image lighthouse.png -o lighthouse-night.png

# inpainting (mask = white edits, black keeps)
bash scripts/nyala.sh image --recipe flux2-klein-4b -p "a red boat" \
    --image scene.png --mask mask.png --strength 0.75 -o inpainted.png
```

Options: `--width`, `--height`, `--steps`, `--cfg-scale`, `--negative`,
`--seed`, `--image`, `--mask`, `--strength`, `-o/--output`, `--models-dir`
(default `models`), `--sd-dir` (default `runtime/sd`), `--image-attn TYPE`
(default `auto`: tuned/learned kernel or `sage2++`; also `flash`, `sage`,
`sage1`, `sage2`, `sage2++`, `sage3`, `int8`, `sol`, `spark`, `off`),
`--vae-tiling auto|on|off` (default `auto`: on above 2.5 megapixels or the
learned threshold), `--image-opt auto|balanced|quality|speed` (default `auto`:
tuned quality-gated execution option, see below), and explicit overrides
`--image-linear raw|i8`, `--image-cache-mode MODE`, `--image-cache-option STR`.

Attention kernels: Nyala passes `--attn-type <TYPE>` to sd-server. SageAttention
modes only change the diffusion transformer; unsupported layers use flash
attention. On an 8 GB RTX 4060 Laptop (sm_89), `sage2++` samples a 1024x1024
4-step image in 4.42 s vs 4.89 s for the backend default (`auto` = flash), with
a mean absolute pixel difference of 2.5/255 from the flash output (same
composition, slightly different fur/texture detail). `sage3` needs SM120a
kernels and is not available here.

Automatic choice: the default `--image-attn auto` uses the experience store
(`models/.cache/nyala_experience.json`) keyed by hardware, recipe and sd-server
build. `nyala tune --tune-image [--recipe RECIPE] [--tune-attn a,b,...]`
benchmarks attention kernels on a 256x256, 1-step image after a warm-up, saves
the fastest working kernel and the kernels that failed on this hardware. Later
runs use the tuned kernel, skip kernels marked failed, and fall back to the
`sage2++`, `flash`, `sage`, `sage2`, backend-default order when no tuned
result exists. An explicit `--image-attn TYPE` always overrides the stored
choice. If the active kernel fails to load or run, Nyala logs a warning,
records the failure, restarts sd-server with the backend default attention and
retries the request once. The same fallback applies when a VAE decode or
allocation fails: the request is retried with VAE tiling enabled.

Execution options: sd-server can speed up sampling with `--linear-type i8`
(linear layers in int8, startup flag) and with step caches selected per request
(`cache_mode`: `spectrum`, `dbcache`, `cache-dit`, `taylorseer`, `easycache`,
`ucache`; `cache_option` e.g. `warmup=2` or `threshold=0.15,warmup=2`). These
change pixels, so Nyala measures both time and quality: `nyala tune --tune-image`
runs the raw baseline and each requested option at 512x512, 4 steps, seed 7,
decodes the PNG with Windows WIC and computes the mean absolute RGB difference
against the baseline (0..255). `--tune-opt off` skips this step;
`--tune-opt linear_i8,spectrum` limits it; default candidates are `baseline`,
`linear_i8`, `spectrum` (warmup=2), `dbcache` (threshold=0.15,warmup=2),
`dbcache_fast` (threshold=0.5,warmup=1), `linear_i8+spectrum`,
`linear_i8+dbcache`, `linear_i8+dbcache_fast`. Results go in the image
experience entry (`opt_tuned`, `opts`, `opt_failed`).

At runtime `--image-opt auto` (same as `balanced`) picks the fastest successful
tuned option whose mean pixel diff is <= 12/255, otherwise the raw baseline.
`--image-opt quality` always uses the raw baseline, and `speed` widens the gate
to 25/255. An optimized option that fails at runtime (for example an unsupported
cache mode or a startup failure) is added to `opt_failed`, the request is
retried once with the raw baseline, and the same option is skipped on later
runs. Switching `--linear-type` restarts a running local sd-server; step-cache
settings travel in each request. Explicit `--image-linear`,
`--image-cache-mode` and `--image-cache-option` flags bypass the gate and are
reported with source `user`. With an external `NYALA_SD_URL` server, cache
settings are still sent per request, but the linear type cannot be changed
because Nyala did not start that server.

Measured on flux2-klein-4b, 1024x1024, 4 steps, seed 3, sage2++ (RTX 4060
Laptop 8 GB): raw baseline 7.25 s; `--linear-type i8` 6.07 s (-16%, mean diff
vs raw ~10-11/255); `spectrum` warmup=2 5.74 s (-21%, diff 10.3/255);
`linear_i8+spectrum` 4.57 s (-37%, diff 14.2/255, inside the speed gate but not
the balanced gate); `dbcache` threshold=0.5,warmup=1 4.63 s (-36%, diff
25.2/255, only inside the speed gate). At 512x512 4 steps during tune,
`spectrum` warmup=2 took 1.68-1.71 s vs baseline 1.94-2.10 s (diff 9.1-9.2) and
`linear_i8` 1.70-1.81 s (diff 8.4-8.6). Negative findings: step caches with
default options skipped 0/4 steps at 4 steps, including EasyCache even at
threshold 1.0; cache-dit and taylorseer defaults reused nothing; `ucache` is
unsupported for DiT; a cache needs `warmup=2` (or warmup=1 with a higher
threshold) to reuse a step in a 4-step generation. Quality change is real
(PSNR roughly 20-24 dB vs raw for the individual options), so use
`--image-opt quality` when the exact raw pixels are needed.

VAE tiling: automatic for images above 2.5 megapixels (e.g. 1600x1600 and
larger). When a request below that threshold needed a tiling retry, Nyala
lowers the learned threshold to just below that image size for the same
hardware + recipe, so later requests of that size tile directly. It trades
~20% decode time for ~1-3 GB less peak VRAM. 2048x2048 (which fails at VAE
decode without tiling on 8 GB) completes with tiling: 46.2 s generate (4
steps), 6.1 GB peak VRAM; 1 step took 34.0 s wall. Override per request with
`"vae_tiling": true|false` in the HTTP body.

## Unified HTTP API

`GET /` serves the built-in web UI (Image tab: prompt, model, size, steps,
seed, optional reference image, async job status, cancel and download).

Start the normal server with a text model:

```bash
bash scripts/nyala.sh --device cuda -c 4096 serve \
    -m models/qwen3-0.6b/Qwen3-0.6B-Q4_K_M.gguf --port 8080
```

The image backend starts lazily on the first image request (about 1 s, listening
on a free localhost port). It stops when Nyala exits (Windows job object).
If `NYALA_SD_URL` is set, Nyala uses that already running sd-server instead.

### `GET /v1/models`

Lists the text model and every image recipe whose files are present, e.g.

```json
{"object":"list","data":[
  {"id":"Qwen3-0.6B-Q4_K_M.gguf","object":"model","owned_by":"nyala","modalities":["text"]},
  {"id":"flux2-klein-4b","object":"model","owned_by":"nyala","modalities":["text","image"],"kind":"image","name":"FLUX.2 klein 4B","default_steps":4,"default_size":"1024x1024"}
]}
```

### `GET /v1/system`

Reports version, text model, device, context, models directory and image
backend state (running, URL, installed recipes).

### `POST /v1/images/generations`

OpenAI-style body:

```json
{
  "prompt": "a small ceramic teapot on a wooden table, studio photo",
  "model": "flux2-klein-4b",
  "size": "512x512",
  "n": 1,
  "seed": 5,
  "steps": 4,
  "cfg_scale": 1.0,
  "negative_prompt": "",
  "output_format": "png"
}
```

* `size` (`WxH`) or `width` + `height`; recipe defaults apply when omitted.
* `model` is optional; an unknown id returns 400. OpenAI names like `dall-e-3`
  and `gpt-image-1` are accepted and mapped to the default image recipe.
* `n` is 1..4 (`batch_count` also accepted).
* Optional sampling overrides, passed to the image backend: `sampler`
  (`sample_method` / `sampling_method`), `scheduler`, `flow_shift`,
  `distilled_guidance`, `clip_skip`. Recipe defaults apply when omitted.
* `output_format` (`png`, `jpeg`, `webp`) and `negative_prompt` are supported.
* `async: true` (or `background: true`) returns `202` at once:

  ```json
  {"id":"job_...","object":"image.generation.job","status":"queued",
   "status_url":"/v1/jobs/job_...","cancel_url":"/v1/jobs/job_.../cancel","created":...,"model":"flux2-klein-4b"}
  ```

  Sync requests wait for the job and return
  `{"created":...,"output_format":"png","model":"flux2-klein-4b","seconds":2.2,"data":[{"b64_json":"..."}]}`.

### `POST /v1/images/edits`

Same fields, plus an input image as base64, data URL or a local file path in
`image` (or `images[0]`):

* **Reference edit** (no mask): the image is sent as `ref_images`; FLUX.2 klein
  follows the prompt while keeping the subject (e.g. "turn the teapot into
  bright red porcelain").
* **Inpaint** (`mask` present): the image is `init_image`, the mask is
  `mask_image`, and `strength` defaults to 0.75 (white edits, black keeps).

### Jobs

* `GET /v1/jobs/{id}` returns the sd-server job JSON: `status`
  (`queued|generating|completed|failed|cancelled`), `progress`, `result.images[]`
  (`b64_json`), `error`, and timing (`created`, `started`, `completed` in ms).
* `POST /v1/jobs/{id}/cancel` cancels a queued job or requests interruption of a
  running one.

## Model store and memory

* Image files live in `models/sd/{diffusion_models,text_encoders,vae,outputs}`.
* `nyala pull <recipe>` verifies file sizes and resumes partial downloads via
  `curl -C -` (`.part` files).
* The text model stays resident in VRAM. sd-server loads image components on
  demand and adapts to the free VRAM that is left (it offloads some weights to
  RAM when needed).
* Low-VRAM CPU offload (`--image-low-vram auto|on|off`, default `auto`):
  sd-server starts with `--offload-to-cpu --backend clip=cpu,vae=cpu` (weights
  in RAM, text encoder and VAE on CPU) when `on`, when a previous retry was
  learned for this recipe/hardware, or in `auto` when recipe weights + 1 GiB
  overhead exceed the GPU's total VRAM. On a memory error the request retries
  with VAE tiling, then CPU weight offload, then the raw baseline; a
  successful offload retry in `auto` mode is saved as `low_vram: true` in the
  image experience store. On the 8 GB RTX 4060, 256x256 2 steps:
  flux2-klein-4b took 3.46 s normally vs 11.45 s with offload (about 3.3x
  slower), so offload is kept for small cards, explicit `on`, or recovery.
  `--image-max-vram VALUE` passes `--max-vram VALUE` to sd-server (GiB or
  assignments such as `6` or `cuda0=6`); sd-server then limits its own device
  budget, and a cap that is too small triggers the retry sequence above.
  `/v1/system` `image_selection` reports `offload` (`off` or `cpu`) and
  `offload_reason`.
* `serve --image-idle-ttl SEC` (default 300, `<=0` never) passes
  `--weight-residency-ttl` to sd-server: after SEC idle seconds the image
  weights leave VRAM and RAM, so the text model can use that memory. The next
  image request reloads them. Measured with a resident Qwen3-0.6B (1.36 GB on
  GPU): 512x512 generation used 5.64 GB total VRAM; 10 s after an 8 s TTL, VRAM
  returned to 1.36 GB; the next generation worked and took ~2 s more (4.1 s vs
  2.1 s warm) for the reload.
* Both share one API and one process lifetime. Every connection runs on a
  worker thread: text requests serialize on one engine lock, while health,
  model listing, system info and image routes answer immediately even during a
  long text generation. The image server queues concurrent image jobs.
* Cross-modal test on 8 GB: Qwen3-4B Q4 on CUDA (3.04 GB VRAM) plus image
  generation in one `nyala serve` worked without errors. 1024x1024 took 8.2 s
  (8.1 s generate, 5.1 GB total VRAM); 512x512 took 5.3 s (4.6 s generate)
  because sd-server had less free VRAM and moved more weights through RAM.
* High resolution with a resident text model: 1600x1600 auto-tiled generation
  through `serve` with Qwen3-0.6B (1.36 GB) resident took 23.4 s and peaked
  below 8 GB. 1536x1536 needs ~7.2 GB with sage2++ when the GPU is otherwise
  free; with a 3 GB text model use `"vae_tiling": true` to lower peak VRAM.

## Measured on the RTX 4060 Laptop (8 GB), Dec 27 2026

| Work | Settings | Time |
| --- | --- | --- |
| `nyala image` cold (starts sd-server) | FLUX.2 klein 4B Q4_0, 512x512, 4 steps | 4.7 s generate (direct API probe) |
| `nyala image` cold | FLUX.2 klein 4B Q4_0, 1024x1024, 4 steps | 9.37 s generate, 10.02 s wall |
| `nyala image` reference edit | 1024x1024, 4 steps | 17.08 s generate, 17.86 s wall |
| `POST /v1/images/generations` (first, loads model) | 512x512, 4 steps | 4.9 s |
| `POST /v1/images/generations` (warm) | 512x512, 4 steps | 2.2 s |
| `POST /v1/images/edits` (warm reference edit) | 512x512 | 3.7 s |
| `POST /v1/images/edits` with `mask` (inpaint) | 512x512, strength 0.75 | 2.3 s |
| text chat while a 768x768 image generates (6 steps) | mixed in one server | chat 0.15 s; image 5.8 s; true overlap |
| `tests/image_api.py` | 12 checks (text + image + edit + jobs + concurrency + errors) | 12/12 pass |
| `tests/serve_concurrent.py` | control endpoints + queued text requests | 2/2 pass |
| `tests/serve_prefix.py cuda` | text prefix cache after the threaded serve change | PASS |

Fair same-GPU benchmark (`bench/image_compete.py`, 3 reps, medians, FLUX.2 klein
4B Q4_0, 4 steps, text model idle on CPU so the GPU is free for image work):

| Path | 512x512 wall | 1024x1024 wall | 1536x1536 wall | Edit 512 wall | Peak VRAM (512 / 1024) |
| --- | --- | --- | --- | --- | --- |
| nyala API (default sage2++) | 1.88 s | 6.57 s | 16.41 s | 3.39 s | 5.28 / 6.56 GB |
| sd-server direct (default auto/flash) | 2.02 s | 7.23 s | - | 3.53 s | 5.19 / 6.47 GB |
| sd-server direct `--attn-type sage2++` | 1.95 s | 6.65 s | 16.42 s | - | 5.19 / 6.47 GB |
| sd-server direct, model per request | 2.08 s | - | - | - | - |
| nyala image CLI (cold, 2 reps) | 5.66 s | - | - | - | 5.19 GB |
| sd-cli one-shot (cold, 2 reps) | 5.94 s | - | - | - | 4.67 GB |
| sd-cli one-shot `--attn-type sage2++` | 5.79 s | - | - | - | 4.67 GB |

Second run of the same harness after attention and tiling changes (previous
run: nyala 1.96 / 7.14 / 3.48 s, direct 2.02 / 7.19 / 3.55 s, ant=auto).
Nyala now uses sage2++ by default, which lowers 1024x1024 wall time by 0.07 s
against direct sd-server with the same kernel (6.57 vs 6.65 s; the rest of the
9% gain over default sd-server comes from the faster attention kernel). Direct
measurement polling in the harness is 100 ms, Nyala polls at 20 ms for the
first 3 s, so a small latency advantage remains. 1536x1536 wall time drops
from 19.8 s (auto) to 16.4 s with sage2++ (17% faster). Peak VRAM shows the
same ~90 MiB accounting difference (Nyala adds a text model on CPU/API buffers
in the same process) seen before; it is small and not a leak (VRAM returns to
baseline after the server exits or after `--image-idle-ttl`).

Attention kernel probe at 1024x1024 (warm sample stage, 4 steps): auto/flash
4.89 s, sage 4.39 s, sage2 4.47 s, sage2++ 4.42 s, int8 4.47 s (image mean
abs diff 13.6/255), spark 4.96 s, off 10.62 s, sage3 unsupported on sm_89.
The first run before the poll-loop change gave nyala API 2.33 s (512) and
7.62 s (1024); polling every 200 ms added 0.37-0.48 s per request. Run-to-run
noise on this laptop is about +-0.5 s for cold CLI runs. ComfyUI and other
image engines were not measured (not installed); sd.cpp CLI/server is the
reference engine.

Quality spot checks: the watercolor lighthouse and the studio teapot keep
coherent composition and text-prompt fidelity at 4 steps. The reference edit
changed the teapot to red porcelain and the lighthouse scene to night with a
moon while keeping the composition. The masked edit placed a sunflower in a
glass vase inside the teapot while keeping the unmasked area.

These are single-machine measurements, not a fair engine shootout. A fair
image-engine comparison (same weights, same steps, wall time and peak VRAM vs
sd.cpp CLI, ComfyUI and other engines) is still open; see issue #45.

## Limits

* Video generation is out of scope.
* Windows only in this build (sd-server is launched with `CreateProcess`).
* Cold `nyala image` starts sd-server first, so it is about equal to sd-cli
  within noise; repeated calls benefit from the warm server only inside `serve`.
* ComfyUI and other image engines were not benchmarked.
* Only recipes validated here are listed; the full sd.cpp catalog (108
  recipes) is not exposed yet.
* Text requests are serialized (one at a time); image requests run in worker
  threads alongside text, and concurrent image jobs serialize in sd-server.
* `response_format: "url"` is not supported; images return as base64.
* sd-server model errors (missing component, OOM) come back as HTTP 500 with the
  upstream message.
