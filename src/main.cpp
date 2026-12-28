// main.cpp - nyala command line interface.
#include "nyala.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

using namespace nyala;

static void quiet_log(ggml_log_level, const char*, void*) {}

static void print_usage() {
    printf(
        "nyala %s - local inference runtime for GGUF text and diffusion image models\n"
        "\n"
        "usage: nyala [global options] <command> [options]\n"
        "\n"
        "commands:\n"
        "  devices                       list ggml backend devices\n"
        "  info    -m MODEL.gguf         show GGUF metadata and tensor statistics\n"
        "  generate -m MODEL.gguf -p PROMPT [-n N]   generate text (alias: gen)\n"
        "  bench   -m MODEL.gguf [--bench-tokens N]  measure prefill/decode speed (synthetic tokens when -p is omitted)\n"
        "  serve   -m MODEL.gguf [--port 8080] [--host 127.0.0.1]  unified HTTP API for text and images\n"
        "  plan    -m MODEL.gguf [--json]  show the automatic plan without loading weights\n"
        "  tune    -m MODEL.gguf [--workload auto|chat|long|even] [--json]  benchmark compatible text engines\n"
        "          and remember the best one for this hardware + model + plan + workload\n"
        "  tune    --tune-image [--recipe RECIPE] [--tune-attn a,b,...] [--tune-opt off|a,b,...] [--json]\n"
        "                    benchmark image attention kernels and execution options (linear i8, step caches)\n"
        "          kernels and remember the fastest working one + failed kernels\n"
        "  engines [--json]  show available text/image engines, optimization methods and learned state\n"
        "  image   --recipe RECIPE -p PROMPT [-o out.png] [--width W --height H] [--steps N] [--seed N]\n"
        "          [--cfg-scale F] [--negative TEXT] [--image PATH] [--mask PATH] [--strength F]\n"
        "  pull    TARGET [--dry-run]  download a model: text model name (qwen3-0.6b, qwen3-4b, ...),\n"
        "                  image recipe (flux2-klein-4b, z-image-turbo), hf://user/repo:QUANT (exact quant\n"
        "                  token match) or hf://user/repo/path/file.gguf, or URL; --dry-run lists files\n"
        "  models  [--json]  list local text models and image recipes\n"
        "  import  PATH.gguf [--name NAME]  add a local GGUF to the model store (hard link when possible, else copy)\n"
        "  dedupe  [--apply] [--models] [--runtime] [--json]  find/replace identical model and runtime files with hard links\n"
        "\n"
        "global options:\n"
        "  --ggml-dir DIR    directory with ggml runtime DLLs (default: runtime/ggml)\n"
        "  --device DEV      auto | cpu | cuda | <name substring>  (default: auto)\n"
        "  -t, --threads N   CPU threads (default: auto = physical CPU cores; e.g. 10 on i7-13620H)\n"
        "  -c, --ctx N       KV cache context size; 0 = auto-fit to free device memory (default: 4096)\n"
        "  -b, --batch N     prefill batch size (default: 256; automatic planning uses 512 on a fully\n"
        "                    GPU-resident model with >= 4 GiB spare; an explicit -b always wins)\n"
        "  -ngl, --n-gpu-layers N  layer units on GPU: last N blocks plus the output head; -1 = all (default)\n"
        "  --n-cpu-moe N     keep routed expert tensors of the first N layers on CPU (partial offload)\n"
        "  --cpu-moe         keep all routed expert tensors on CPU (same as --n-cpu-moe 999)\n"
        "  -m, --model PATH  GGUF model file (first shard for split models)\n"
        "  -p, --prompt TEXT prompt text\n"
        "  -n, --n-predict N number of tokens to generate (default: 64)\n"
        "  --chat            wrap the prompt with the model chat template\n"
        "  --system TEXT     system message for --chat\n"
        "  --temp F          sampling temperature, 0 = greedy (default: 0)\n"
        "  --top-k K         top-k sampling (default: 40)\n"
        "  --top-p P         top-p sampling (default: 0.95)\n"
        "  --seed N          sampling seed\n"
        "  --repeat-penalty F  repeat penalty (default: 1.0)\n"
        "  --flash-attn on|off  flash attention (default: on)\n"
        "  --op-offload auto|on|off  run large-batch CPU-weight ops on the GPU (default: auto,\n"
        "                    chosen by a load-time prefill probe)\n"
        "  --kv-type T       KV cache type: f16 | q8_0 | q4_0 (default: f16); sets K and V\n"
        "  --kv-k T          K cache type (overrides --kv-type for K)\n"
        "  --kv-v T          V cache type (overrides --kv-type for V)\n"
        "  --kv-rot on|off   Hadamard rotation for quantized KV caches (default: on)\n"
        "  --prefix-cache on|off  serve: reuse the KV cache across requests (default: on)\n"
        "  --spec N          greedy speculation: max draft tokens per step (generate/bench default: 0 = off;\n"
        "                    serve default: 8 automatic for greedy requests; --spec 0 disables; n-gram\n"
        "                    drafter unless --spec-model is given)\n"
        "  --spec-min-match M  n-gram suffix length used for draft lookup (default: 3)\n"
        "  --spec-model PATH   draft model GGUF with the same vocabulary (greedy generate/bench)\n"
        "  --auto            automatic planning (default on): device, GPU layers, routed experts, KV type\n"
        "                    and context chosen from free memory; explicit -ngl/--n-cpu-moe/--kv-* flags skip it\n"
        "  --no-auto         disable automatic planning and use the manual defaults\n"
        "  --fit             auto-fit GPU layers, routed experts, KV type and ctx to device memory\n"
        "  --max-vram-mib N  memory budget cap for automatic planning / --fit (default: free device memory)\n"
        "  --logits-out FILE   dump last prompt logits (binary: u32 count + f32[n])\n"
        "  --bench-tokens N    synthetic prompt length for bench when -p is omitted (default: 256)\n"
        "  --port N          port for serve (default: 8080)\n"
        "  --models-dir DIR  models root (default: models); image models live in DIR/sd\n"
        "  --sd-dir DIR      directory with sd-server.exe for image generation (default: runtime/sd)\n"
        "  --image-idle-ttl SEC  serve: unload image weights from VRAM after SEC idle seconds (default 300; <=0 never)\n"
        "  --image-attn TYPE     image attention kernel: auto (default: learned/tuned kernel or sage2++), flash, sage,\n"
        "                        sage1, sage2, sage2++, sage3, int8, sol, spark, off; failed kernels are remembered\n"
        "  --vae-tiling MODE     image VAE decode tiling: auto (default; on above 2.5 MP), on, off\n"
        "  --image-opt MODE      image execution option: auto (default: tuned fastest within quality gate\n"
        "                        12/255), balanced (same gate), quality (raw baseline), speed (gate 25/255)\n"
        "  --image-linear TYPE   override sd-server --linear-type: raw | i8 (default: auto from tune)\n"
        "  --image-cache-mode M  override sd-server step cache: spectrum, dbcache, cache-dit, taylorseer, easycache\n"
        "  --image-cache-option S  sd-server cache_option string, e.g. warmup=2 or threshold=0.15,warmup=2\n"
        "  --image-low-vram MODE image CPU offload: auto (default: when recipe weights + 1 GiB exceed total\n"
        "                        VRAM, or retry with offload after a memory error), on, off\n"
        "  --image-max-vram V    pass --max-vram V to sd-server (GiB or assignments, e.g. 6 or cuda0=6)\n"
        "  --text-backend MODE   serve: auto (default: select the best compatible engine from measurements/cache),\n"
        "                        nyala (built-in only), llama (always use llama-server.exe), ollama (external\n"
        "                        Ollama model name with -m)\n"
        "  --llama-server PATH   llama-server.exe for the llama.cpp engine (default: runtime/llama/llama-server.exe,\n"
        "                        or env NYALA_LLAMA_SERVER)\n"
        "  --ollama-url URL      external Ollama server for -m MODEL_NAME when no local GGUF exists,\n"
        "                        or as a same-model candidate for a local GGUF (default: http://127.0.0.1:11434,\n"
        "                        or env OLLAMA_HOST)\n"
        "  --ollama-model NAME   pair a local GGUF with this installed Ollama model (default: auto-match\n"
        "                        by GGUF architecture, shape and quantization via /api/show)\n"
        "  --workload MODE       engine scoring weights: auto/chat (default: decode-heavy), long (prefill-heavy), even\n"
        "  --engine-bench MODE   serve: auto (default: benchmark once for models <= 4 GiB when no cached result),\n"
        "                        on (benchmark once for any model), off (use the cached result or the built-in heuristic)\n"
        "  --recipe NAME     image recipe for `image` (alias for -m)\n"
        "  --negative TEXT   negative prompt for `image`\n"
        "  --cfg-scale F     CFG / guidance scale for `image`\n"
        "  -o, --output PATH output file for `image`\n"
        "  --image PATH      input image for `image` (reference edit; with --mask: inpaint)\n"
        "  --mask PATH       mask image for `image` inpainting\n"
        "  --strength F      img2img/inpaint strength for `image` (default 0.75 with --mask)\n"
        "  --name NAME       import: destination folder name in the model store (default: file name without .gguf)\n"
        "  --apply           dedupe: replace duplicate files with hard links (default is a dry-run report)\n"
        "  --dry-run         pull: list the files that would be downloaded without starting the download\n"
        "  --models          dedupe: scan only the model store; --runtime: scan only the runtime folders\n"
        "  --json            machine-readable output for bench / models / import / dedupe / tune / engines\n",
        version());
}

struct Options {
    std::string cmd;
    std::string ggml_dir;
    std::string device = "auto";
    std::string model;
    std::string prompt;
    std::string system;
    int threads = 0;  // 0 = auto: physical CPU cores (detected at startup)
    int ctx = 4096;
    int batch = 256;
    bool batch_set = false;  // user passed -b/--batch
    int n_gpu_layers = -1;   // -1 = all layer units (blocks + head) on GPU when a GPU is used
    int n_cpu_moe = 0;       // first N layers: routed expert weights stay on CPU
    int n_predict = 64;
    int bench_tokens = 256;  // synthetic prompt length for `bench` when no -p is given
    bool chat = false;
    bool json = false;
    int flash_attn = 1;      // 1 = flash attention, 0 = manual softmax attention
    int op_offload = -1;     // scheduler op offload: -1 auto, 0 off, 1 on
    ggml_type kv_type_k = GGML_TYPE_F16;  // KV cache type (--kv-type / --kv-k / --kv-v)
    ggml_type kv_type_v = GGML_TYPE_F16;
    int kv_rot = 1;          // 1 = Hadamard rotation for quantized KV (auto), 0 = off
    bool prefix_cache = true;  // serve: reuse KV rows for a shared prompt prefix
    bool fit = false;          // auto-fit placement/ctx/kv type to device memory
    bool auto_plan = true;     // automatic planning unless explicit placement flags are given
    bool explicit_placement = false;  // user set -ngl, --n-cpu-moe or --kv-*
    bool ctx_set = false;      // user passed -c
    int max_vram_mib = 0;      // --fit / auto plan budget cap in MiB (0 = free device memory)
    AutoPlan plan;             // plan chosen by apply_plan()
    int spec = 0;              // greedy speculation: max draft tokens (0 = off)
    bool spec_set = false;     // user passed --spec (serve: disable the automatic 8-token default)
    int spec_min_match = 3;    // n-gram suffix length for draft lookup
    bool spec_min_match_set = false;  // user passed --spec-min-match
    std::string spec_model;    // draft model GGUF (empty = n-gram drafter)
    int port = 8080;
    std::string host = "127.0.0.1";
    std::string logits_out;
    std::string models_dir = "models";
    std::string sd_dir = "runtime/sd";
    int image_idle_ttl = 300;
    std::string image_attn = "auto";  // auto = learned/tuned kernel or sage2++; or explicit kernel name
    std::string image_opt = "auto";   // auto/balanced | quality | speed
    std::string image_linear, image_cache_mode, image_cache_option;  // explicit execution overrides
    std::string image_low_vram = "auto";  // auto/on/off: CPU weight offload for small GPUs
    std::string image_max_vram;            // optional sd-server --max-vram budget
    bool tune_image = false;          // tune --tune-image: benchmark image attention kernels
    std::string tune_attn;            // optional comma-separated candidate list for --tune-image
    std::string tune_opt;             // --tune-opt off|a,b,... (default: all execution options)
    int vae_tiling = -1;                  // image VAE tiling: -1 auto, 0 off, 1 on
    std::string text_backend = "auto";   // serve: auto | nyala | llama | ollama
    std::string llama_server;            // serve: path to llama-server.exe for fallback
    std::string ollama_url;              // serve: external Ollama URL (empty = default)
    std::string ollama_model;            // serve/tune: explicit Ollama model paired with a local GGUF
    std::string import_name;             // import: destination folder name in the model store
    bool dedupe_apply = false;           // dedupe: replace duplicates with hard links
    bool dedupe_models = false;          // dedupe: scan the model store
    bool dedupe_runtime = false;         // dedupe: scan runtime folders
    bool dry_run = false;                // pull: show what would be downloaded
    std::string workload = "auto";        // engine scoring: auto/chat | long | even
    std::string engine_bench = "auto";    // serve: auto | on | off
    std::string output_path;
    std::string negative;
    float cfg_scale = -1.0f;
    std::string init_image;
    std::string mask_image;
    float strength = 0.0f;
    std::vector<std::string> extra;  // positional arguments after the command (pull target)
    int image_w = 0, image_h = 0, image_steps = 0;  // image command (0 = recipe default)
    SamplerCfg samp;
};

// Physical CPU cores (not hyperthreads): the best default for llama-like
// matrix work on hybrid and SMT CPUs (i7-13620H: 10 cores vs 16 threads;
// measured CPU Qwen3-0.6B decode 85.0 tok/s at 10, 79.0 at 6, 81.2 at 12).
static int physical_cpu_cores() {
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<char> buf(len);
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
            int n = 0;
            size_t off = 0;
            while (off < len) {
                const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (buf.data() + off);
                if (e->Relationship == RelationProcessorCore) n++;
                if (e->Size == 0) break;
                off += e->Size;
            }
            if (n > 0) return n;
        }
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc >= 2 ? (int) (hc / 2) : 1;
}

static bool parse_args(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                NYALA_LOG("error: option %s needs a value", name);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--ggml-dir") {
            const char* v = need("--ggml-dir");
            if (!v) return false;
            o.ggml_dir = v;
        } else if (a == "--device" || a == "-d") {
            const char* v = need("--device");
            if (!v) return false;
            o.device = v;
        } else if (a == "-t" || a == "--threads") {
            const char* v = need("--threads");
            if (!v) return false;
            o.threads = atoi(v);
        } else if (a == "-c" || a == "--ctx") {
            const char* v = need("--ctx");
            if (!v) return false;
            o.ctx = atoi(v);
            o.ctx_set = true;
        } else if (a == "-b" || a == "--batch") {
            const char* v = need("--batch");
            if (!v) return false;
            o.batch = atoi(v);
            o.batch_set = true;
        } else if (a == "-ngl" || a == "--n-gpu-layers" || a == "--gpu-layers") {
            const char* v = need("--n-gpu-layers");
            if (!v) return false;
            o.n_gpu_layers = atoi(v);
            o.explicit_placement = true;
        } else if (a == "--n-cpu-moe" || a == "-ncmoe") {
            const char* v = need("--n-cpu-moe");
            if (!v) return false;
            o.n_cpu_moe = atoi(v);
            o.explicit_placement = true;
        } else if (a == "--cpu-moe" || a == "-cmoe") {
            o.n_cpu_moe = 9999;
            o.explicit_placement = true;
        } else if (a == "-m" || a == "--model") {
            const char* v = need("--model");
            if (!v) return false;
            o.model = v;
        } else if (a == "-p" || a == "--prompt") {
            const char* v = need("--prompt");
            if (!v) return false;
            o.prompt = v;
        } else if (a == "-n" || a == "--n-predict" || a == "--n") {
            const char* v = need("--n-predict");
            if (!v) return false;
            o.n_predict = atoi(v);
        } else if (a == "--chat") {
            o.chat = true;
        } else if (a == "--system") {
            const char* v = need("--system");
            if (!v) return false;
            o.system = v;
        } else if (a == "--temp" || a == "--temperature") {
            const char* v = need("--temp");
            if (!v) return false;
            o.samp.temp = (float) atof(v);
        } else if (a == "--top-k") {
            const char* v = need("--top-k");
            if (!v) return false;
            o.samp.top_k = atoi(v);
        } else if (a == "--top-p") {
            const char* v = need("--top-p");
            if (!v) return false;
            o.samp.top_p = (float) atof(v);
        } else if (a == "--seed") {
            const char* v = need("--seed");
            if (!v) return false;
            o.samp.seed = (uint64_t) strtoull(v, nullptr, 10);
        } else if (a == "--repeat-penalty") {
            const char* v = need("--repeat-penalty");
            if (!v) return false;
            o.samp.repeat_penalty = (float) atof(v);
        } else if (a == "--flash-attn" || a == "--fa") {
            const char* v = need("--flash-attn");
            if (!v) return false;
            o.flash_attn = (strcmp(v, "0") == 0 || strcmp(v, "off") == 0) ? 0 : 1;
        } else if (a == "--op-offload") {
            const char* v = need("--op-offload");
            if (!v) return false;
            if (strcmp(v, "on") == 0 || strcmp(v, "1") == 0) o.op_offload = 1;
            else if (strcmp(v, "off") == 0 || strcmp(v, "0") == 0) o.op_offload = 0;
            else if (strcmp(v, "auto") == 0) o.op_offload = -1;
            else {
                NYALA_LOG("error: --op-offload takes auto, on or off");
                return false;
            }
        } else if (a == "--kv-type" || a == "--kv-k" || a == "--kv-v" || a == "--cache-type-k" || a == "--cache-type-v") {
            const char* v = need(a.c_str());
            if (!v) return false;
            ggml_type t;
            if (!kv_type_from_name(v, t)) {
                NYALA_LOG("error: unsupported KV cache type '%s' (use f16, q8_0 or q4_0)", v);
                return false;
            }
            const bool is_v = a == "--kv-v" || a == "--cache-type-v";
            const bool is_k = a == "--kv-k" || a == "--cache-type-k";
            if (!is_v) o.kv_type_k = t;
            if (!is_k) o.kv_type_v = t;
            o.explicit_placement = true;
        } else if (a == "--kv-rot") {
            const char* v = need("--kv-rot");
            if (!v) return false;
            o.kv_rot = (strcmp(v, "off") == 0 || strcmp(v, "0") == 0 || strcmp(v, "false") == 0) ? 0 : 1;
        } else if (a == "--prefix-cache") {
            const char* v = need("--prefix-cache");
            if (!v) return false;
            o.prefix_cache = !(strcmp(v, "off") == 0 || strcmp(v, "0") == 0 || strcmp(v, "false") == 0);
        } else if (a == "--spec") {
            const char* v = need("--spec");
            if (!v) return false;
            o.spec = atoi(v);
            o.spec_set = true;
        } else if (a == "--spec-min-match") {
            const char* v = need("--spec-min-match");
            if (!v) return false;
            o.spec_min_match = atoi(v);
            o.spec_min_match_set = true;
        } else if (a == "--spec-model") {
            const char* v = need("--spec-model");
            if (!v) return false;
            o.spec_model = v;
        } else if (a == "--fit") {
            o.fit = true;
        } else if (a == "--auto") {
            o.auto_plan = true;
        } else if (a == "--no-auto") {
            o.auto_plan = false;
        } else if (a == "--max-vram-mib") {
            const char* v = need("--max-vram-mib");
            if (!v) return false;
            o.max_vram_mib = atoi(v);
        } else if (a == "--port") {
            const char* v = need("--port");
            if (!v) return false;
            o.port = atoi(v);
        } else if (a == "--host") {
            const char* v = need("--host");
            if (!v) return false;
            o.host = v;
        } else if (a == "--bench-tokens") {
            const char* v = need("--bench-tokens");
            if (!v) return false;
            o.bench_tokens = atoi(v);
        } else if (a == "--name") {
            const char* v = need("--name");
            if (!v) return false;
            o.import_name = v;
        } else if (a == "--apply") {
            o.dedupe_apply = true;
        } else if (a == "--dry-run") {
            o.dry_run = true;
        } else if (a == "--models") {
            o.dedupe_models = true;
        } else if (a == "--runtime") {
            o.dedupe_runtime = true;
        } else if (a == "--json") {
            o.json = true;
        } else if (a == "--logits-out") {
            const char* v = need("--logits-out");
            if (!v) return false;
            o.logits_out = v;
        } else if (a == "--models-dir") {
            const char* v = need("--models-dir");
            if (!v) return false;
            o.models_dir = v;
        } else if (a == "--sd-dir") {
            const char* v = need("--sd-dir");
            if (!v) return false;
            o.sd_dir = v;
        } else if (a == "--image-idle-ttl") {
            const char* v = need("--image-idle-ttl");
            if (!v) return false;
            o.image_idle_ttl = atoi(v);
        } else if (a == "--image-attn") {
            const char* v = need("--image-attn");
            if (!v) return false;
            o.image_attn = v;
        } else if (a == "--vae-tiling") {
            const char* v = need("--vae-tiling");
            if (!v) return false;
            o.vae_tiling = (strcmp(v, "on") == 0 || strcmp(v, "1") == 0 || strcmp(v, "true") == 0) ? 1 : (strcmp(v, "auto") == 0 ? -1 : 0);
        } else if (a == "--text-backend") {
            const char* v = need("--text-backend");
            if (!v) return false;
            if (strcmp(v, "auto") != 0 && strcmp(v, "nyala") != 0 && strcmp(v, "llama") != 0 && strcmp(v, "ollama") != 0) {
                NYALA_LOG("error: --text-backend takes auto, nyala, llama or ollama");
                return false;
            }
            o.text_backend = v;
        } else if (a == "--llama-server") {
            const char* v = need("--llama-server");
            if (!v) return false;
            o.llama_server = v;
        } else if (a == "--ollama-url") {
            const char* v = need("--ollama-url");
            if (!v) return false;
            o.ollama_url = v;
        } else if (a == "--ollama-model") {
            const char* v = need("--ollama-model");
            if (!v) return false;
            o.ollama_model = v;
        } else if (a == "--workload") {
            const char* v = need("--workload");
            if (!v) return false;
            if (!selection_workload_valid(v)) {
                NYALA_LOG("error: --workload takes auto, chat, long or even");
                return false;
            }
            o.workload = v;
        } else if (a == "--engine-bench") {
            const char* v = need("--engine-bench");
            if (!v) return false;
            if (strcmp(v, "auto") != 0 && strcmp(v, "on") != 0 && strcmp(v, "off") != 0) {
                NYALA_LOG("error: --engine-bench takes auto, on or off");
                return false;
            }
            o.engine_bench = v;
        } else if (a == "--tune-image") {
            o.tune_image = true;
        } else if (a == "--tune-attn") {
            const char* v = need("--tune-attn");
            if (!v) return false;
            o.tune_attn = v;
        } else if (a == "--tune-opt") {
            const char* v = need("--tune-opt");
            if (!v) return false;
            o.tune_opt = v;
        } else if (a == "--image-opt") {
            const char* v = need("--image-opt");
            if (!v) return false;
            if (strcmp(v, "auto") != 0 && strcmp(v, "balanced") != 0 && strcmp(v, "quality") != 0 && strcmp(v, "speed") != 0) {
                NYALA_LOG("error: --image-opt takes auto, balanced, quality or speed");
                return false;
            }
            o.image_opt = v;
        } else if (a == "--image-linear") {
            const char* v = need("--image-linear");
            if (!v) return false;
            if (strcmp(v, "raw") != 0 && strcmp(v, "i8") != 0 && strcmp(v, "auto") != 0) {
                NYALA_LOG("error: --image-linear takes raw, i8 or auto");
                return false;
            }
            o.image_linear = strcmp(v, "auto") == 0 ? "" : v;
        } else if (a == "--image-cache-mode") {
            const char* v = need("--image-cache-mode");
            if (!v) return false;
            o.image_cache_mode = (strcmp(v, "off") == 0 || strcmp(v, "none") == 0 || strcmp(v, "auto") == 0) ? "" : v;
        } else if (a == "--image-cache-option") {
            const char* v = need("--image-cache-option");
            if (!v) return false;
            o.image_cache_option = v;
        } else if (a == "--image-low-vram") {
            const char* v = need("--image-low-vram");
            if (!v) return false;
            if (strcmp(v, "auto") != 0 && strcmp(v, "on") != 0 && strcmp(v, "off") != 0) {
                NYALA_LOG("error: --image-low-vram takes auto, on or off");
                return false;
            }
            o.image_low_vram = v;
        } else if (a == "--image-max-vram") {
            const char* v = need("--image-max-vram");
            if (!v) return false;
            o.image_max_vram = v;
        } else if (a == "--recipe") {
            const char* v = need("--recipe");
            if (!v) return false;
            o.model = v;
        } else if (a == "--negative") {
            const char* v = need("--negative");
            if (!v) return false;
            o.negative = v;
        } else if (a == "--cfg-scale" || a == "--cfg") {
            const char* v = need("--cfg-scale");
            if (!v) return false;
            o.cfg_scale = (float) atof(v);
        } else if (a == "-o" || a == "--output") {
            const char* v = need("--output");
            if (!v) return false;
            o.output_path = v;
        } else if (a == "--image") {
            const char* v = need("--image");
            if (!v) return false;
            o.init_image = v;
        } else if (a == "--mask") {
            const char* v = need("--mask");
            if (!v) return false;
            o.mask_image = v;
        } else if (a == "--strength") {
            const char* v = need("--strength");
            if (!v) return false;
            o.strength = (float) atof(v);
        } else if (a == "--width") {
            const char* v = need("--width");
            if (!v) return false;
            o.image_w = atoi(v);
        } else if (a == "--height") {
            const char* v = need("--height");
            if (!v) return false;
            o.image_h = atoi(v);
        } else if (a == "--steps") {
            const char* v = need("--steps");
            if (!v) return false;
            o.image_steps = atoi(v);
        } else if (a == "-h" || a == "--help" || a == "help") {
            o.cmd = "help";
            return true;
        } else if (a == "--version") {
            o.cmd = "version";
            return true;
        } else if (a[0] == '-') {
            NYALA_LOG("error: unknown option: %s", a.c_str());
            return false;
        } else if (o.cmd.empty()) {
            o.cmd = a;
        } else {
            o.extra.push_back(a);
        }
    }
    return true;
}

static const char* dev_type_name(int t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU: return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU: return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META: return "META";
        default: return "?";
    }
}

static int cmd_devices(const Options& o) {
    GgmlEnv env;
    std::string err;
    if (!env_init(env, o.ggml_dir, "auto", o.threads, err)) {
        NYALA_LOG("error: %s", err.c_str());
        return 1;
    }
    const auto devs = env_list_devices();
    printf("ggml dir: %s\n", o.ggml_dir.c_str());
    for (size_t i = 0; i < devs.size(); ++i) {
        const auto& d = devs[i];
        printf("[%zu] name=%-12s type=%-5s free=%.0f MiB total=%.0f MiB async=%d host_buffer=%d mmap=%d  %s\n", i, d.name.c_str(), dev_type_name(d.type),
               d.free_mem / 1048576.0, d.total_mem / 1048576.0, (int) d.async, (int) d.host_buffer, (int) d.mmap_support, d.desc.c_str());
    }
    env_free(env);
    return 0;
}

static void print_kv(const gguf_context* g, const std::string& key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return;
    const gguf_type t = gguf_get_kv_type(g, id);
    switch (t) {
        case GGUF_TYPE_STRING: printf("  %s = %s\n", key.c_str(), gguf_get_val_str(g, id)); break;
        case GGUF_TYPE_UINT32: printf("  %s = %u\n", key.c_str(), gguf_get_val_u32(g, id)); break;
        case GGUF_TYPE_INT32: printf("  %s = %d\n", key.c_str(), gguf_get_val_i32(g, id)); break;
        case GGUF_TYPE_FLOAT32: printf("  %s = %g\n", key.c_str(), gguf_get_val_f32(g, id)); break;
        case GGUF_TYPE_BOOL: printf("  %s = %s\n", key.c_str(), gguf_get_val_bool(g, id) ? "true" : "false"); break;
        case GGUF_TYPE_UINT64: printf("  %s = %llu\n", key.c_str(), (unsigned long long) gguf_get_val_u64(g, id)); break;
        case GGUF_TYPE_ARRAY: printf("  %s = [array of %zu]\n", key.c_str(), gguf_get_arr_n(g, id)); break;
        default: printf("  %s = <%s>\n", key.c_str(), gguf_type_name(t)); break;
    }
}

static int cmd_info(const Options& o) {
    if (o.model.empty()) {
        NYALA_LOG("error: info needs -m MODEL.gguf");
        return 1;
    }
    const auto shards = gguf_discover_shards(o.model);
    ggml_context* mctx = nullptr;
    gguf_context* g = gguf_init_from_file(shards[0].c_str(), {true, &mctx});
    if (!g) {
        NYALA_LOG("error: cannot open GGUF: %s", o.model.c_str());
        return 1;
    }
    const std::string arch = gguf_find_key(g, "general.architecture") >= 0 ? gguf_get_val_str(g, gguf_find_key(g, "general.architecture")) : "";
    size_t total = 0;
    std::string err;
    gguf_total_tensor_bytes(shards, total, err);
    printf("file: %s\n", o.model.c_str());
    printf("shards: %zu\n", shards.size());
    printf("size: %.2f GiB (tensor data %.2f GiB)\n", total / 1073741824.0, total / 1073741824.0);
    print_kv(g, "general.architecture");
    print_kv(g, "general.name");
    print_kv(g, "general.license");
    const std::string a = arch + ".";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
                          "attention.layer_norm_rms_epsilon", "rope.freq_base", "rope.dimension_count", "context_length", "expert_count", "expert_used_count", "expert_feed_forward_length",
                          "attention.scale", "embedding_scale", "residual_scale", "logit_scale"}) {
        print_kv(g, a + k);
    }
    printf("  n_tensors = %lld\n", (long long) gguf_get_n_tensors(g));
    print_kv(g, "tokenizer.ggml.model");
    print_kv(g, "tokenizer.ggml.pre");
    print_kv(g, "tokenizer.ggml.eos_token_id");
    gguf_free(g);
    if (mctx) ggml_free(mctx);
    return 0;
}

struct Loaded {
    GgmlEnv env;
    Model model;
    Tokenizer tok;
    Engine eng;
    std::string err;
    double load_ms = 0.0;
    double kv_alloc_ms = 0.0;
};

// Try to load everything on one device string. On failure, all resources are released.
static bool load_everything(Loaded& L, const Options& o, const std::string& device) {
    const double t0 = now_ms();
    if (!env_init(L.env, o.ggml_dir, device, o.threads, L.err)) return false;
    L.model.n_gpu_layers = o.n_gpu_layers;
    L.model.n_cpu_moe = o.n_cpu_moe;
    if (!model_load(L.model, L.env, o.model, L.err)) {
        env_free(L.env);
        return false;
    }
    if (!L.tok.load(o.model, L.err)) {
        model_free(L.model);
        env_free(L.env);
        return false;
    }
    L.eng.n_batch = o.batch;
    L.eng.flash_attn = (o.flash_attn != 0);
    L.eng.op_offload = o.op_offload;
    L.eng.kv_type_k = o.kv_type_k;
    L.eng.kv_type_v = o.kv_type_v;
    L.eng.kv_rot = o.kv_rot;
    const int ctx = o.ctx > 0 ? o.ctx : model_auto_ctx(L.model, L.env, o.kv_type_k, o.kv_type_v);
    if (!L.eng.init(L.model, L.env, ctx, L.err) || !L.eng.autotune(L.err)) {
        L.eng.free();
        L.tok.free();
        model_free(L.model);
        env_free(L.env);
        return false;
    }
    L.load_ms = now_ms() - t0;
    L.kv_alloc_ms = L.eng.kv_alloc_ms;
    return true;
}

static void free_everything(Loaded& L) {
    L.eng.free();
    L.tok.free();
    model_free(L.model);
    env_free(L.env);
}

static bool build_prompt(const Options& o, const Tokenizer& tok, std::string& out) {
    if (!o.chat) {
        out = o.prompt;
        return true;
    }
    std::vector<std::pair<std::string, std::string>> msgs;
    if (!o.system.empty()) msgs.push_back({"system", o.system});
    msgs.push_back({"user", o.prompt});
    out = tok.apply_chat(msgs, true);
    return !out.empty();
}

static void print_mem_line(const Loaded& L) {
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(L.env.dev, &free_mem, &total_mem);
    NYALA_LOG("[mem] device=%s free=%.0f MiB total=%.0f MiB gpu_weights=%.0f MiB cpu_weights=%.0f MiB kv_gpu=%.0f MiB kv_cpu=%.0f MiB", ggml_backend_dev_name(L.env.dev),
               free_mem / 1048576.0, total_mem / 1048576.0, L.model.gpu_bytes / 1048576.0, L.model.cpu_bytes / 1048576.0,
               L.eng.kv_gpu_bytes / 1048576.0, L.eng.kv_cpu_bytes / 1048576.0);
}

static int run_generation(Loaded& L, const Options& o, bool bench_mode, Loaded* draft = nullptr) {
    const Model& m = L.model;
    std::vector<int> prompt_tokens;
    {
        std::string prompt_text;
        if (!build_prompt(o, L.tok, prompt_text)) {
            NYALA_LOG("error: failed to build prompt (empty chat template output?)");
            return 1;
        }
        prompt_tokens = L.tok.encode(prompt_text, !o.chat, true);
    }
    if (prompt_tokens.empty()) {
        if (!bench_mode) {
            NYALA_LOG("error: prompt produced no tokens");
            return 1;
        }
        // Synthetic prompt for benchmarking (same idea as llama-bench): pseudo-random token ids.
        prompt_tokens.resize((size_t) std::max(1, o.bench_tokens));
        uint64_t s = 0x9e3779b97f4a7c15ull;
        for (size_t i = 0; i < prompt_tokens.size(); ++i) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            prompt_tokens[i] = (int) ((s >> 33) % (uint64_t) L.tok.n_vocab);
        }
    }
    if ((int) prompt_tokens.size() + o.n_predict > L.eng.n_ctx) {
        NYALA_LOG("error: prompt (%zu tokens) + n_predict (%d) exceeds context (%d); raise -c", prompt_tokens.size(), o.n_predict, L.eng.n_ctx);
        return 1;
    }

    RunStats st;
    st.load_ms = L.load_ms;
    st.kv_alloc_ms = L.kv_alloc_ms;
    st.n_prompt = (int) prompt_tokens.size();

    std::vector<float> logits;
    std::string err;
    if (bench_mode) {
        // Warm-up with a prefill chunk of the same shape as the first measured chunk:
        // initializes kernels and builds/reserves the prefill graph before timing.
        std::vector<float> warm_logits;
        const int wn = std::min((int) prompt_tokens.size(), L.eng.n_batch);
        std::vector<int> warm(prompt_tokens.begin(), prompt_tokens.begin() + wn);
        if (!L.eng.eval(warm, warm_logits, err)) {
            NYALA_LOG("warning: warm-up eval failed: %s", err.c_str());
        }
        L.eng.reset();
    }
    const double tp0 = now_ms();
    for (int i = 0; i < (int) prompt_tokens.size(); i += L.eng.n_batch) {
        const int n = std::min(L.eng.n_batch, (int) prompt_tokens.size() - i);
        std::vector<int> chunk(prompt_tokens.begin() + i, prompt_tokens.begin() + i + n);
        if (!L.eng.eval(chunk, logits, err)) {
            NYALA_LOG("error: prefill eval failed: %s", err.c_str());
            return 1;
        }
    }
    st.prefill_ms = now_ms() - tp0;
    st.ttft_ms = st.prefill_ms;

    // Draft model prefill (not part of the target prefill timing). The draft
    // engine then mirrors the target's committed tokens for greedy speculation.
    if (draft) {
        std::vector<float> dlogits;
        for (int i = 0; i < (int) prompt_tokens.size(); i += draft->eng.n_batch) {
            const int n = std::min(draft->eng.n_batch, (int) prompt_tokens.size() - i);
            std::vector<int> chunk(prompt_tokens.begin() + i, prompt_tokens.begin() + i + n);
            if (!draft->eng.eval(chunk, dlogits, err)) {
                NYALA_LOG("[spec] draft prefill failed (%s); continuing without draft model", err.c_str());
                draft = nullptr;
                break;
            }
        }
    }

    if (!o.logits_out.empty()) {
        FILE* f = fopen(o.logits_out.c_str(), "wb");
        if (f) {
            const uint32_t nv = (uint32_t) logits.size();
            fwrite(&nv, sizeof(nv), 1, f);
            fwrite(logits.data(), sizeof(float), logits.size(), f);
            fclose(f);
            NYALA_LOG("[logits] wrote %u floats to %s", nv, o.logits_out.c_str());
        } else {
            NYALA_LOG("warning: cannot write logits to %s", o.logits_out.c_str());
        }
    }

    uint64_t rng = o.samp.seed;
    std::vector<int> history = prompt_tokens;
    const bool greedy = o.samp.temp <= 0.0f;
    int next = sample_token(logits.data(), (int) logits.size(), o.samp, history, rng);

    // Greedy n-gram speculative decoding: verify [next, draft..., padding] in one
    // batch and keep the accepted prefix. Sampled (temp > 0) runs stay standard.
    bool use_spec = o.spec > 0 && o.samp.temp <= 0.0f;
    const int spec_max = use_spec ? std::min(o.spec, 32) : 0;
    const int spec_M = spec_max + 1;
    const int spec_match = std::max(1, o.spec_min_match);
    int spec_drafts = 0, spec_accepted = 0, spec_steps = 0;
    int ngram_drafts = 0, draft_drafts = 0;
    // Gating: failed verify steps cost more than one token, so after two full
    // rejects in a row pause drafting for a while (prose has few n-gram hits).
    int spec_zero_streak = 0, spec_cooldown = 0;
    // Adaptive draft length for the draft model: starts at 2, grows by one
    // when every draft is accepted, shrinks by one after a full rejection,
    // and stays in [1, spec_max]. Draft tokens cost target-decode-like time on
    // the draft engine, so a small K is best when acceptance is moderate.
    int draft_k = std::min(spec_max, 2);
    int draft_full_streak = 0;

    int generated = 0;
    int decode_seen = 0;
    std::string output;
    while (generated < o.n_predict) {
        // bench always runs the full n_predict tokens, even past EOS, so the
        // decode timing covers many steps and is not a single-token sample.
        if (!bench_mode && L.tok.is_eog(next)) break;
        const std::string piece = L.tok.piece(next, false);
        output += piece;
        if (!bench_mode) {
            fputs(piece.c_str(), stdout);
            fflush(stdout);
        }
        history.push_back(next);
        generated++;
        if (generated >= o.n_predict) break;
        if (L.eng.n_past >= L.eng.n_ctx) break;
        const double td = now_ms();
        if (use_spec && spec_cooldown > 0) --spec_cooldown;
        if (use_spec && spec_cooldown == 0 && L.eng.n_past + spec_M <= L.eng.n_ctx) {
            std::vector<int> drafts = ngram_draft(history, spec_max, spec_match);
            bool from_draft_model = false;
            if (drafts.empty() && draft) {
                // Hybrid drafter: n-gram first (free), draft model when there is
                // no n-gram match. The draft engine may be behind the target
                // after n-gram steps; evaluate the missing committed tokens in
                // one batch so its KV cache is in sync.
                while (draft->eng.n_past < L.eng.n_past) {
                    std::vector<int> catchup;
                    for (int p = draft->eng.n_past; p < L.eng.n_past; ++p) {
                        if (p < 0 || p >= (int) history.size()) break;
                        catchup.push_back(history[(size_t) p]);
                    }
                    if (catchup.empty()) break;
                    std::vector<float> dlogits;
                    if (!draft->eng.eval(catchup, dlogits, err, true, nullptr)) {
                        NYALA_LOG("[spec] draft catch-up failed (%s); disabling draft model", err.c_str());
                        draft = nullptr;
                        break;
                    }
                }
            }
            if (drafts.empty() && draft) {
                // Draft-model proposals: greedily decode up to draft_k tokens
                // from the draft engine, starting with the pending target token.
                from_draft_model = true;
                drafts.reserve((size_t) draft_k);
                std::vector<float> dlogits;
                int pending = next;
                bool dok = true;
                for (int i = 0; i < draft_k; ++i) {
                    if (draft->eng.n_past >= draft->eng.n_ctx) {
                        dok = false;
                        break;
                    }
                    int d = 0;
                    if (!draft->eng.eval({pending}, dlogits, err, true, &d)) {
                        dok = false;
                        break;
                    }
                    drafts.push_back(d);
                    pending = d;
                }
                if (!dok) {
                    NYALA_LOG("[spec] draft eval failed (%s); disabling draft model", err.c_str());
                    draft = nullptr;
                    drafts.clear();
                    use_spec = false;
                }
            }
            if (from_draft_model) draft_drafts += (int) drafts.size();
            else if (!drafts.empty()) ngram_drafts += (int) drafts.size();
            if (!drafts.empty()) {
                std::vector<int> batch;
                batch.reserve((size_t) spec_M);
                batch.push_back(next);
                batch.insert(batch.end(), drafts.begin(), drafts.end());
                while ((int) batch.size() < spec_M) batch.push_back(0);
                const int base_past = L.eng.n_past;
                if (!L.eng.eval_batch_logits(batch, err)) {
                    NYALA_LOG("error: verify eval failed: %s", err.c_str());
                    break;
                }
                const double dt = now_ms() - td;
                int acc = 0;
                bool row_ok = true;
                for (; acc < (int) drafts.size(); ++acc) {
                    int a = -1;
                    if (!L.eng.argmax_row(acc, &a)) {
                        row_ok = false;
                        break;
                    }
                    if (a != drafts[(size_t) acc]) break;
                }
                int bonus = -1;
                if (!row_ok || !L.eng.argmax_row(acc, &bonus)) {
                    NYALA_LOG("error: verify argmax read failed");
                    break;
                }
                L.eng.n_past = base_past + 1 + acc;
                if (from_draft_model && draft) {
                    // The draft engine evaluated `next` and the first K-1 drafts.
                    // Rewind it to the committed length; when all K drafts were
                    // accepted, evaluate the last accepted draft so its KV row is
                    // present for the next position.
                    while (draft->eng.n_past < base_past + 1 + acc) {
                        const int idx = draft->eng.n_past - (base_past + 1);
                        if (idx < 0 || idx >= (int) drafts.size()) break;
                        std::vector<float> dlogits;
                        if (!draft->eng.eval({drafts[(size_t) idx]}, dlogits, err, true, nullptr)) {
                            draft = nullptr;
                            break;
                        }
                    }
                    if (draft) draft->eng.n_past = base_past + 1 + acc;
                    // Adaptive draft length: grow after a clean sweep, shrink
                    // after a full reject.
                    if (acc == draft_k) {
                        if (++draft_full_streak >= 2 && draft_k < spec_max) {
                            draft_k++;
                            draft_full_streak = 0;
                        }
                    } else {
                        draft_full_streak = 0;
                        if (acc == 0 && draft_k > 1) draft_k--;
                    }
                }
                spec_drafts += (int) drafts.size();
                spec_accepted += acc;
                spec_steps++;
                if (acc == 0 && !from_draft_model) {
                    // Gate only the n-gram drafter (no model cost). The draft
                    // model already adapts its length and still pays off at K=1.
                    if (++spec_zero_streak >= 2) {
                        spec_cooldown = 32;
                        spec_zero_streak = 0;
                    }
                } else {
                    spec_zero_streak = 0;
                }
                if (!bench_mode || decode_seen >= 1) {
                    st.decode_ms += dt;
                    st.decode_steps += 1 + acc;  // tokens evaluated by this verify step
                }
                decode_seen++;
                bool stop = false;
                for (int i = 0; i < acc; ++i) {
                    const int tk = drafts[(size_t) i];
                    if (L.tok.is_eog(tk)) {
                        stop = true;
                        break;
                    }
                    const std::string tp = L.tok.piece(tk, false);
                    output += tp;
                    if (!bench_mode) {
                        fputs(tp.c_str(), stdout);
                        fflush(stdout);
                    }
                    history.push_back(tk);
                    generated++;
                    if (generated >= o.n_predict) {
                        stop = true;
                        break;
                    }
                }
                if (stop) break;
                next = bonus;
                continue;
            }
        }
        int greedy_tok = -1;
        if (!L.eng.eval({next}, logits, err, greedy, greedy ? &greedy_tok : nullptr)) {
            NYALA_LOG("error: decode eval failed: %s", err.c_str());
            break;
        }
        if (draft) {
            // Keep the draft engine in sync on the non-speculative path.
            std::vector<float> dlogits;
            if (draft->eng.n_past < draft->eng.n_ctx && draft->eng.eval({next}, dlogits, err, true, nullptr)) {
                // ok
            } else {
                draft = nullptr;
            }
        }
        const double dt = now_ms() - td;
        // In bench mode the first decode step builds/captures the decode graph; do not time it.
        if (!bench_mode || decode_seen >= 1) {
            st.decode_ms += dt;
            st.decode_steps++;
        }
        decode_seen++;
        next = greedy ? greedy_tok : sample_token(logits.data(), (int) logits.size(), o.samp, history, rng);
    }
    if (use_spec && spec_steps > 0 && generated > 1 && st.decode_steps > generated - 1) st.decode_steps = generated - 1;
    if (use_spec && spec_steps > 0) {
        NYALA_LOG("[spec] drafts=%d accepted=%d steps=%d accept=%.3f ngram_drafts=%d draft_drafts=%d draft_k=%d", spec_drafts, spec_accepted, spec_steps, spec_drafts ? (double) spec_accepted / spec_drafts : 0.0, ngram_drafts, draft_drafts, draft_k);
    }
    st.n_gen = generated;
    if (!bench_mode) {
        fputs("\n", stdout);
        fflush(stdout);
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(L.env.dev, &free_mem, &total_mem);
    if (o.json) {
        printf("{\"arch\":\"%s\",\"device\":\"%s\",\"prompt_tokens\":%d,\"gen_tokens\":%d,\"decode_steps\":%d,\"flash_attn\":%d,\"load_ms\":%.1f,\"kv_alloc_ms\":%.1f,\"prefill_ms\":%.2f,\"prefill_tps\":%.2f,"
               "\"kv_k\":\"%s\",\"kv_v\":\"%s\",\"kv_rot\":%d,\"decode_ms\":%.2f,\"decode_tps\":%.2f,\"ttft_ms\":%.2f,\"weights_mib\":%.1f,\"kv_mib\":%.1f,\"gpu_layers\":%d,\"n_cpu_moe\":%d,\"gpu_weights_mib\":%.1f,\"cpu_weights_mib\":%.1f,\"kv_gpu_mib\":%.1f,\"kv_cpu_mib\":%.1f,\"device_free_mib\":%.1f,\"device_total_mib\":%.1f,\"context\":%d,\"spec_drafts\":%d,\"spec_accepted\":%d,\"spec_steps\":%d}\n",
               m.hp.arch_str.c_str(), ggml_backend_dev_name(L.env.dev), st.n_prompt, st.n_gen, st.decode_steps, (int) L.eng.flash_attn, st.load_ms, st.kv_alloc_ms, st.prefill_ms, st.prefill_tps(),
               ggml_type_name(L.eng.kv_type_k), ggml_type_name(L.eng.kv_type_v), (int) L.eng.kv_rot_eff, st.decode_ms,
               st.decode_tps(), st.ttft_ms, m.weight_bytes / 1048576.0, L.eng.kv_bytes / 1048576.0, m.gpu_layers_eff, m.n_cpu_moe_eff, m.gpu_bytes / 1048576.0, m.cpu_bytes / 1048576.0,
               L.eng.kv_gpu_bytes / 1048576.0, L.eng.kv_cpu_bytes / 1048576.0, free_mem / 1048576.0, total_mem / 1048576.0, L.eng.n_ctx, spec_drafts, spec_accepted, spec_steps);
    } else {
        NYALA_LOG("[stats] arch=%s device=%s fa=%d prompt=%d gen=%d | load=%.0f ms kv_alloc=%.0f ms | prefill=%.1f tok/s (%.0f ms) | decode=%.1f tok/s (%.1f ms) | ttft=%.0f ms",
                   m.hp.arch_str.c_str(), ggml_backend_dev_name(L.env.dev), (int) L.eng.flash_attn, st.n_prompt, st.n_gen, st.load_ms, st.kv_alloc_ms, st.prefill_tps(), st.prefill_ms,
                   st.decode_tps(), st.decode_ms, st.ttft_ms);
    }
    return 0;
}

static void fill_auto_plan(const FitPlan& p, const std::string& dev_name, const std::string& mode, int batch, AutoPlan& ap) {
    ap = AutoPlan();
    ap.mode = mode;
    ap.batch = batch;
    ap.device = dev_name;
    ap.gpu = p.ok && p.gpu;
    ap.n_gpu_layers = ap.gpu ? p.n_gpu_layers : 0;
    ap.n_units = p.n_units;
    ap.n_cpu_moe = ap.gpu ? p.n_cpu_moe : 0;
    ap.n_layer = p.n_layer;
    ap.ctx = p.ctx;
    ap.kv_k = ggml_type_name(p.kv_k);
    ap.kv_v = ggml_type_name(p.kv_v);
    ap.weights_bytes = p.weights_bytes;
    ap.est_gpu_weights = ap.gpu ? p.est_gpu_weights : 0;
    ap.est_gpu_kv = ap.gpu ? p.est_gpu_kv : 0;
    ap.spare_bytes = ap.gpu ? p.spare_bytes : 0;
    ap.note = p.note;
    char buf[320];
    if (!p.gpu) {
        ap.reason = "no GPU placement: running on the CPU";
    } else if (p.full_gpu && p.n_cpu_moe == 0) {
        snprintf(buf, sizeof(buf), "model fits fully on the GPU (%d/%d layer units, %s KV, ctx %d, %.0f MiB spare)", p.n_gpu_layers, p.n_units,
                 ggml_type_name(p.kv_k), p.ctx, p.spare_bytes / 1048576.0);
        ap.reason = buf;
    } else {
        snprintf(buf, sizeof(buf), "model is larger than the GPU budget: %d/%d layer units on GPU, %d/%d expert layers on CPU, %s KV, ctx %d",
                 p.n_gpu_layers, p.n_units, p.n_cpu_moe, p.n_layer, ggml_type_name(p.kv_k), p.ctx);
        ap.reason = buf;
    }
}

// Resolve the automatic plan before loading the model. Runs for --fit and, by
// default, when the user gave no placement flags (-ngl, --n-cpu-moe, --kv-*).
// Explicit flags keep manual control. On --device auto, a model that does not
// fit the GPU budget falls back to CPU.
static bool apply_plan(Options& o) {
    const bool auto_mode = !o.fit && o.auto_plan && !o.explicit_placement;
    if (!o.fit && !auto_mode) {
        if (o.max_vram_mib > 0) NYALA_LOG("warning: --max-vram-mib is only used with automatic planning or --fit (ignored)");
        o.plan = AutoPlan();
        o.plan.mode = "manual";
        o.plan.device = o.device;
        o.plan.ctx = o.ctx;
        o.plan.batch = o.batch;
        o.plan.kv_k = ggml_type_name(o.kv_type_k);
        o.plan.kv_v = ggml_type_name(o.kv_type_v);
        o.plan.reason = "explicit placement settings: automatic planning skipped";
        return true;
    }
    const std::string mode = o.fit ? "fit" : "auto";
    const char* tag = o.fit ? "[fit]" : "[auto]";
    const char* ename = o.fit ? "--fit" : "auto-plan";
    o.plan = AutoPlan();
    o.plan.mode = mode;
    o.plan.ctx = o.ctx;
    o.plan.batch = o.batch;
    GgmlEnv env;
    std::string err;
    if (!env_init(env, o.ggml_dir, o.device, o.threads, err)) {
        if (o.device == "auto") {
            NYALA_LOG("%s device init failed (%s); using CPU", tag, err.c_str());
            o.device = "cpu";
            o.plan.device = "CPU";
            o.plan.fallback = true;
            o.plan.reason = "GPU unavailable; using CPU: " + err;
            return true;
        }
        NYALA_LOG("error: %s: %s", ename, err.c_str());
        return false;
    }
    const std::string dev_name = ggml_backend_dev_name(env.dev);
    FitOptions fo;
    fo.max_vram_bytes = o.max_vram_mib > 0 ? (size_t) o.max_vram_mib << 20 : 0;
    fo.ctx = o.ctx;
    fo.kv_k = o.kv_type_k;
    fo.kv_v = o.kv_type_v;
    fo.n_gpu_layers = o.n_gpu_layers;
    fo.n_cpu_moe = o.n_cpu_moe;
    FitPlan plan;
    if (!model_fit_plan(o.model, env, fo, plan, err)) {
        env_free(env);
        if (o.device == "auto") {
            NYALA_LOG("%s %s; using CPU", tag, err.c_str());
            o.device = "cpu";
            o.plan.device = "CPU";
            o.plan.fallback = true;
            o.plan.reason = "model does not fit the GPU budget; using CPU: " + err;
            return true;
        }
        NYALA_LOG("error: %s: %s", ename, err.c_str());
        return false;
    }
    // Auto mode without an explicit -c: 4096 is the baseline. Try 8192 only
    // when it keeps the same placement, the same KV types and >= 768 MiB spare.
    if (!o.fit && !o.ctx_set && plan.ok && plan.gpu && plan.ctx < 8192) {
        FitOptions fo8 = fo;
        fo8.ctx = 8192;
        FitPlan p8;
        std::string err8;
        if (model_fit_plan(o.model, env, fo8, p8, err8) && p8.ok && p8.gpu && p8.ctx > plan.ctx && p8.n_gpu_layers == plan.n_gpu_layers &&
            p8.n_cpu_moe == plan.n_cpu_moe && p8.kv_k == plan.kv_k && p8.kv_v == plan.kv_v && p8.spare_bytes >= (768ull << 20)) {
            plan = p8;
        }
    }
    env_free(env);
    fill_auto_plan(plan, dev_name, mode, o.batch, o.plan);
    // More prefill batch helps small fully GPU-resident models on long prompts
    // (Qwen3-0.6B 480 tokens: +8-35% prefill at 512 vs 256) and only needs a
    // few hundred MiB extra; require >= 4 GiB spare after weights + KV and keep
    // 256 for tight budgets, partially offloaded models and CPU. An explicit
    // -b always wins.
    if (plan.ok && plan.gpu && plan.full_gpu && plan.n_cpu_moe == 0 && !o.batch_set && o.batch == 256 && plan.ctx >= 512 &&
        plan.spare_bytes >= (4096ull << 20)) {
        o.batch = 512;
        o.plan.batch = 512;
        if (o.plan.reason.size() < 230) o.plan.reason += "; prefill batch 512 (auto, >= 4 GiB spare)";
        NYALA_LOG("[batch] automatic prefill batch 512 (fully GPU-resident, %.0f MiB spare)", plan.spare_bytes / 1048576.0);
    }
    if (plan.ok && plan.gpu) {
        o.n_gpu_layers = plan.n_gpu_layers;
        o.n_cpu_moe = plan.n_cpu_moe;
        o.kv_type_k = plan.kv_k;
        o.kv_type_v = plan.kv_v;
        o.ctx = plan.ctx;
    } else if (plan.ok) {
        o.ctx = plan.ctx;
    }
    NYALA_LOG("%s %s", tag, plan.note.c_str());
    return true;
}

static std::string esc_json(const std::string& in) {
    std::string out;
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += (char) c; break;
        }
    }
    return out;
}

static int cmd_plan(Options& o) {
    if (o.model.empty()) {
        NYALA_LOG("error: plan needs -m MODEL.gguf");
        return 2;
    }
    if (o.explicit_placement && !o.fit) {
        NYALA_LOG("note: explicit placement flags are set; plan shows the manual settings");
    }
    if (!apply_plan(o)) return 1;
    const AutoPlan& p = o.plan;
    const char* tile = o.vae_tiling > 0 ? "on" : (o.vae_tiling == 0 ? "off" : "auto (>2.5 MP)");
    if (o.json) {
        printf("{\"model\":\"%s\",\"plan\":%s,\"image\":{\"attention\":\"%s\",\"vae_tiling\":\"%s\",\"idle_ttl_s\":%d},\"threads\":%d,\"batch\":%d}", esc_json(o.model).c_str(), plan_json(p).c_str(),
               esc_json(o.image_attn).c_str(), tile, o.image_idle_ttl, o.threads, o.batch);
        return 0;
    }
    printf("Nyala plan\n");
    printf("  model      %s\n", o.model.c_str());
    printf("  mode       %s\n", p.mode.c_str());
    printf("  device     %s\n", p.device.c_str());
    if (p.gpu) {
        printf("  placement  %d/%d layer units on GPU, %d/%d expert layers on CPU\n", p.n_gpu_layers, p.n_units, p.n_cpu_moe, p.n_layer);
        printf("  kv cache   %s / %s\n", p.kv_k.c_str(), p.kv_v.c_str());
        printf("  context    %d\n", p.ctx);
        printf("  memory     weights %.0f MiB; est GPU weights %.0f MiB + KV %.0f MiB; spare %.0f MiB\n", p.weights_bytes / 1048576.0, p.est_gpu_weights / 1048576.0,
               p.est_gpu_kv / 1048576.0, p.spare_bytes / 1048576.0);
    } else {
        printf("  placement  CPU only, context %d, kv cache %s / %s\n", p.ctx, p.kv_k.c_str(), p.kv_v.c_str());
    }
    printf("  runtime    threads %d, batch %d, flash attention %s, speculative drafts %d (n-gram)\n", o.threads, o.batch, o.flash_attn ? "on" : "off", o.spec);
    printf("  image      attention %s, VAE tiling %s, idle unload %d s\n", o.image_attn.c_str(), tile, o.image_idle_ttl);
    printf("  reason     %s\n", p.reason.c_str());
    return 0;
}

static std::string tune_score_json(const TextProbeResult& r, double score) {
    char b[224];
    snprintf(b, sizeof(b), "{\"ok\":%s,\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"score\":%.2f,\"prompt_tokens\":%d,\"gen_tokens\":%d,\"error\":\"", r.ok ? "true" : "false", r.prefill_tps,
             r.decode_tps, score, r.prompt_tokens, r.gen_tokens);
    return std::string(b) + esc_json(r.error) + "\"}";
}

// Benchmark every compatible text engine for this hardware + model + plan +
// workload and save the winner in the experience store (issue #59).
static int cmd_tune(Options& o) {
    if (o.tune_image) {
        ImageTuneOptions io;
        io.recipe = o.model;
        io.models_dir = o.models_dir;
        io.sd_dir = o.sd_dir;
        io.ggml_dir = o.ggml_dir;
        io.device = o.device;
        io.threads = o.threads;
        io.json = o.json;
        if (!o.tune_attn.empty()) {
            std::string list = o.tune_attn;
            size_t pos = 0;
            while (pos <= list.size()) {
                const size_t comma = list.find(',', pos);
                const std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!item.empty()) io.candidates.push_back(item);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        if (!o.tune_opt.empty()) {
            if (o.tune_opt == "off" || o.tune_opt == "none") {
                io.tune_opts = false;
            } else if (o.tune_opt != "all") {
                std::string list = o.tune_opt;
                size_t pos = 0;
                while (pos <= list.size()) {
                    const size_t comma = list.find(',', pos);
                    const std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                    if (!item.empty()) io.opt_specs.push_back(item);
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }
        }
        return cmd_tune_image(io);
    }
    if (o.model.empty()) {
        NYALA_LOG("error: tune needs -m MODEL.gguf");
        return 2;
    }
    if (!selection_workload_valid(o.workload)) {
        NYALA_LOG("error: --workload takes auto, chat, long or even");
        return 2;
    }
    if (!apply_plan(o)) return 1;
    std::string dev = o.device;
    if (o.plan.device == "CPU") dev = "cpu";
    const std::string hw = hw_fingerprint(o.ggml_dir, dev, o.threads);
    const std::string workload = selection_workload(o.workload);
    const std::string exe = find_llama_server_path(o.ggml_dir, o.llama_server);
    // Same-model Ollama candidate: explicit --ollama-model or GGUF metadata match.
    OllamaMatch om;
    const std::string ourl = ollama_default_url(o.ollama_url);
    if (!o.ollama_model.empty()) {
        OllamaInfo oi = ollama_discover(ourl);
        if (!oi.reachable) {
            om.error = "Ollama not reachable at " + ourl + (oi.error.empty() ? "" : ": " + oi.error);
        } else {
            std::string want = o.ollama_model;
            bool found_name = false;
            for (const auto& m : oi.models)
                if (m == want) found_name = true;
            if (!found_name && want.find(':') == std::string::npos) {
                for (const auto& m : oi.models)
                    if (m == want + ":latest") {
                        want += ":latest";
                        found_name = true;
                    }
            }
            if (!found_name) {
                om.error = "Ollama has no model '" + o.ollama_model + "'";
            } else {
                om.found = true;
                om.url = oi.url;
                om.port = oi.port;
                om.version = oi.version;
                om.model = want;
                om.reason = "explicit --ollama-model " + want;
            }
        }
    } else {
        GgufSignature sig;
        std::string serr;
        if (!gguf_signature(o.model, sig, serr)) om.error = serr;
        else om = ollama_match_model(ourl, sig);
    }
    const bool om_found = om.found;
    const std::string om_tag = om_found ? ("ollama=" + om.model + "@" + om.url + "@" + om.version) : std::string();
    const TextSelectKey key = make_text_select_key(o.models_dir, o.model, hw, o.plan, o.batch, o.threads, workload, o.ggml_dir, o.llama_server, om_tag);
    const int ctx = o.ctx > 0 ? o.ctx : (o.plan.ctx >= 256 ? o.plan.ctx : 4096);

    TextProbeOptions po;
    po.ggml_dir = o.ggml_dir;
    po.device = dev;
    po.model = o.model;
    po.threads = o.threads;
    po.ctx = ctx;
    po.batch = o.batch;
    po.n_gpu_layers = o.n_gpu_layers;
    po.n_cpu_moe = o.n_cpu_moe;
    po.kv_type_k = o.kv_type_k;
    po.kv_type_v = o.kv_type_v;
    po.kv_rot = o.kv_rot;
    po.flash_attn = o.flash_attn != 0;
    po.op_offload = o.op_offload;
    po.workload = workload;
    NYALA_LOG("[tune] built-in engine: loading and benchmarking %s", o.model.c_str());
    TextProbeResult rn = probe_nyala_text(po, 12);

    TextProbeResult rl;
    if (exe.empty()) {
        rl.ok = false;
        rl.error = "llama-server.exe not found (pass --llama-server PATH or place it in runtime/llama/)";
    } else {
        std::string root = o.models_dir;
        for (char& c : root)
            if (c == '\\') c = '/';
        CreateDirectoryA(root.c_str(), nullptr);
        const std::string cache = root + "/.cache";
        CreateDirectoryA(cache.c_str(), nullptr);
        LlamaLaunch l;
        l.exe = exe;
        l.model = o.model;
        l.model_id = path_basename(o.model);
        l.log_path = cache + "/llama-tune.log";
        l.ctx = ctx;
        l.threads = o.threads;
        l.batch = o.batch;
        int ngl = 99;
        if (o.device == "cpu") ngl = 0;
        else if (o.plan.n_units > 0 && o.plan.n_gpu_layers >= o.plan.n_units) ngl = 99;
        else if (o.n_gpu_layers >= 0) ngl = std::max(0, o.n_gpu_layers - 1);
        int ncmoe = o.plan.n_cpu_moe > 0 ? o.plan.n_cpu_moe : o.n_cpu_moe;
        if (o.plan.n_layer > 0 && ncmoe > o.plan.n_layer) ncmoe = o.plan.n_layer;
        l.ngl = ngl;
        l.ncmoe = ncmoe < 0 ? 0 : ncmoe;
        l.kv_k = ggml_type_name(o.kv_type_k);
        l.kv_v = ggml_type_name(o.kv_type_v);
        l.flash_attn = o.flash_attn != 0;
        NYALA_LOG("[tune] llama.cpp engine: starting and benchmarking %s", exe.c_str());
        rl = probe_llama_text(l, 12, workload);
        rl.load_ok = rl.load_ok || rl.ok;
    }

    TextProbeResult ro;
    if (om_found) {
        NYALA_LOG("[tune] Ollama engine: benchmarking %s (%s)", om.model.c_str(), om.reason.c_str());
        ro = probe_ollama_model(om.url, om.model, 12, probe_prompt_text_for(workload, ctx, 12));
    } else {
        ro.ok = false;
        ro.error = om.error.empty() ? "no matching Ollama model" : om.error;
    }

    TextSelection sel;
    sel.workload = workload;
    sel.nyala.ok = rn.ok;
    sel.nyala.prefill_tps = rn.prefill_tps;
    sel.nyala.decode_tps = rn.decode_tps;
    sel.nyala.error = rn.error;
    sel.llama.ok = rl.ok;
    sel.llama.prefill_tps = rl.prefill_tps;
    sel.llama.decode_tps = rl.decode_tps;
    sel.llama.error = rl.error;
    sel.ollama.ok = ro.ok;
    sel.ollama.prefill_tps = ro.prefill_tps;
    sel.ollama.decode_tps = ro.decode_tps;
    sel.ollama.error = ro.error;
    sel.nyala.score = rn.ok ? selection_score(rn.prefill_tps, rn.decode_tps, workload) : 0.0;
    sel.llama.score = rl.ok ? selection_score(rl.prefill_tps, rl.decode_tps, workload) : 0.0;
    sel.ollama.score = ro.ok ? selection_score(ro.prefill_tps, ro.decode_tps, workload) : 0.0;
    sel.nyala.updated = sel.llama.updated = sel.ollama.updated = (double) time(nullptr);
    sel.updated = sel.nyala.updated;
    sel.failed_nyala = !rn.load_ok;
    sel.failed_llama = !rl.load_ok;
    sel.failed_ollama = false;
    sel.basis = "bench";
    sel.source = "bench";
    // Select the highest-scoring qualified engine; challengers must beat the
    // built-in engine by the switch margin. If built-in fails, choose the best
    // remaining engine.
    sel.engine = "nyala";
    double best_score = rn.ok ? sel.nyala.score : 0.0;
    if (rl.ok && (!rn.ok || sel.llama.score > sel.nyala.score * (1.0 + engine_switch_margin())) && sel.llama.score > best_score) {
        sel.engine = "llama";
        best_score = sel.llama.score;
    }
    if (ro.ok && (!rn.ok || sel.ollama.score > sel.nyala.score * (1.0 + engine_switch_margin())) && sel.ollama.score > best_score) {
        sel.engine = "ollama";
        best_score = sel.ollama.score;
    }
    if (!rn.ok && !rl.ok && !ro.ok) sel.engine = "nyala";
    char rb[1024];
    const int probe_tokens = rn.ok ? rn.prompt_tokens : (rl.ok ? rl.prompt_tokens : (ro.ok ? ro.prompt_tokens : 0));
    if (rn.ok && rl.ok) {
        snprintf(rb, sizeof(rb), "benchmark (%s, probe %d tokens): built-in %.1f tok/s prefill, %.1f tok/s decode (score %.1f); llama.cpp %.1f prefill, %.1f decode (score %.1f)", workload.c_str(), rn.prompt_tokens,
                 rn.prefill_tps, rn.decode_tps, sel.nyala.score, rl.prefill_tps, rl.decode_tps, sel.llama.score);
    } else if (rn.ok) {
        snprintf(rb, sizeof(rb), "benchmark (%s, probe %d tokens): built-in %.1f tok/s prefill, %.1f tok/s decode (score %.1f); llama.cpp failed: %s", workload.c_str(), rn.prompt_tokens,
                 rn.prefill_tps, rn.decode_tps, sel.nyala.score, rl.error.substr(0, 120).c_str());
    } else if (rl.ok) {
        snprintf(rb, sizeof(rb), "benchmark (%s, probe %d tokens): llama.cpp %.1f prefill, %.1f decode (score %.1f); built-in failed: %s", workload.c_str(), rl.prompt_tokens,
                 rl.prefill_tps, rl.decode_tps, sel.llama.score, rn.error.substr(0, 120).c_str());
    } else {
        snprintf(rb, sizeof(rb), "benchmark failed for local engines; built-in: %s; llama.cpp: %s", rn.error.substr(0, 120).c_str(), rl.error.substr(0, 120).c_str());
    }
    std::string reason = rb;
    if (om_found && ro.ok) {
        snprintf(rb, sizeof(rb), "; Ollama %s (%s): %.1f prefill, %.1f decode (score %.1f)", om.model.c_str(), om.reason.c_str(), ro.prefill_tps, ro.decode_tps, sel.ollama.score);
        reason += rb;
    } else if (om_found) {
        snprintf(rb, sizeof(rb), "; Ollama %s probe failed: %s", om.model.c_str(), ro.error.substr(0, 120).c_str());
        reason += rb;
    }
    if (probe_tokens > 0 && reason.find("probe ") == std::string::npos) {
        snprintf(rb, sizeof(rb), " [probe %d tokens]", probe_tokens);
        reason += rb;
    }
    sel.reason = reason;
    const bool any_ok = rn.ok || rl.ok || ro.ok;
    if (any_ok) experience_text_save(key, sel);
    std::string ollama_json = "null";
    if (om_found) {
        ollama_json = std::string("{\"model\":\"") + esc_json(om.model) + "\",\"url\":\"" + esc_json(om.url) + "\",\"match\":\"" + esc_json(om.reason) + "\",\"result\":" + tune_score_json(ro, sel.ollama.score) + "}";
    }
    if (o.json) {
        printf("{\"model\":\"%s\",\"workload\":\"%s\",\"cache\":\"%s\",\"choice\":\"%s\",\"reason\":\"%s\",\"nyala\":%s,\"llama\":%s,\"ollama\":%s}\n", esc_json(o.model).c_str(),
               workload.c_str(), esc_json(experience_path_of(o.models_dir)).c_str(), sel.engine.c_str(), esc_json(sel.reason).c_str(), tune_score_json(rn, sel.nyala.score).c_str(),
               tune_score_json(rl, sel.llama.score).c_str(), ollama_json.c_str());
    } else {
        printf("Nyala tune (text engines, workload=%s)\n", workload.c_str());
        if (rn.ok) printf("  built-in  prefill %.1f tok/s, decode %.1f tok/s, score %.1f (probe %d prompt tokens)\n", rn.prefill_tps, rn.decode_tps, sel.nyala.score, rn.prompt_tokens);
        else printf("  built-in  failed: %s\n", rn.error.c_str());
        if (rl.ok) printf("  llama.cpp prefill %.1f tok/s, decode %.1f tok/s, score %.1f (probe %d prompt tokens)\n", rl.prefill_tps, rl.decode_tps, sel.llama.score, rl.prompt_tokens);
        else printf("  llama.cpp failed: %s\n", rl.error.c_str());
        if (om_found && ro.ok) printf("  ollama    prefill %.1f tok/s, decode %.1f tok/s, score %.1f (probe %d prompt tokens, model %s, %s)\n", ro.prefill_tps, ro.decode_tps, sel.ollama.score, ro.prompt_tokens, om.model.c_str(), om.reason.c_str());
        else printf("  ollama    unavailable: %s\n", (om_found ? ro.error : om.error).c_str());
        printf("  choice    %s\n", sel.engine.c_str());
        printf("  reason    %s\n", sel.reason.c_str());
        if (any_ok) printf("  saved     %s\n", experience_path_of(o.models_dir).c_str());
    }
    return any_ok ? 0 : 1;
}

int main(int argc, char** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    ggml_time_init();
    // Silence loader/repack messages from the prebuilt ggml runtime unless asked.
    if (!getenv("NYALA_GGML_LOG")) ggml_log_set(quiet_log, nullptr);

    Options o;
    if (!parse_args(argc, argv, o)) return 2;
    if (o.ggml_dir.empty()) o.ggml_dir = default_ggml_dir(argv[0]);
    if (o.threads <= 0) o.threads = physical_cpu_cores();
    if (o.threads < 1) o.threads = 1;
    if (o.threads > 64) o.threads = 64;

    if (o.cmd.empty() || o.cmd == "help") {
        print_usage();
        return o.cmd.empty() ? 2 : 0;
    }
    if (o.cmd == "version") {
        printf("nyala %s\n", version());
        return 0;
    }
    if (o.cmd == "devices") return cmd_devices(o);
    if (o.cmd == "info") return cmd_info(o);
    if (o.cmd == "pull") {
        if (o.extra.empty()) return cmd_pull("", o.models_dir, o.dry_run);
        if (o.extra.size() != 1) {
            NYALA_LOG("error: usage: nyala pull <text-model|recipe|hf://user/repo:QUANT|URL> [--dry-run]");
            return 2;
        }
        return cmd_pull(o.extra[0], o.models_dir, o.dry_run);
    }
    if (o.cmd == "models") return cmd_models(o.models_dir, o.json);
    if (o.cmd == "import") {
        if (o.extra.size() != 1) {
            NYALA_LOG("error: usage: nyala import PATH.gguf [--name NAME]");
            return 2;
        }
        return cmd_import(o.extra[0], o.import_name, o.models_dir, o.json);
    }
    if (o.cmd == "dedupe") {
        if (!o.extra.empty()) {
            NYALA_LOG("error: usage: nyala dedupe [--apply] [--models] [--runtime] [--json]");
            return 2;
        }
        return cmd_dedupe(o.models_dir, o.ggml_dir, o.sd_dir, o.dedupe_models, o.dedupe_runtime, o.dedupe_apply, o.json);
    }
    if (o.cmd == "plan") return cmd_plan(o);
    if (o.cmd == "tune") return cmd_tune(o);
    if (o.cmd == "engines") return cmd_engines(o.models_dir, o.sd_dir, o.ggml_dir, o.llama_server, o.ollama_url, o.json);
    if (o.cmd == "image" || o.cmd == "img") {
        ImageCliOptions io;
        io.recipe = o.model;
        io.prompt = o.prompt;
        io.negative = o.negative;
        io.output = o.output_path;
        io.init_image = o.init_image;
        io.mask_image = o.mask_image;
        io.width = o.image_w;
        io.height = o.image_h;
        io.steps = o.image_steps;
        io.seed = (int) o.samp.seed;
        io.cfg_scale = o.cfg_scale;
        io.strength = o.strength;
        io.models_dir = o.models_dir;
        io.sd_dir = o.sd_dir;
        io.attn = o.image_attn;
        io.vae_tiling = o.vae_tiling;
        io.ggml_dir = o.ggml_dir;
        io.device = o.device;
        io.threads = o.threads;
        io.image_opt = o.image_opt;
        io.linear = o.image_linear;
        io.cache_mode = o.image_cache_mode;
        io.cache_option = o.image_cache_option;
        io.low_vram = o.image_low_vram;
        io.max_vram = o.image_max_vram;
        return cmd_image(io);
    }

    if (o.cmd == "serve") {
        if (o.model.empty()) {
            NYALA_LOG("error: serve needs -m MODEL.gguf or an Ollama model name");
            return 2;
        }
        if (!o.spec_model.empty()) NYALA_LOG("warning: --spec-model is not used by serve (use --spec for n-gram speculation)");
        FILE* mf = fopen(o.model.c_str(), "rb");
        const bool local_model = mf != nullptr;
        if (mf) fclose(mf);
        if (!local_model && (o.text_backend == "nyala" || o.text_backend == "llama")) {
            NYALA_LOG("error: model file not found: %s (--text-backend %s needs a local GGUF file)", o.model.c_str(), o.text_backend.c_str());
            return 1;
        }
        // An Ollama model name has no local GGUF to plan for; serve_engine_select
        // discovers the model and starts the external engine. A local GGUF with
        // --text-backend ollama is paired with an Ollama model (auto-match or
        // --ollama-model) and does not need the local planner either.
        if (local_model && o.text_backend != "ollama") {
            if (!apply_plan(o)) return 1;
        }
        ServeOptions so;
        so.ggml_dir = o.ggml_dir;
        so.device = o.device;
        so.model = o.model;
        so.host = o.host;
        so.port = o.port;
        so.threads = o.threads;
        so.ctx = o.ctx;  // 0 = auto-fit (resolved by serve_run)
        so.batch = o.batch;
        so.flash_attn = (o.flash_attn != 0);
        so.op_offload = o.op_offload;
        so.n_gpu_layers = o.n_gpu_layers;
        so.n_cpu_moe = o.n_cpu_moe;
        so.kv_type_k = o.kv_type_k;
        so.kv_type_v = o.kv_type_v;
        so.kv_rot = o.kv_rot;
        so.prefix_cache = o.prefix_cache;
        so.spec = o.spec;
        so.spec_set = o.spec_set;
        so.spec_min_match = o.spec_min_match;
        so.spec_min_match_set = o.spec_min_match_set;
        so.models_dir = o.models_dir;
        so.sd_dir = o.sd_dir;
        so.image_idle_ttl = o.image_idle_ttl;
        so.image_attn = o.image_attn;
        so.image_opt = o.image_opt;
        so.image_low_vram = o.image_low_vram;
        so.image_max_vram = o.image_max_vram;
        so.image_linear = o.image_linear;
        so.image_cache_mode = o.image_cache_mode;
        so.image_cache_option = o.image_cache_option;
        so.plan = o.plan;
        so.text_backend = o.text_backend;
        so.llama_server = o.llama_server;
        so.ollama_url = o.ollama_url;
        so.ollama_model = o.ollama_model;
        so.workload = o.workload;
        so.engine_bench = o.engine_bench;
        return serve_run(so);
    }
    if (o.cmd != "generate" && o.cmd != "gen" && o.cmd != "bench") {
        NYALA_LOG("error: unknown command '%s'", o.cmd.c_str());
        print_usage();
        return 2;
    }
    if (o.text_backend != "auto" || !o.llama_server.empty() || !o.ollama_url.empty() || !o.ollama_model.empty()) NYALA_LOG("warning: --text-backend/--llama-server/--ollama-url/--ollama-model apply to serve/tune (ignored for %s)", o.cmd.c_str());
    if (o.workload != "auto" || o.engine_bench != "auto") NYALA_LOG("warning: --workload/--engine-bench apply to serve and tune (ignored for %s)", o.cmd.c_str());
    if (o.model.empty()) {
        NYALA_LOG("error: -m MODEL.gguf is required");
        return 2;
    }
    if (o.prompt.empty() && o.cmd != "bench") {
        NYALA_LOG("error: -p PROMPT is required");
        return 2;
    }
    if (!apply_plan(o)) return 1;

    const bool bench_mode = o.cmd == "bench";
    if (bench_mode && o.samp.temp <= 0.0f) o.samp.temp = 0.0f;  // greedy by default for benchmarks

    Loaded L;
    const bool is_auto = (o.device == "auto");
    if (!load_everything(L, o, o.device)) {
        if (is_auto) {
            NYALA_LOG("auto device failed (%s); retrying on CPU", L.err.c_str());
            if (!load_everything(L, o, "cpu")) {
                NYALA_LOG("error: %s", L.err.c_str());
                return 1;
            }
        } else {
            NYALA_LOG("error: %s", L.err.c_str());
            return 1;
        }
    }

    if (!bench_mode) NYALA_LOG("[load] %s | %s | device=%s", model_summary(L.model).c_str(), version(), ggml_backend_dev_name(L.env.dev));
    if (!bench_mode) print_mem_line(L);

    // Optional draft model for greedy speculation (CLI generate/bench only).
    Loaded D;
    Loaded* draft = nullptr;
    if (!o.spec_model.empty() && o.spec > 0 && o.samp.temp <= 0.0f) {
        Options od = o;
        od.model = o.spec_model;
        od.ctx = L.eng.n_ctx;
        od.n_gpu_layers = -1;  // all draft layers on GPU when it fits
        od.n_cpu_moe = 0;
        od.kv_type_k = GGML_TYPE_F16;
        od.kv_type_v = GGML_TYPE_F16;
        od.kv_rot = 0;
        bool dok = load_everything(D, od, o.device);
        if (!dok && o.device != "cpu") dok = load_everything(D, od, "cpu");
        if (dok) {
            bool vocab_ok = D.tok.n_vocab == L.tok.n_vocab;
            if (vocab_ok) {
                for (int i = 0; i < L.tok.n_vocab; ++i) {
                    if (D.tok.piece(i, true) != L.tok.piece(i, true)) {
                        vocab_ok = false;
                        break;
                    }
                }
            }
            if (!vocab_ok) {
                NYALA_LOG("error: --spec-model must use the same vocabulary as the target model");
                free_everything(D);
                free_everything(L);
                return 1;
            }
            draft = &D;
            NYALA_LOG("[spec] draft model %s | device=%s | ctx=%d", model_summary(D.model).c_str(), ggml_backend_dev_name(D.env.dev), D.eng.n_ctx);
        } else {
            NYALA_LOG("warning: --spec-model could not be loaded (%s); continuing without a draft model", D.err.c_str());
        }
    }

    int rc = 0;
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    rc = run_generation(L, o, bench_mode, draft);

    if (draft) free_everything(D);
    free_everything(L);
    return rc;
}
