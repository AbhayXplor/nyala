// nyala.h - core declarations for the nyala inference runtime.
// Part of the nyala project. Apache-2.0 licensed (see LICENSE).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"  // reused only for the vocabulary/tokenizer and chat templates

namespace nyala {

const char* version();

double now_ms();

#define NYALA_LOG(...)                  \
    do {                                 \
        fprintf(stderr, __VA_ARGS__);    \
        fprintf(stderr, "\n");           \
        fflush(stderr);                  \
    } while (0)

// ---------------------------------------------------------------------------
// Backend environment (ggml backends loaded from dynamic libraries)
// ---------------------------------------------------------------------------
struct DeviceInfo {
    std::string name;
    std::string desc;
    int type = 0;
    size_t free_mem = 0;
    size_t total_mem = 0;
    bool async = false;
    bool host_buffer = false;
    bool mmap_support = false;
};

struct GgmlEnv {
    std::string ggml_dir;
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t backend = nullptr;      // main compute backend (GPU when available/chosen)
    ggml_backend_t cpu_backend = nullptr;  // fallback backend for the scheduler (may equal backend)
    ggml_backend_dev_t cpu_dev = nullptr;  // CPU device (always present)
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    bool gpu = false;
    int n_threads = 8;
    // Persistent CPU thread pool (attached through ggml-cpu proc addresses).
    // Without it ggml creates and destroys a thread pool on every graph compute.
    ggml_threadpool_t pool = nullptr;
    void* pool_free_fn = nullptr;
};

std::string default_ggml_dir(const char* argv0);
std::vector<DeviceInfo> env_list_devices();
bool env_init(GgmlEnv& env, const std::string& dir, const std::string& device, int n_threads, std::string& err);
void env_free(GgmlEnv& env);

// ---------------------------------------------------------------------------
// Model: GGUF loading + hyper-parameters
// ---------------------------------------------------------------------------
enum class Arch {
    UNKNOWN,
    QWEN3,       // qwen3: dense transformer (RMSNorm, GQA, QK-norm, RoPE, SwiGLU)
    GRANITE_MOE, // granitemoe: MoE transformer with residual/embedding/logit scales
    LLAMA,       // llama: dense transformer (RMSNorm, GQA, RoPE NORM, optional rope_freqs/biases, SwiGLU)
    QWEN2,       // qwen2: dense transformer (RMSNorm, GQA, q/k/v biases, RoPE NEOX, SwiGLU)
    QWEN3_MOE,   // qwen3moe: Qwen3 attention (QK-norm, RoPE NEOX) + MoE FFN (no shared expert)
    GEMMA3,      // gemma3: QK-norm, GeGLU, 4 norms per layer, sliding-window pattern
    OPENAI_MOE,  // gpt-oss: MXFP4 MoE, attention sinks, SWA window, YaRN RoPE, swiglu_oai
    GEMMA2,      // gemma2: GeGLU, sandwich norms, logit softcapping, sliding-window pattern
    OLMO2,       // olmo2: QK norm, post norms, no pre-FFN norm, RoPE NEOX
};

const char* arch_name(Arch a);

struct HParams {
    Arch arch = Arch::UNKNOWN;
    std::string arch_str;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_vocab = 0;
    uint32_t head_dim = 0;     // Q/K head size
    uint32_t head_dim_v = 0;   // V head size
    uint32_t n_ctx_train = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    uint32_t n_rot = 0;
    int rope_type = GGML_ROPE_TYPE_NORMAL;
    float rms_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    float rope_freq_scale = 1.0f;
    float attn_scale = 0.0f;       // 0 => 1/sqrt(head_dim)
    float embedding_scale = 0.0f;  // 0 => none
    float residual_scale = 0.0f;   // 0 => none
    float logit_scale = 0.0f;      // 0 => none (else divide logits by this)
    // Gemma 3 sliding-window attention: every swa_pattern-th layer is global;
    // the others attend only to the last swa_window positions.
    uint32_t swa_window = 0;
    uint32_t swa_pattern = 6;
    float rope_freq_base_swa = 10000.0f;  // RoPE base of sliding-window layers
    // Additional RoPE parameters (GPT-OSS YaRN: ext_factor > 0 enables the
    // YaRN extrapolation with the built-in mscale = 1 + 0.1*ln(1/freq_scale)).
    int rope_n_ctx_orig = 0;
    float rope_ext_factor = 0.0f;
    float rope_attn_factor = 1.0f;
    float rope_beta_fast = 32.0f;
    float rope_beta_slow = 1.0f;

    // Feature flags shared by the generic layer builder. Set per architecture
    // from GGUF metadata/tensors in model.cpp; the layer code only reads flags.
    bool f_attn_norm = true;       // pre-attention RMS norm (olmo2 has none)
    bool f_qk_norm = false;        // per-head RMS norm on Q/K (qwen3, gemma3)
    bool f_qk_norm_full = false;   // RMS norm over the whole Q/K projection (olmo2)
    bool f_geglu = false;          // GeGLU (tanh) FFN instead of SwiGLU
    bool f_post_attn_norm = false; // sandwich: norm attention output before residual add
    bool f_post_ffn_norm = false;  // sandwich: norm FFN output before residual add
    float attn_logit_softcap = 0.0f;   // gemma2: cap * tanh(qk / cap) on attention logits
    float final_logit_softcap = 0.0f;  // gemma2: cap * tanh(logits / cap) on output logits

    bool is_swa(uint32_t il) const { return has_swa() && (il % swa_pattern) != (swa_pattern - 1); }
    bool has_swa() const { return swa_window > 0 && swa_pattern > 1; }

    uint32_t kv_heads() const { return n_head_kv ? n_head_kv : n_head; }
    uint32_t kv_embd() const { return kv_heads() * head_dim_v; }
    float kq_scale() const {
        return attn_scale != 0.0f ? attn_scale : 1.0f / std::sqrt((float) head_dim);
    }
};

struct Model {
    GgmlEnv* env = nullptr;
    HParams hp;
    std::string path;  // first shard
    ggml_context* wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;         // GPU weights (GPU mode) or all CPU weights (CPU mode)
    ggml_backend_buffer_t wbuf_cpu = nullptr;     // CPU weights in GPU mode (partial offload)
    ggml_backend_buffer_t wbuf_repack = nullptr;  // CPU: weights in CPU_REPACK layout
    std::unordered_map<std::string, ggml_tensor*> w;
    size_t weight_bytes = 0;
    size_t buffer_bytes = 0;
    size_t repack_bytes = 0;
    size_t gpu_bytes = 0;  // weights placed on the GPU device
    size_t cpu_bytes = 0;  // weights placed on the CPU (incl. repacked)

    // Partial offload controls (set before model_load).
    int n_gpu_layers = -1;  // -1 = all layer units (blocks + output head); 0 = CPU only
    int n_cpu_moe = 0;      // first N layers keep routed expert tensors on CPU
    int n_cpu_moe_eff = 0;  // effective value after clamping
    int gpu_layers_eff = 0; // effective number of GPU layer units
    std::vector<int> layer_dev;  // per layer: 1 = GPU weights, 0 = CPU weights
    int head_dev = 0;            // output head / output_norm device (1 = GPU)
    double load_ms = 0.0;
    double load_copy_ms = 0.0;

    ggml_tensor* get(const std::string& name) const;
    ggml_tensor* require(const std::string& name) const;
    ggml_tensor* blk(int il, const char* suffix) const;
};

std::vector<std::string> gguf_discover_shards(const std::string& path);
bool gguf_total_tensor_bytes(const std::vector<std::string>& shards, size_t& total, std::string& err);
// Structural GGUF metadata used to match a local model with an Ollama model
// (architecture, tensor shape and quantization file type; no weight hashing).
struct GgufSignature {
    std::string arch;
    uint32_t block_count = 0;
    uint32_t embedding_length = 0;
    uint32_t feed_forward_length = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    uint32_t key_length = 0;
    uint32_t value_length = 0;
    uint32_t context_length = 0;
    int file_type = -1;  // GGUF general.file_type (15 = Q4_K_M)
};
bool gguf_signature(const std::string& path, GgufSignature& out, std::string& err);
bool model_load(Model& m, GgmlEnv& env, const std::string& path, std::string& err);
void model_free(Model& m);
// Largest KV context (multiple of 256, max 32768) that fits in free device memory.
int model_auto_ctx(const Model& m, const GgmlEnv& env, ggml_type kv_type_k = GGML_TYPE_F16, ggml_type kv_type_v = GGML_TYPE_F16);
// Parse a KV cache type name (f16, q8_0, q4_0). Returns false for unsupported names.
bool kv_type_from_name(const std::string& s, ggml_type& out);

// Auto-fit planner: reads only the GGUF directory (no weights) and chooses
// GPU placement, KV type and context to fit a device memory budget.
struct FitOptions {
    size_t max_vram_bytes = 0;           // cap on the device budget; 0 = use free device memory
    size_t margin_bytes = 512ull << 20;  // headroom for compute buffers and fragmentation
    int ctx = 4096;                      // requested context; 0 = grow into spare budget
    ggml_type kv_k = GGML_TYPE_F16;
    ggml_type kv_v = GGML_TYPE_F16;
    int n_gpu_layers = -1;               // upper bound; -1 = all layer units
    int n_cpu_moe = 0;                   // lower bound for routed experts kept on CPU
};
struct FitPlan {
    bool ok = false;
    bool gpu = false;  // false = CPU device, no GPU placement needed
    int n_gpu_layers = 0;
    int n_cpu_moe = 0;
    int ctx = 4096;
    ggml_type kv_k = GGML_TYPE_F16;
    ggml_type kv_v = GGML_TYPE_F16;
    size_t budget_bytes = 0;  // usable budget after margin
    size_t free_bytes = 0;
    size_t weights_bytes = 0;
    size_t est_gpu_weights = 0;
    size_t est_gpu_kv = 0;
    size_t spare_bytes = 0;
    int n_units = 0;     // total layer units (blocks + output head)
    int n_layer = 0;     // transformer blocks
    bool full_gpu = false;  // all layer units on the GPU
    std::string note;
};
bool model_fit_plan(const std::string& path, const GgmlEnv& env, const FitOptions& opt, FitPlan& plan, std::string& err);

// Result of automatic planning: what Nyala chose for this model and device,
// and why. Printed by `nyala plan` and included in GET /v1/system.
struct AutoPlan {
    std::string mode = "manual";  // auto | fit | manual
    std::string device;           // ggml device name (or a device string in manual mode)
    bool gpu = false;
    bool fallback = false;        // GPU unavailable or too small; using CPU
    int n_gpu_layers = 0;
    int n_units = 0;
    int n_cpu_moe = 0;
    int n_layer = 0;
    int ctx = 0;
    int batch = 256;              // prefill batch chosen by the planner
    std::string kv_k = "f16";
    std::string kv_v = "f16";
    size_t weights_bytes = 0;
    size_t est_gpu_weights = 0;
    size_t est_gpu_kv = 0;
    size_t spare_bytes = 0;
    std::string reason;  // short human-readable explanation
    std::string note;    // detailed planner line
};
// JSON object for an AutoPlan (no trailing newline).
std::string plan_json(const AutoPlan& p);

// ---------------------------------------------------------------------------
// Automatic engine selection, persistent experience store and engine probes
// (auto.cpp). The store learns which compatible engine and methods work best
// for a given hardware + model + plan + workload and reuses them without
// benchmarking again.
// ---------------------------------------------------------------------------
struct Tokenizer;
struct Engine;
struct EngineScore {
    bool ok = false;  // benchmark produced valid numbers
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double score = 0.0;  // workload-weighted harmonic throughput
    std::string error;
    double updated = 0.0;
};
struct TextSelection {
    std::string engine = "nyala";    // nyala | llama | ollama
    std::string source = "default";  // this run: cache | bench | heuristic | fallback | forced | recovered | external
    std::string basis = "default";   // stored cause: bench | heuristic | fallback | forced | recovered | external
    std::string reason;
    std::string workload = "chat";
    EngineScore nyala, llama, ollama;
    bool failed_nyala = false;  // known incompatible or quarantined
    bool failed_llama = false;
    bool failed_ollama = false;
    int fail_nyala = 0;
    int fail_llama = 0;
    int fail_ollama = 0;
    double updated = 0.0;
};
struct TextSelectKey {
    std::string models_dir;
    std::string model_path;
    std::string hw;
    std::string plan;
    std::string workload = "chat";
    std::string version;  // nyala exe + llama-server fingerprints
    std::string key;
};
std::string selection_workload(const std::string& requested);  // auto/empty -> chat
bool selection_workload_valid(const std::string& requested);
double selection_score(double prefill_tps, double decode_tps, const std::string& workload);
double engine_switch_margin();  // challenger must beat the built-in engine by this fraction
std::string plan_fingerprint(const AutoPlan& p, int batch, int threads);
std::string hw_fingerprint(const std::string& ggml_dir, const std::string& device, int threads);
std::string model_fingerprint(const std::string& model_path);
std::string nyala_fingerprint();
std::string find_llama_server_path(const std::string& ggml_dir, const std::string& explicit_path);
std::string llama_server_fingerprint(const std::string& exe);
std::string path_basename(const std::string& path);
TextSelectKey make_text_select_key(const std::string& models_dir, const std::string& model_path, const std::string& hw, const AutoPlan& plan, int batch,
                                   int threads, const std::string& workload, const std::string& ggml_dir, const std::string& llama_explicit,
                                   const std::string& ollama_tag = "");
TextSelectKey make_ollama_select_key(const std::string& models_dir, const std::string& url, const std::string& model, const std::string& ollama_version,
                                     const std::string& hw, const std::string& workload);
bool experience_text_load(const TextSelectKey& k, TextSelection& out);
bool experience_text_save(const TextSelectKey& k, const TextSelection& sel);
std::string text_selection_json(const TextSelection& s);
std::string experience_path_of(const std::string& models_dir);

// Image selection experience (same store, "image" array): chosen attention
// kernel, kernels that failed on this hardware, and a learned VAE tiling
// threshold.
struct ImageAttnScore {
    std::string attn;
    bool ok = false;
    double ms = 0.0;
    std::string error;
};
// Execution option result: sd-server --linear-type and/or step-cache mode.
struct ImageOptScore {
    std::string name;          // baseline, linear_i8, spectrum, dbcache, linear_i8+spectrum, ...
    std::string linear;        // "" (default/raw) or "i8"
    std::string cache_mode;    // "" or easycache/dbcache/taylorseer/cache-dit/spectrum
    std::string cache_option;  // e.g. warmup=2 or threshold=0.15,warmup=2
    bool ok = false;
    double ms = 0.0;           // best timed run (server-side job ms or wall ms)
    double diff = 0.0;         // mean absolute RGB pixel difference vs baseline, 0..255
    std::string error;
};
struct ImageExperience {
    bool found = false;
    std::string key, recipe, hw;
    std::string attn;               // learned preferred kernel (empty = default)
    bool tuned = false;             // true after `nyala tune --tune-image`
    std::string reason;
    double tiling_over_px = 0.0;    // learned tiling threshold (0 = default 2.5 MP)
    bool tiling_learned = false;
    bool low_vram = false;          // learned: run sd-server with CPU offload on this hardware/recipe
    std::vector<std::string> failed_attn;
    std::vector<ImageAttnScore> scores;
    // Quality-gated execution options (measured against the raw baseline).
    bool opt_tuned = false;
    std::vector<ImageOptScore> opts;
    std::vector<std::string> opt_failed;
    double updated = 0.0;
};
struct ImageSelection {
    std::string requested = "auto";  // user request (auto or a kernel name)
    std::string active = "auto";     // kernel in use ("auto" = backend default)
    std::string source = "default";  // tuned | learned | default | user | fallback
    bool tuned = false;
    double tiling_over_px = 0.0;     // effective threshold (0 = default 2.5 MP)
    bool tiling_learned = false;
    std::vector<std::string> failed_attn;
    std::string reason;
    // CPU offload for low VRAM (--offload-to-cpu, text encoder and VAE on CPU).
    std::string offload = "off";     // off | cpu
    std::string offload_reason;
    // Chosen execution option.
    std::string opt_level = "auto";  // auto | quality | balanced | speed
    std::string opt_name = "baseline";
    std::string opt_source = "baseline";  // baseline | tuned | user | fallback
    std::string linear = "raw";      // raw | i8
    std::string cache_mode;          // "" = off
    std::string cache_option;
    double opt_diff = 0.0;           // measured mean pixel difference vs baseline
    double opt_ms = 0.0;             // measured time of the chosen option (0 = unknown)
    std::vector<std::string> opt_failed;
};
std::string sd_server_fingerprint(const std::string& sd_dir);
std::string find_sd_server_path(const std::string& sd_dir);
std::string make_image_select_key(const std::string& models_dir, const std::string& recipe, const std::string& hw, const std::string& sd_dir);
bool experience_image_load(const std::string& models_dir, const std::string& key, ImageExperience& out);
bool experience_image_save(const std::string& models_dir, const std::string& key, const std::string& recipe, const std::string& hw, const ImageExperience& e);
std::string image_selection_json(const ImageSelection& s);
// Summary of the experience store for `nyala engines --json` (path, counts, entries).
std::string experience_summary_json(const std::string& models_dir);
// External text engine discovery: local Ollama server (MIT) exposes an
// OpenAI-compatible API and native timing fields. It is used when -m names an
// installed Ollama model and no local GGUF file exists.
struct OllamaInfo {
    bool reachable = false;
    std::string url;      // normalized http://host:port
    std::string version;  // /api/version
    std::string error;
    std::vector<std::string> models;  // /api/tags names
    int port = 11434;
};
struct OllamaMatch {
    bool found = false;
    std::string url;
    int port = 0;
    std::string version;
    std::string model;
    std::string reason;  // why this Ollama model matches
    std::string error;
};
std::string ollama_default_url(const std::string& explicit_url);
OllamaInfo ollama_discover(const std::string& url);
// Find an installed Ollama model whose /api/show metadata matches the local
// GGUF (same architecture, layer/embedding/head shape and quantization type).
OllamaMatch ollama_match_model(const std::string& url, const GgufSignature& sig);
// `nyala engines [--json]`: available text/image engines, optimization methods and learned state.
int cmd_engines(const std::string& models_dir, const std::string& sd_dir, const std::string& ggml_dir, const std::string& llama_explicit,
                const std::string& ollama_url, bool json);

struct TextProbeResult {
    bool ok = false;      // benchmark produced valid numbers
    bool load_ok = false; // engine loaded / server started
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    double ms = 0.0;
    int prompt_tokens = 0;
    int gen_tokens = 0;
    std::string error;
};
struct TextProbeOptions {
    std::string ggml_dir;
    std::string device;  // cuda | cpu | auto
    std::string model;
    int threads = 6;
    int ctx = 4096;
    int batch = 256;
    int n_gpu_layers = -1;
    int n_cpu_moe = 0;
    ggml_type kv_type_k = GGML_TYPE_F16;
    ggml_type kv_type_v = GGML_TYPE_F16;
    int kv_rot = 1;
    bool flash_attn = true;
    int op_offload = -1;
    std::string workload = "chat";  // probe prompt length: chat ~100, even ~240, long ~480 tokens
};
struct LlamaLaunch {
    std::string exe, model, model_id, log_path;
    int port = 0;  // 0 = pick a free port
    int ctx = 4096, threads = 6, ngl = 99, ncmoe = 0, batch = 256;
    std::string kv_k = "f16", kv_v = "f16";
    bool flash_attn = true;
};
std::string llama_server_command(const LlamaLaunch& l);
// Probe prompt text whose token count follows the workload (chat < even < long)
// and is capped by the context so both engines prefill the same text.
std::string probe_prompt_text_for(const std::string& workload, int ctx, int gen_tokens = 12);
TextProbeResult probe_nyala_loaded(Engine& E, Tokenizer& tok, int gen_tokens = 12, const std::string& prompt_text = "");
TextProbeResult probe_nyala_text(const TextProbeOptions& o, int gen_tokens = 12);
TextProbeResult probe_llama_server(int port, int gen_tokens = 12, const std::string& prompt_text = "");
TextProbeResult probe_llama_text(const LlamaLaunch& base, int gen_tokens = 12, const std::string& workload = "chat");
// Benchmark an Ollama model through its native /api/generate timing fields.
TextProbeResult probe_ollama_model(const std::string& url, const std::string& model, int gen_tokens = 12, const std::string& prompt_text = "");
bool model_validate(const Model& m, std::string& err);
std::string model_summary(const Model& m);

// ---------------------------------------------------------------------------
// Tokenizer: wraps the llama.cpp vocabulary code (reused component) for now.
// ---------------------------------------------------------------------------
struct Tokenizer {
    llama_model* lmodel = nullptr;
    const llama_vocab* vocab = nullptr;
    std::string chat_template;
    int n_vocab = 0;

    bool load(const std::string& gguf_path, std::string& err);
    void free();
    std::vector<int> encode(const std::string& text, bool add_special, bool parse_special = true) const;
    std::string piece(int tok, bool special = false) const;
    bool is_eog(int tok) const;
    int bos() const;
    int eos() const;
    std::string apply_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool add_assistant = true) const;
};

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
struct SamplerCfg {
    float temp = 0.0f;  // 0 => greedy
    int top_k = 40;
    float top_p = 0.95f;
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 64;
};

int sample_token(const float* logits, int n_vocab, const SamplerCfg& cfg, const std::vector<int>& history, uint64_t& rng_state);
int argmax_logits(const float* v, int n);
// N-gram lookahead drafter: most recent earlier occurrence of the last
// `min_match` tokens in history (1024-token window), returning up to `max_draft`
// following tokens. Used by greedy speculative decoding.
std::vector<int> ngram_draft(const std::vector<int>& history, int max_draft, int min_match);

// ---------------------------------------------------------------------------
// Engine: KV cache + scheduler + graph execution
// ---------------------------------------------------------------------------
struct RunStats {
    int n_prompt = 0;
    int n_gen = 0;
    int decode_steps = 0;  // timed decode steps (bench excludes the warm-up step)
    double load_ms = 0.0;
    double kv_alloc_ms = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double ttft_ms = 0.0;
    double peak_vram_mb = 0.0;

    double prefill_tps() const { return prefill_ms > 0.0 ? n_prompt / (prefill_ms / 1000.0) : 0.0; }
    double decode_tps() const {
        const int steps = decode_steps > 0 ? decode_steps : (n_gen > 1 ? n_gen - 1 : 0);
        return decode_ms > 0.0 ? steps / (decode_ms / 1000.0) : 0.0;
    }
};

struct Engine {
    Model* model = nullptr;
    GgmlEnv* env = nullptr;
    int n_ctx = 0;
    int n_batch = 128;
    int n_past = 0;
    bool flash_attn = true;  // ggml_flash_attn_ext path (auto-enabled by default); false = manual softmax attention
    // Scheduler op offload: large-batch ops whose weights live on the CPU run
    // on the GPU instead (weights copied per batch). -1 = auto (load-time
    // probe), 0 = off, 1 = on.
    int op_offload = -1;
    bool op_offload_eff = false;

    // KV cache: per layer, 2D [kv_embd, n_ctx_pad] in kv_type_k / kv_type_v (F16, Q8_0 or Q4_0).
    // Set before init(); defaults are F16.
    ggml_type kv_type_k = GGML_TYPE_F16;
    ggml_type kv_type_v = GGML_TYPE_F16;
    // Row j of a cache holds the concatenated heads for token position j.
    int n_ctx_pad = 0;  // n_ctx rounded up to kv_pad (graph bucket size)
    // Gemma 3 sliding-window layers use a packed ring cache of swa_cache_rows
    // rows (row = pos % swa_cache_rows) instead of n_ctx_pad rows. 0 = every
    // layer is full context. kv_rows[il] is the row count of layer il.
    int swa_cache_rows = 0;
    std::vector<int> kv_rows;
    ggml_context* kv_ctx = nullptr;
    ggml_backend_buffer_t kv_buf = nullptr;      // KV for GPU-resident layers
    ggml_backend_buffer_t kv_buf_cpu = nullptr;  // KV for CPU-resident layers
    std::vector<ggml_tensor*> kv_k;
    std::vector<ggml_tensor*> kv_v;
    size_t kv_bytes = 0;
    size_t kv_gpu_bytes = 0;
    size_t kv_cpu_bytes = 0;

    // Orthogonal Hadamard rotation for quantized KV caches. Enabled by default
    // when the KV cache is quantized; keeps attention results unchanged while
    // spreading outliers so low-bit KV quantization loses less quality.
    int kv_rot = 1;           // 1 = rotate when KV is quantized (auto), 0 = off
    bool kv_rot_eff = false;  // enabled for this engine instance
    int kv_rot_k = 0;         // Q/K rotation size (0 = disabled)
    int kv_rot_v = 0;         // V/O rotation size
    ggml_context* rot_ctx = nullptr;
    ggml_backend_buffer_t rot_buf = nullptr;      // GPU-side rotation constants (or CPU in CPU mode)
    ggml_backend_buffer_t rot_buf_cpu = nullptr;  // CPU-side rotation constants for CPU-resident layers
    ggml_tensor* rot_hk = nullptr;
    ggml_tensor* rot_hv = nullptr;
    ggml_tensor* rot_hk_cpu = nullptr;
    ggml_tensor* rot_hv_cpu = nullptr;

    ggml_backend_sched_t sched = nullptr;
    double kv_alloc_ms = 0.0;

    // Prefill graph, reused while (n_tokens, bucket) stay the same.
    ggml_context* gctx = nullptr;
    ggml_cgraph* pgraph = nullptr;
    int p_n_tokens = 0;
    int p_bucket = 0;
    ggml_tensor* p_inp_ids = nullptr;
    ggml_tensor* p_inp_pos = nullptr;
    ggml_tensor* p_k_idxs = nullptr;
    ggml_tensor* p_k_idxs_swa = nullptr;  // Gemma 3 ring rows: pos % swa_cache_rows
    ggml_tensor* p_mask = nullptr;
    ggml_tensor* p_mask_swa = nullptr;  // Gemma 3 sliding-window layers only
    ggml_tensor* p_logits = nullptr;
    // Cached CPU graph plans (CPU-only mode); freed with the graph they belong to.
    ggml_backend_graph_plan_t d_plan = nullptr;
    ggml_backend_graph_plan_t p_plan = nullptr;
    ggml_backend_graph_plan_t v_plan = nullptr;
    // Persistent single-token decode graph, reused across steps so that the
    // backend can capture/replay it (CUDA graph). Rebuilt only when the KV
    // bucket (padded n_kv) changes.
    ggml_context* dctx = nullptr;
    ggml_cgraph* dgraph = nullptr;
    int d_bucket = 0;
    ggml_tensor* d_inp_ids = nullptr;
    ggml_tensor* d_inp_pos = nullptr;
    ggml_tensor* d_k_idxs = nullptr;
    ggml_tensor* d_k_idxs_swa = nullptr;
    ggml_tensor* d_mask = nullptr;
    ggml_tensor* d_mask_swa = nullptr;
    ggml_tensor* d_logits = nullptr;
    ggml_tensor* d_argmax = nullptr;  // I32[1]: greedy token from the device (GPU decode)
    // Fixed-size verify graph for greedy n-gram speculative decoding: all-position
    // logits for a batch of tokens, read row by row with logits_row().
    ggml_context* vctx = nullptr;
    ggml_cgraph* vgraph = nullptr;
    int v_n_tokens = 0;
    int v_bucket = 0;
    ggml_tensor* v_inp_ids = nullptr;
    ggml_tensor* v_inp_pos = nullptr;
    ggml_tensor* v_k_idxs = nullptr;
    ggml_tensor* v_k_idxs_swa = nullptr;
    ggml_tensor* v_mask = nullptr;
    ggml_tensor* v_mask_swa = nullptr;
    ggml_tensor* v_logits = nullptr;
    ggml_tensor* v_argmax = nullptr;  // I32[n_tokens]: greedy argmax per verify row
    std::vector<int32_t> v_argmax_host;
    std::vector<float> v_logits_host;  // host copy of verify logits (all rows), lazy
    // Pinned host staging buffer for async logits readback (GPU mode).
    ggml_backend_buffer_type_t host_buft = nullptr;
    ggml_backend_buffer_t stage_buf = nullptr;
    uint8_t* stage_ptr = nullptr;
    size_t stage_bytes = 0;
    static constexpr int graph_max_nodes = 8192;
    static constexpr int kv_pad = 256;  // n_kv granularity; keeps graph shapes stable

    bool init(Model& m, GgmlEnv& env, int n_ctx, std::string& err);
    void free();
    void reset() { n_past = 0; }
    // Recreate the scheduler with or without op offload (drops cached graphs).
    bool set_op_offload(bool on);
    // Auto mode: time a small prefill with op offload off and on, keep the
    // faster one. No-op for CPU-only or fully GPU-resident models.
    bool autotune(std::string& err);
    // Evaluates `tokens` at positions [n_past, n_past+n). Returns logits of the last token.
    // With greedy_argmax (GPU single-token decode), the graph computes argmax on
    // the device and only the token id is read back (no vocab-sized copy).
    bool eval(const std::vector<int>& tokens, std::vector<float>& logits_last, std::string& err, bool greedy_argmax = false, int* argmax_out = nullptr);
    // Evaluates a fixed-size batch and keeps logits for every position. n_past
    // advances by tokens.size(); callers that reject drafts reset n_past to the
    // committed length (rows past it are masked by later graphs).
    bool eval_batch_logits(const std::vector<int>& tokens, std::string& err);
    bool logits_row(int row, int n_vocab, float* out) const;
    // Greedy argmax of verify row `row` (from the device argmax node).
    bool argmax_row(int row, int* out) const;
    // True when a batch verify graph is live (speculative decoding path).
    bool has_verify_graph() const { return vgraph != nullptr; }
};

// ---------------------------------------------------------------------------
// HTTP API server (serve command). Implemented in serve.cpp (Windows/Winsock).
// ---------------------------------------------------------------------------
struct ServeOptions {
    std::string ggml_dir;
    std::string device = "auto";
    std::string model;
    std::string host = "127.0.0.1";
    int port = 8080;
    int threads = 6;
    int ctx = 4096;
    int batch = 256;
    bool flash_attn = true;
    int op_offload = -1;  // -1 auto, 0 off, 1 on
    int n_gpu_layers = -1;
    int n_cpu_moe = 0;
    ggml_type kv_type_k = GGML_TYPE_F16;
    ggml_type kv_type_v = GGML_TYPE_F16;
    int kv_rot = 1;  // 1 = rotate quantized KV (auto), 0 = off
    bool prefix_cache = true;  // reuse the KV cache across requests on a shared prefix
    int spec = 0;  // greedy n-gram speculation: serve defaults to 8 automatic unless --spec is set
    bool spec_set = false;  // true when the user passed --spec (serve: disables the automatic default)
    int spec_min_match = 3;  // n-gram suffix length for draft lookup
    bool spec_min_match_set = false;  // true when the user passed --spec-min-match
    std::string models_dir = "models";  // nyala models root; image models live in models_dir/sd
    std::string sd_dir = "runtime/sd";  // directory that holds sd-server.exe
    int image_idle_ttl = 300;           // idle seconds before image weights leave VRAM (<=0: never)
    std::string image_attn = "auto";     // auto = use the learned/default kernel; or an explicit kernel name
    std::string image_opt = "auto";      // auto/balanced (quality gate 12/255), quality (raw), speed (gate 25/255)
    std::string image_low_vram = "auto"; // auto | on | off: CPU weight offload for low-VRAM cards
    std::string image_max_vram;          // optional sd-server --max-vram budget (GiB or assignments)
    std::string image_linear;            // explicit --image-linear (raw|i8); empty = auto
    std::string image_cache_mode;        // explicit --image-cache-mode; empty = auto
    std::string image_cache_option;      // explicit --image-cache-option; empty = auto
    AutoPlan plan;                       // automatic plan chosen before startup
    std::string text_backend = "auto";   // auto | nyala | llama | ollama (auto = smart engine selection)
    std::string llama_server;            // optional llama-server.exe path for the fallback engine
    std::string ollama_url;              // external Ollama base URL (default http://127.0.0.1:11434 or OLLAMA_HOST)
    std::string ollama_model;            // explicit Ollama model name paired with a local GGUF (optional)
    std::string workload = "auto";       // engine scoring workload: auto/chat | long | even
    std::string engine_bench = "auto";   // auto (bench once for models <= 4 GiB) | on | off
};
int serve_run(const ServeOptions& o);

// ---------------------------------------------------------------------------
// Image platform: stable-diffusion.cpp server (MIT) as a managed subprocess.
// Implemented in image.cpp. Text and image share one API and model store.
// ---------------------------------------------------------------------------
struct ImageRequest {
    std::string recipe;           // built-in recipe id; empty = first available
    std::string prompt;
    std::string negative_prompt;
    int width = 0;                // 0 = recipe default
    int height = 0;
    int steps = 0;                // 0 = recipe default
    float cfg_scale = -1.0f;      // <0 = recipe default
    int seed = -1;
    int batch = 1;
    float strength = 0.0f;        // >0 = img2img/inpaint denoise strength
    std::string output_format = "png";
    std::string sampler;          // sample method override (empty = recipe default)
    std::string scheduler;        // scheduler override (empty = recipe default)
    float flow_shift = -1.0f;     // <0 = recipe default
    float distilled_guidance = -1.0f;  // <0 = recipe default
    int clip_skip = 0;            // 0 = recipe default
    int vae_tiling = -1;          // -1 auto (on for very large images), 0 off, 1 on
    std::string init_image;       // base64 or data URL
    std::string mask_image;       // base64 or data URL
    std::vector<std::string> ref_images;  // reference images for edit (FLUX.2 klein)
    bool async = false;           // return after submit (do not poll)
};

struct ImageJob {
    std::string id;
    std::string recipe;
    std::string status;           // queued | generating | completed | failed | cancelled
    std::string output_format;
    std::vector<std::string> images_b64;
    std::string error;
    double elapsed_ms = 0.0;
    double queue_ms = 0.0;
    double submit_ms = 0.0;
    std::string raw;              // raw job JSON from the image server
};

struct ImageManager {
    std::string models_dir = "models";  // nyala models root (image root = models_dir/sd)
    std::string sd_dir;                  // directory that holds sd-server.exe
    int port = 0;                        // 0 = not started
    void* proc = nullptr;                // Windows HANDLE of sd-server (managed mode)
    std::string log_path;
    bool external = false;               // true: using NYALA_SD_URL, no subprocess
    int idle_ttl = -1;                   // passed to sd-server --weight-residency-ttl (>0)
    std::string attn = "auto";           // requested kernel: auto = learned/default, or explicit name
    bool attn_fallback = false;          // true after an attention kernel failed and we fell back to auto
    // Automatic image selection inputs (set by CLI/serve).
    std::string ggml_dir = "runtime/ggml";
    std::string device = "auto";
    int threads = 0;
    // Resolved selection state (lazily computed per recipe; read via image_selection_get).
    std::string hw;
    std::string exp_recipe;
    std::string exp_key;
    ImageExperience exp;
    bool exp_loaded = false;
    std::string attn_resolved;           // kernel passed to sd-server ("auto"/empty = default)
    std::string attn_source = "default";
    std::string attn_reason;
    ImageSelection selection;
    bool tune_mode = false;              // tuning: run exactly `attn`, no fallbacks/recording
    // Quality-gated execution option selection (--image-opt).
    std::string image_opt = "auto";      // auto | quality | balanced | speed
    std::string linear_override;         // explicit --image-linear (empty = not set)
    std::string cache_mode_override;     // explicit --image-cache-mode
    std::string cache_option_override;   // explicit --image-cache-option
    std::string low_vram = "auto";       // auto | on | off: CPU weight offload for small GPUs
    std::string max_vram;                // optional sd-server --max-vram budget
    bool offload_active = false;         // session: sd-server started with CPU offload
    bool low_vram_learned = false;       // experience: offload needed for this recipe/hardware
    unsigned long long active_weights_bytes = 0;  // current recipe weight size for the auto decision
    std::string opt_name = "baseline";
    std::string opt_source = "baseline";
    std::string opt_linear;              // "" = raw/default, "i8"
    std::string opt_cache_mode;
    std::string opt_cache_option;
    double opt_diff = 0.0;
    double opt_ms = 0.0;
    std::string linear_active;           // linear flag the running sd-server started with
    bool opt_fallback = false;           // session: optimized option failed, use baseline
    std::string opt_logged;              // last logged signature
};
ImageSelection image_selection_get(ImageManager& m);

// Built-in image recipes (Apache-2.0 weights). `image_recipes_json` returns a
// JSON array of recipes whose model files are present under models_dir/sd.
std::string image_recipes_json(const std::string& models_dir);
bool image_recipe_known(const std::string& id);
// Start/stop the managed sd-server subprocess (lazy: ensure starts on demand).
bool image_server_ensure(ImageManager& m, std::string& err);
void image_server_stop(ImageManager& m);
// Submit an image job; when req.async is false, poll until it finishes.
bool image_generate(ImageManager& m, const ImageRequest& req, ImageJob& job, std::string& err);
bool image_job_get(ImageManager& m, const std::string& id, ImageJob& job, std::string& err);
bool image_job_cancel(ImageManager& m, const std::string& id, std::string& err);
// Base64 helpers (also used by serve for file inputs).
std::string base64_encode(const std::string& data);
bool base64_decode(const std::string& text, std::string& out);
// CLI commands: `nyala pull <target>`, `nyala models`, `nyala image ...`.
int cmd_pull(const std::string& target, const std::string& models_dir, bool dry_run = false);
int cmd_models(const std::string& models_dir, bool json);
// Shared storage: hard-link a local GGUF into models_dir, and report/apply
// hard-link dedupe of identical model and runtime files.
int cmd_import(const std::string& source, const std::string& name, const std::string& models_dir, bool json);
int cmd_dedupe(const std::string& models_dir, const std::string& ggml_dir, const std::string& sd_dir, bool scan_models, bool scan_runtime, bool apply,
               bool json);
// JSON summary of local text models and image recipes (same shape as `models --json`).
std::string models_json(const std::string& models_dir);
// Image CLI entry. argv-style: recipe, prompt, output, and optional params.
struct ImageCliOptions {
    std::string recipe, prompt, negative, output;
    std::string init_image, mask_image;
    int width = 0, height = 0, steps = 0, seed = -1;
    float cfg_scale = -1.0f, strength = 0.0f;
    std::string models_dir = "models", sd_dir = "runtime/sd";
    std::string attn = "auto";
    int vae_tiling = -1;
    std::string ggml_dir = "runtime/ggml";
    std::string device = "auto";
    int threads = 0;
    std::string image_opt = "auto";
    std::string linear, cache_mode, cache_option;
    std::string low_vram = "auto", max_vram;
};
int cmd_image(const ImageCliOptions& o);
// `nyala tune --tune-image [--recipe RECIPE] [--tune-attn a,b,...] [--json]`
struct ImageTuneOptions {
    std::string recipe;           // empty = first installed recipe
    std::string models_dir = "models", sd_dir = "runtime/sd", ggml_dir = "runtime/ggml";
    std::string device = "auto";
    int threads = 0;
    std::vector<std::string> candidates;  // empty = default kernel set
    bool tune_opts = true;                 // also benchmark quality-gated execution options
    std::vector<std::string> opt_specs;    // empty = all default execution option candidates
    bool json = false;
};
std::string image_opt_specs_help();  // comma list of known execution option names for --tune-opt
std::vector<std::string> default_image_attn_candidates();  // kernels probed by tune
std::vector<std::string> runtime_image_attn_order();       // fallback order for auto resolution
int cmd_tune_image(const ImageTuneOptions& o);

}  // namespace nyala
