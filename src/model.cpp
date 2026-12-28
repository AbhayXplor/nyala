// model.cpp - GGUF loading (single or multi-shard), hyper-parameters and validation.
#include "nyala.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <map>
#include <memory>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace nyala {

const char* version() { return "1.0.0-rc1"; }

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

const char* arch_name(Arch a) {
    switch (a) {
        case Arch::QWEN3: return "qwen3";
        case Arch::GRANITE_MOE: return "granitemoe";
        case Arch::LLAMA: return "llama";
        case Arch::QWEN2: return "qwen2";
        case Arch::QWEN3_MOE: return "qwen3moe";
        case Arch::GEMMA3: return "gemma3";
        case Arch::OPENAI_MOE: return "gpt-oss";
        case Arch::GEMMA2: return "gemma2";
        case Arch::OLMO2: return "olmo2";
        default: return "unknown";
    }
}

static bool file_exists(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

std::vector<std::string> gguf_discover_shards(const std::string& path) {
    const size_t pos = path.rfind("-of-");
    if (pos != std::string::npos && pos >= 5 && path.size() > pos + 4 + 10 && path.compare(path.size() - 5, 5, ".gguf") == 0) {
        bool digits_ok = true;
        for (size_t i = pos - 5; i < pos; ++i) {
            if (!isdigit((unsigned char) path[i])) digits_ok = false;
        }
        if (digits_ok) {
            const std::string prefix = path.substr(0, pos - 5);
            const std::string tail = path.substr(pos + 4);  // e.g. "00002.gguf"
            const int total = atoi(tail.c_str());
            if (total > 1 && total < 10000) {
                std::vector<std::string> cand;
                bool ok = true;
                for (int i = 1; i <= total; ++i) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "-%05d-of-%s", i, tail.c_str());
                    const std::string p = prefix + buf;
                    if (!file_exists(p)) {
                        ok = false;
                        break;
                    }
                    cand.push_back(p);
                }
                if (ok) return cand;
            }
        }
    }
    return {path};
}

struct KeyReader {
    const gguf_context* g;
    int64_t find(const char* k) const { return gguf_find_key(g, k); }
    bool has(const char* k) const { return find(k) >= 0; }
    uint64_t integer(int64_t id) const {
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_UINT8:  return gguf_get_val_u8(g, id);
            case GGUF_TYPE_INT8:   return (uint64_t) gguf_get_val_i8(g, id);
            case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
            case GGUF_TYPE_INT16:  return (uint64_t) gguf_get_val_i16(g, id);
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
            case GGUF_TYPE_INT32:  return (uint64_t) gguf_get_val_i32(g, id);
            case GGUF_TYPE_UINT64: return gguf_get_val_u64(g, id);
            case GGUF_TYPE_INT64:  return (uint64_t) gguf_get_val_i64(g, id);
            default: return 0;
        }
    }
    uint32_t u32(const char* k, uint32_t def) const {
        const int64_t id = find(k);
        return id >= 0 ? (uint32_t) integer(id) : def;
    }
    float f32(const char* k, float def) const {
        const int64_t id = find(k);
        if (id < 0) return def;
        const gguf_type t = gguf_get_kv_type(g, id);
        if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(g, id);
        if (t == GGUF_TYPE_FLOAT64) return (float) gguf_get_val_f64(g, id);
        return (float) integer(id);
    }
    std::string str(const char* k, const char* def = "") const {
        const int64_t id = find(k);
        if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) return def;
        return gguf_get_val_str(g, id);
    }
};

bool gguf_total_tensor_bytes(const std::vector<std::string>& shards, size_t& total, std::string& err) {
    total = 0;
    for (const auto& sp : shards) {
        ggml_context* mctx = nullptr;
        gguf_context* g = gguf_init_from_file(sp.c_str(), {true, &mctx});
        if (!g) {
            err = "cannot open GGUF: " + sp;
            return false;
        }
        const int64_t nt = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; ++i) total += gguf_get_tensor_size(g, i);
        gguf_free(g);
        if (mctx) ggml_free(mctx);
    }
    return true;
}

bool gguf_signature(const std::string& path, GgufSignature& out, std::string& err) {
    out = GgufSignature();
    ggml_context* mctx = nullptr;
    gguf_context* g = gguf_init_from_file(path.c_str(), {true, &mctx});
    if (!g) {
        err = "cannot open GGUF metadata: " + path;
        return false;
    }
    KeyReader kr{g};
    out.arch = kr.str("general.architecture");
    auto key = [&](const char* suffix) { return out.arch + "." + suffix; };
    out.block_count = kr.u32(key("block_count").c_str(), 0);
    out.embedding_length = kr.u32(key("embedding_length").c_str(), 0);
    out.feed_forward_length = kr.u32(key("feed_forward_length").c_str(), 0);
    out.head_count = kr.u32(key("attention.head_count").c_str(), 0);
    out.head_count_kv = kr.u32(key("attention.head_count_kv").c_str(), 0);
    out.key_length = kr.u32(key("attention.key_length").c_str(), 0);
    out.value_length = kr.u32(key("attention.value_length").c_str(), 0);
    out.context_length = kr.u32(key("context_length").c_str(), 0);
    const int64_t ft = kr.find("general.file_type");
    if (ft >= 0) out.file_type = (int) kr.integer(ft);
    gguf_free(g);
    if (mctx) ggml_free(mctx);
    if (out.arch.empty() || out.block_count == 0) {
        err = "GGUF has no architecture metadata: " + path;
        return false;
    }
    return true;
}

ggml_tensor* Model::get(const std::string& name) const {
    auto it = w.find(name);
    return it == w.end() ? nullptr : it->second;
}

ggml_tensor* Model::require(const std::string& name) const {
    ggml_tensor* t = get(name);
    if (!t) {
        NYALA_LOG("fatal: required tensor missing: %s", name.c_str());
        abort();
    }
    return t;
}

ggml_tensor* Model::blk(int il, const char* suffix) const {
    return get("blk." + std::to_string(il) + "." + suffix);
}

static std::string blk_name(int il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

bool model_validate(const Model& m, std::string& err) {
    const HParams& hp = m.hp;
    auto need = [&](const std::string& name, int64_t ne0, int64_t ne1, int64_t ne2) -> bool {
        ggml_tensor* t = m.get(name);
        if (!t) {
            err = "missing tensor: " + name;
            return false;
        }
        if ((ne0 >= 0 && t->ne[0] != ne0) || (ne1 >= 0 && t->ne[1] != ne1) || (ne2 >= 0 && t->ne[2] != ne2)) {
            char buf[320];
            snprintf(buf, sizeof(buf), "tensor %s has ne=[%lld,%lld,%lld], expected [%lld,%lld,%lld]", name.c_str(),
                     (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) ne0, (long long) ne1, (long long) ne2);
            err = buf;
            return false;
        }
        return true;
    };
    auto need_blk = [&](int il, const char* suffix, int64_t ne0, int64_t ne1, int64_t ne2) -> bool {
        return need(blk_name(il, suffix), ne0, ne1, ne2);
    };

    if (!need("token_embd.weight", hp.n_embd, hp.n_vocab, -1)) return false;
    if (!need("output_norm.weight", hp.n_embd, -1, -1)) return false;
    if (m.get("output.weight") && !need("output.weight", hp.n_embd, hp.n_vocab, -1)) return false;
    if (m.get("output.bias") && !need("output.bias", hp.n_vocab, -1, -1)) return false;

    const int64_t qdim = (int64_t) hp.n_head * hp.head_dim;
    const int64_t kdim = (int64_t) hp.kv_heads() * hp.head_dim;
    const int64_t vdim = (int64_t) hp.kv_heads() * hp.head_dim_v;

    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const int i = (int) il;
        if (hp.f_attn_norm && !need_blk(i, "attn_norm.weight", hp.n_embd, -1, -1)) return false;
        if (!need_blk(i, "attn_q.weight", hp.n_embd, qdim, -1)) return false;
        if (!need_blk(i, "attn_k.weight", hp.n_embd, kdim, -1)) return false;
        if (!need_blk(i, "attn_v.weight", hp.n_embd, vdim, -1)) return false;
        if (!need_blk(i, "attn_output.weight", qdim, hp.n_embd, -1)) return false;
        // gpt-oss uses post_attention_norm as the FFN pre-norm; olmo2 has no
        // pre-FFN norm (its FFN input is the post-norm residual).
        if (hp.arch != Arch::OPENAI_MOE && hp.arch != Arch::OLMO2 && !need_blk(i, "ffn_norm.weight", hp.n_embd, -1, -1)) return false;
        if (hp.f_qk_norm) {
            if (!need_blk(i, "attn_q_norm.weight", hp.head_dim, -1, -1)) return false;
            if (!need_blk(i, "attn_k_norm.weight", hp.head_dim, -1, -1)) return false;
        }
        if (hp.f_qk_norm_full) {
            if (!need_blk(i, "attn_q_norm.weight", hp.n_embd, -1, -1)) return false;
            if (!need_blk(i, "attn_k_norm.weight", kdim, -1, -1)) return false;
        }
        if (hp.f_post_attn_norm && hp.arch != Arch::OPENAI_MOE && !need_blk(i, "post_attention_norm.weight", hp.n_embd, -1, -1)) return false;
        if (hp.f_post_ffn_norm && !need_blk(i, "post_ffw_norm.weight", hp.n_embd, -1, -1)) return false;
        if (hp.arch == Arch::OPENAI_MOE) {
            if (!need_blk(i, "post_attention_norm.weight", hp.n_embd, -1, -1)) return false;
            if (!need_blk(i, "attn_sinks.weight", hp.n_head, -1, -1)) return false;
            for (const char* bn : {"attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"}) {
                if (m.blk(i, bn) && !need_blk(i, bn, strcmp(bn, "attn_q.bias") == 0 ? qdim : strcmp(bn, "attn_output.bias") == 0 ? hp.n_embd : kdim, -1, -1)) return false;
            }
            if (!need_blk(i, "ffn_gate_inp.weight", hp.n_embd, hp.n_expert, -1)) return false;
            if (!need_blk(i, "ffn_gate_inp.bias", hp.n_expert, -1, -1)) return false;
            if (!need_blk(i, "ffn_gate_exps.weight", hp.n_embd, hp.n_ff_exp, hp.n_expert)) return false;
            if (!need_blk(i, "ffn_up_exps.weight", hp.n_embd, hp.n_ff_exp, hp.n_expert)) return false;
            if (!need_blk(i, "ffn_down_exps.weight", hp.n_ff_exp, hp.n_embd, hp.n_expert)) return false;
            if (!need_blk(i, "ffn_gate_exps.bias", hp.n_ff_exp, hp.n_expert, -1)) return false;
            if (!need_blk(i, "ffn_up_exps.bias", hp.n_ff_exp, hp.n_expert, -1)) return false;
            if (!need_blk(i, "ffn_down_exps.bias", hp.n_embd, hp.n_expert, -1)) return false;
        }
        if (hp.arch == Arch::QWEN3) {
            if (!need_blk(i, "ffn_gate.weight", hp.n_embd, hp.n_ff, -1)) return false;
            if (!need_blk(i, "ffn_up.weight", hp.n_embd, hp.n_ff, -1)) return false;
            if (!need_blk(i, "ffn_down.weight", hp.n_ff, hp.n_embd, -1)) return false;
        } else if (hp.arch == Arch::GRANITE_MOE || hp.arch == Arch::QWEN3_MOE || hp.arch == Arch::OPENAI_MOE) {
            if (!need_blk(i, "ffn_gate_inp.weight", hp.n_embd, hp.n_expert, -1)) return false;
            if (!need_blk(i, "ffn_gate_exps.weight", hp.n_embd, hp.n_ff_exp, hp.n_expert)) return false;
            if (!need_blk(i, "ffn_up_exps.weight", hp.n_embd, hp.n_ff_exp, hp.n_expert)) return false;
            if (!need_blk(i, "ffn_down_exps.weight", hp.n_ff_exp, hp.n_embd, hp.n_expert)) return false;
        } else {
            // Dense llama / qwen2 layers: SwiGLU FFN plus optional attention biases.
            if (!need_blk(i, "ffn_gate.weight", hp.n_embd, hp.n_ff, -1)) return false;
            if (!need_blk(i, "ffn_up.weight", hp.n_embd, hp.n_ff, -1)) return false;
            if (!need_blk(i, "ffn_down.weight", hp.n_ff, hp.n_embd, -1)) return false;
            if (m.blk(i, "attn_q.bias") && !need_blk(i, "attn_q.bias", qdim, -1, -1)) return false;
            if (m.blk(i, "attn_k.bias") && !need_blk(i, "attn_k.bias", kdim, -1, -1)) return false;
            if (m.blk(i, "attn_v.bias") && !need_blk(i, "attn_v.bias", vdim, -1, -1)) return false;
            if (m.blk(i, "attn_output.bias") && !need_blk(i, "attn_output.bias", hp.n_embd, -1, -1)) return false;
        }
    }
    return true;
}

std::string model_summary(const Model& m) {
    const HParams& hp = m.hp;
    std::string s;
    char buf[512];
    snprintf(buf, sizeof(buf), "arch=%s layers=%u embd=%u ff=%u heads=%u kv_heads=%u head_dim=%u/%u rope=%s(freq=%.0f) ctx_train=%u experts=%u(top-%u, ff=%u) vocab=%u", hp.arch_str.c_str(),
             hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.kv_heads(), hp.head_dim, hp.head_dim_v,
             hp.rope_type == GGML_ROPE_TYPE_NEOX ? "neox" : "norm", hp.rope_freq_base, hp.n_ctx_train, hp.n_expert, hp.n_expert_used, hp.n_ff_exp, hp.n_vocab);
    s += buf;
    if (hp.embedding_scale != 0.0f || hp.residual_scale != 0.0f || hp.logit_scale != 0.0f) {
        snprintf(buf, sizeof(buf), " scales[embd=%.3f resid=%.3f logit=%.3f]", hp.embedding_scale, hp.residual_scale, hp.logit_scale);
        s += buf;
    }
    std::map<std::string, int> mix;
    for (const auto& kv : m.w) mix[ggml_type_name(kv.second->type)]++;
    s += " quant{";
    bool first = true;
    for (const auto& kv : mix) {
        if (!first) s += ",";
        first = false;
        s += kv.first + ":" + std::to_string(kv.second);
    }
    s += "}";
    return s;
}

bool model_load(Model& m, GgmlEnv& env, const std::string& path, std::string& err) {
    const double t0 = now_ms();
    m.env = &env;
    m.path = path;

    const std::vector<std::string> shard_paths = gguf_discover_shards(path);

    struct ShardFile {
        std::string path;
        gguf_context* g = nullptr;
        ggml_context* mctx = nullptr;
    };
    std::vector<ShardFile> shards;
    auto cleanup = [&](bool free_weights) {
        for (auto& sh : shards) {
            if (sh.g) gguf_free(sh.g);
            if (sh.mctx) ggml_free(sh.mctx);
            sh.g = nullptr;
            sh.mctx = nullptr;
        }
        if (free_weights) {
            if (m.wbuf) ggml_backend_buffer_free(m.wbuf);
            if (m.wbuf_cpu) ggml_backend_buffer_free(m.wbuf_cpu);
            if (m.wbuf_repack) ggml_backend_buffer_free(m.wbuf_repack);
            if (m.wctx) ggml_free(m.wctx);
            m.wbuf = nullptr;
            m.wbuf_cpu = nullptr;
            m.wbuf_repack = nullptr;
            m.wctx = nullptr;
        }
    };

    for (const auto& sp : shard_paths) {
        ShardFile sh;
        sh.path = sp;
        gguf_init_params ip{true, &sh.mctx};
        sh.g = gguf_init_from_file(sp.c_str(), ip);
        if (!sh.g) {
            err = "cannot open GGUF: " + sp;
            cleanup(false);
            return false;
        }
        shards.push_back(sh);
    }

    const KeyReader kr{shards[0].g};
    HParams& hp = m.hp;
    hp.arch_str = kr.str("general.architecture");
    if (hp.arch_str == "qwen3") {
        hp.arch = Arch::QWEN3;
    } else if (hp.arch_str == "granitemoe") {
        hp.arch = Arch::GRANITE_MOE;
    } else if (hp.arch_str == "llama") {
        hp.arch = Arch::LLAMA;
    } else if (hp.arch_str == "qwen2") {
        hp.arch = Arch::QWEN2;
    } else if (hp.arch_str == "qwen3moe") {
        hp.arch = Arch::QWEN3_MOE;
    } else if (hp.arch_str == "gemma3") {
        hp.arch = Arch::GEMMA3;
    } else if (hp.arch_str == "gpt-oss" || hp.arch_str == "gptoss") {
        hp.arch = Arch::OPENAI_MOE;
        hp.arch_str = "gpt-oss";
    } else if (hp.arch_str == "gemma2") {
        hp.arch = Arch::GEMMA2;
    } else if (hp.arch_str == "olmo2") {
        hp.arch = Arch::OLMO2;
    } else {
        err = "unsupported architecture '" + hp.arch_str + "'";
        cleanup(false);
        return false;
    }

    const std::string A = hp.arch_str + ".";
    auto key = [&](const char* suffix) { return A + suffix; };

    hp.n_layer = kr.u32(key("block_count").c_str(), 0);
    hp.n_embd = kr.u32(key("embedding_length").c_str(), 0);
    hp.n_ff = kr.u32(key("feed_forward_length").c_str(), 0);
    hp.n_head = kr.u32(key("attention.head_count").c_str(), 0);
    hp.n_head_kv = kr.u32(key("attention.head_count_kv").c_str(), hp.n_head);
    hp.n_ctx_train = kr.u32(key("context_length").c_str(), 0);
    hp.rms_eps = kr.f32(key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    hp.rope_freq_base = kr.f32(key("rope.freq_base").c_str(), 10000.0f);
    hp.rope_freq_scale = 1.0f;
    hp.head_dim = kr.u32(key("attention.key_length").c_str(), hp.n_head ? hp.n_embd / hp.n_head : 0);
    hp.head_dim_v = kr.u32(key("attention.value_length").c_str(), hp.head_dim);
    hp.n_rot = kr.u32(key("rope.dimension_count").c_str(), hp.head_dim);

    if (hp.arch == Arch::QWEN3 || hp.arch == Arch::QWEN2 || hp.arch == Arch::QWEN3_MOE) {
        hp.rope_type = GGML_ROPE_TYPE_NEOX;
        if (hp.arch == Arch::QWEN3 || hp.arch == Arch::QWEN3_MOE) hp.f_qk_norm = true;
    } else if (hp.arch == Arch::LLAMA) {
        hp.rope_type = GGML_ROPE_TYPE_NORMAL;
    } else if (hp.arch == Arch::GRANITE_MOE) {
        hp.rope_type = GGML_ROPE_TYPE_NORMAL;
        hp.n_expert = kr.u32(key("expert_count").c_str(), 0);
        hp.n_expert_used = kr.u32(key("expert_used_count").c_str(), 0);
        hp.n_ff_exp = kr.u32(key("expert_feed_forward_length").c_str(), hp.n_ff);
        hp.n_ff_shexp = kr.u32(key("expert_shared_feed_forward_length").c_str(), 0);
        hp.attn_scale = kr.f32(key("attention.scale").c_str(), 0.0f);
        hp.embedding_scale = kr.f32(key("embedding_scale").c_str(), 0.0f);
        hp.residual_scale = kr.f32(key("residual_scale").c_str(), 0.0f);
        hp.logit_scale = kr.f32(key("logit_scale").c_str(), 0.0f);
    }

    if (hp.arch == Arch::OPENAI_MOE) {
        hp.rope_type = GGML_ROPE_TYPE_NEOX;
        hp.n_expert = kr.u32(key("expert_count").c_str(), 0);
        hp.n_expert_used = kr.u32(key("expert_used_count").c_str(), 0);
        hp.n_ff_exp = kr.u32(key("expert_feed_forward_length").c_str(), hp.n_ff);
        // Alternating sliding-window (even layers) / full attention (odd).
        hp.swa_window = kr.u32(key("attention.sliding_window").c_str(), 0);
        hp.swa_pattern = hp.swa_window > 0 ? 2 : 0;
        hp.swa_window = hp.swa_window ? hp.swa_window : 128;
        hp.swa_pattern = 2;
        // YaRN RoPE: freq_scale = 1/factor, ext_factor = 1, attn_factor = 1
        // (ggml applies mscale = 1 + 0.1*ln(factor) itself when ext_factor != 0).
        const std::string rs = kr.str(key("rope.scaling.type").c_str());
        const float factor = kr.f32(key("rope.scaling.factor").c_str(), 0.0f);
        if (rs == "yarn" && factor > 1.0f) {
            hp.rope_freq_scale = 1.0f / factor;
            hp.rope_ext_factor = kr.f32(key("rope.scaling.yarn_ext_factor").c_str(), 1.0f);
            const float mscale = 1.0f + 0.1f * logf(factor);
            const float yarn_af = kr.f32(key("rope.scaling.yarn_attn_factor").c_str(), 0.0f);
            hp.rope_attn_factor = (yarn_af > 0.0f ? yarn_af : mscale) / mscale * kr.f32(key("rope.scaling.attn_factor").c_str(), 1.0f);
            hp.rope_n_ctx_orig = (int) kr.u32(key("rope.scaling.original_context_length").c_str(), hp.n_ctx_train);
            hp.rope_beta_fast = kr.f32(key("rope.scaling.yarn_beta_fast").c_str(), 32.0f);
            hp.rope_beta_slow = kr.f32(key("rope.scaling.yarn_beta_slow").c_str(), 1.0f);
        }
    }

    if (hp.arch == Arch::GEMMA2) {
        // Gemma 2: GeGLU, sandwich norms, logit softcaps, sliding window on
        // local layers (pattern 2 when the key is absent: even layers local).
        hp.rope_type = GGML_ROPE_TYPE_NEOX;
        hp.embedding_scale = std::sqrt((float) hp.n_embd);
        hp.f_geglu = true;
        hp.f_post_attn_norm = true;
        hp.f_post_ffn_norm = true;
        hp.swa_window = kr.u32(key("attention.sliding_window").c_str(), 0);
        hp.swa_pattern = kr.u32(key("attention.sliding_window_pattern").c_str(), 2);
        if (hp.swa_pattern < 2) hp.swa_pattern = 2;
        if (hp.swa_window == 0) hp.swa_pattern = 0;
        hp.rope_freq_base_swa = kr.f32(key("rope.freq_base_swa").c_str(), hp.rope_freq_base);
        hp.attn_logit_softcap = kr.f32(key("attn_logit_softcapping").c_str(), 0.0f);
        hp.final_logit_softcap = kr.f32(key("final_logit_softcapping").c_str(), 0.0f);
        // Gemma 2 uses 1/sqrt(embd/heads) for 27B (46 layers), head_dim otherwise.
        hp.attn_scale = hp.n_layer == 46 ? 1.0f / std::sqrt((float) hp.n_embd / (float) hp.n_head) : 1.0f / std::sqrt((float) hp.head_dim);
    }

    if (hp.arch == Arch::OLMO2) {
        // OLMo 2: RMS norm on the full Q/K vectors, post norms on the sublayer
        // outputs, no pre-FFN norm, SwiGLU, RoPE NEOX; optional sliding window
        // (pattern 4 when the key is absent).
        hp.rope_type = GGML_ROPE_TYPE_NEOX;
        hp.f_attn_norm = false;
        hp.f_qk_norm_full = true;
        hp.f_post_attn_norm = true;
        hp.f_post_ffn_norm = true;
        hp.swa_window = kr.u32(key("attention.sliding_window").c_str(), 0);
        hp.swa_pattern = kr.u32(key("attention.sliding_window_pattern").c_str(), 4);
        if (hp.swa_pattern < 2) hp.swa_pattern = 4;
        if (hp.swa_window == 0) hp.swa_pattern = 0;
        hp.rope_freq_base_swa = kr.f32(key("rope.freq_base_swa").c_str(), hp.rope_freq_base);
    }

    if (hp.arch == Arch::GEMMA3) {
        hp.rope_type = GGML_ROPE_TYPE_NEOX;
        hp.embedding_scale = std::sqrt((float) hp.n_embd);
        hp.f_qk_norm = true;
        hp.f_geglu = true;
        hp.f_post_attn_norm = true;
        hp.f_post_ffn_norm = true;
        hp.swa_window = kr.u32(key("attention.sliding_window").c_str(), 0);
        hp.swa_pattern = kr.u32(key("attention.sliding_window_pattern").c_str(), 6);
        if (hp.swa_pattern < 2) hp.swa_pattern = 6;
        hp.rope_freq_base_swa = kr.f32(key("rope.freq_base_swa").c_str(), 10000.0f);
        // Optional linear RoPE scaling on the global layers (Gemma 3 4B/12B).
        const std::string rs = kr.str(key("rope.scaling.type").c_str());
        const float factor = kr.f32(key("rope.scaling.factor").c_str(), 0.0f);
        if (rs == "linear" && factor > 1.0f) hp.rope_freq_scale = 1.0f / factor;
        if (hp.swa_window == 0) hp.swa_pattern = 0;  // no window: all layers global
    }

    if (hp.arch == Arch::QWEN3_MOE) {
        hp.n_expert = kr.u32(key("expert_count").c_str(), 0);
        hp.n_expert_used = kr.u32(key("expert_used_count").c_str(), 0);
        hp.n_ff_exp = kr.u32(key("expert_feed_forward_length").c_str(), hp.n_ff);
        hp.n_ff_shexp = 0;
        if (hp.n_ff_exp == 0 && hp.n_expert_used > 0) hp.n_ff_exp = hp.n_ff / hp.n_expert_used;
    }

    if (hp.n_layer == 0 || hp.n_embd == 0 || hp.n_head == 0 || hp.head_dim == 0 || hp.head_dim_v == 0) {
        err = "incomplete hyper-parameters in GGUF metadata";
        cleanup(false);
        return false;
    }

    // ----- device placement (partial offload) -----
    m.layer_dev.assign(hp.n_layer, 0);
    m.head_dev = 0;
    m.gpu_layers_eff = 0;
    m.n_cpu_moe_eff = 0;
    if (env.gpu) {
        const int units = (int) hp.n_layer + 1;  // blocks + output head
        const int ngl = m.n_gpu_layers < 0 ? units : std::min(m.n_gpu_layers, units);
        m.gpu_layers_eff = ngl;
        const int first_gpu = units - ngl;
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            m.layer_dev[il] = ((int) il >= first_gpu) ? 1 : 0;
        }
        m.head_dev = ((int) hp.n_layer >= first_gpu) ? 1 : 0;
        m.n_cpu_moe_eff = std::min(m.n_cpu_moe < 0 ? (int) hp.n_layer : m.n_cpu_moe, (int) hp.n_layer);
    }

    struct Spec {
        std::string name;
        ggml_type type;
        int64_t ne[4];
        size_t off;
        size_t size;
        int shard;
        size_t buf_off;
        bool repack = false;  // stored in CPU_REPACK buffer (CPU runs only)
        int dev = 0;          // 0 = CPU, 1 = GPU
    };
    std::vector<Spec> specs;
    for (int si = 0; si < (int) shards.size(); ++si) {
        gguf_context* g = shards[si].g;
        const int64_t nt = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; ++i) {
            Spec s;
            s.name = gguf_get_tensor_name(g, i);
            s.type = gguf_get_tensor_type(g, i);
            const int64_t* ne = gguf_get_tensor_ne(g, i);
            for (int d = 0; d < 4; ++d) s.ne[d] = ne[d];
            s.off = gguf_get_tensor_offset(g, i);
            s.size = gguf_get_tensor_size(g, i);
            s.shard = si;
            s.buf_off = 0;
            specs.push_back(std::move(s));
        }
    }

    // Llama 3.x stores one global rope frequency-factor table (rope_freqs.weight,
    // F32 [n_rot/2]) that divides the per-pair RoPE frequency. Copy it per layer
    // so each layer's RoPE reads factors on the same device as its weights.
    if (hp.arch == Arch::LLAMA) {
        Spec rf;
        bool has_rf = false;
        for (const auto& s : specs) {
            if (s.name == "rope_freqs.weight") {
                rf = s;
                has_rf = true;
                break;
            }
        }
        if (has_rf) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                Spec c = rf;
                c.name = blk_name((int) il, "rope_freqs.weight");
                specs.push_back(c);
            }
        }
    }

    for (const auto& s : specs) {
        if (s.name == "token_embd.weight") hp.n_vocab = (uint32_t) s.ne[1];
    }
    if (hp.n_vocab == 0) {
        err = "token_embd.weight not found in GGUF";
        cleanup(false);
        return false;
    }

    // Quantized matmul weights that run on the CPU (all weights in CPU mode,
    // and CPU-resident expert/offloaded layers in GPU mode) can live in the
    // CPU backend's CPU_REPACK extra buffer type. The backend repacks them on
    // upload and then uses its interleaved matmul kernels, which are much
    // faster for prefill (and slightly faster for decode).
    ggml_backend_buffer_type_t repack_buft = nullptr;
    // Hybrid GPU/CPU runs keep CPU-resident tensors un-repacked: measured
    // slower than plain CPU kernels for expert layers (see RESULTS).
    ggml_backend_dev_t repack_dev = env.gpu ? nullptr : env.dev;
    if (repack_dev) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(repack_dev);
        auto get_extra = reg ? (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts") : nullptr;
        if (get_extra) {
            for (ggml_backend_buffer_type_t* p = get_extra(repack_dev); p && *p; ++p) {
                const char* nm = ggml_backend_buft_name(*p);
                if (nm && strcmp(nm, "CPU_REPACK") == 0) {
                    repack_buft = *p;
                    break;
                }
            }
        }
    }
    // Decide the device for every tensor:
    //  * token embeddings follow the head device: tied embeddings (no
    //    output.weight) use this tensor as the output head, and a GPU head
    //    must read it on the GPU (otherwise the whole vocab matmul runs on CPU);
    //  * block tensors follow their layer device;
    //  * routed expert tensors (*_exps.weight) of the first --n-cpu-moe layers
    //    stay on CPU even when their layer's attention is on the GPU;
    //  * output head and output_norm follow the head device.
    auto tensor_dev = [&](const Spec& s) -> int {
        if (!env.gpu) return 0;
        if (s.name == "token_embd.weight") return m.head_dev;
        if (s.name == "output.weight" || s.name == "output_norm.weight") return m.head_dev;
        if (s.name.rfind("blk.", 0) == 0) {
            const int il = atoi(s.name.c_str() + 4);
            if (il >= 0 && il < (int) hp.n_layer) {
                const bool is_exps = s.name.find("_exps.") != std::string::npos;
                if (is_exps && il < m.n_cpu_moe_eff) return 0;
                return m.layer_dev[(size_t) il];
            }
        }
        return 0;
    };

    auto can_repack = [&](const Spec& s) -> bool {
        if (!repack_buft || s.dev != 0) return false;
        const bool is_exps = s.name.find("_exps.weight") != std::string::npos;
        const bool is_weight = s.name.size() > 7 && s.name.compare(s.name.size() - 7, 7, ".weight") == 0;
        if (!is_weight || s.name == "token_embd.weight") return false;  // token_embd is also used via GET_ROWS
        if (s.type == GGML_TYPE_F32 || s.type == GGML_TYPE_F16) return false;
        const int nd = s.ne[2] > 1 ? 3 : 2;
        if (is_exps ? nd != 3 : nd != 2) return false;
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 16, nullptr, true});
        if (!ctx) return false;
        ggml_tensor* w = ggml_new_tensor(ctx, s.type, 4, s.ne);
        ggml_tensor* op = nullptr;
        if (is_exps) {
            const int k = (int) std::min<uint32_t>(hp.n_expert_used ? hp.n_expert_used : 8u, (uint32_t) s.ne[2]);
            ggml_tensor* b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.ne[0], k, 4);
            ggml_tensor* ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, 4);
            op = ggml_mul_mat_id(ctx, w, b, ids);
        } else {
            ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.ne[0], 4);
            op = ggml_mul_mat(ctx, w, b);
        }
        ggml_backend_buffer_t dummy = ggml_backend_buft_alloc_buffer(repack_buft, 0);
        w->buffer = dummy;
        const bool ok = ggml_backend_dev_supports_op(repack_dev, op);
        if (dummy) ggml_backend_buffer_free(dummy);
        w->buffer = nullptr;
        ggml_free(ctx);
        return ok;
    };

    // Allocate the weight buffers on the chosen backend devices.
    ggml_backend_buffer_type_t cpu_buft = env.gpu ? env.cpu_buft : env.buft;
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(env.buft), 64);
    const size_t calign = cpu_buft ? std::max<size_t>(ggml_backend_buft_get_alignment(cpu_buft), 64) : 64;
    const size_t ralign = repack_buft ? std::max<size_t>(ggml_backend_buft_get_alignment(repack_buft), 64) : 64;
    size_t gcur = 0, ccur = 0, rcur = 0, wbytes = 0, gbytes = 0, cbytes = 0;
    for (auto& s : specs) {
        s.dev = tensor_dev(s);
        s.repack = can_repack(s);
        wbytes += s.size;
        if (s.dev == 1) {
            gcur = align_up(gcur, align);
            s.buf_off = gcur;
            gcur += s.size;
            gbytes += s.size;
        } else if (s.repack) {
            rcur = align_up(rcur, ralign);
            s.buf_off = rcur;
            rcur += s.size;
            cbytes += s.size;
        } else {
            ccur = align_up(ccur, calign);
            s.buf_off = ccur;
            ccur += s.size;
            cbytes += s.size;
        }
    }
    const size_t gtotal = gcur > 0 ? align_up(gcur, align) : 0;
    const size_t ctotal = ccur > 0 ? align_up(ccur, calign) : 0;
    const size_t rtotal = rcur > 0 ? align_up(rcur, ralign) : 0;
    m.weight_bytes = wbytes;
    m.gpu_bytes = gbytes;
    m.cpu_bytes = cbytes;
    m.buffer_bytes = gtotal + ctotal + rtotal;
    m.repack_bytes = rtotal;
    if (getenv("NYALA_DEBUG")) NYALA_LOG("[debug] weights: total=%.1f MiB repack=%.1f MiB plain_cpu=%.1f MiB gpu=%.1f MiB repack_buft=%s", wbytes / 1048576.0, rtotal / 1048576.0, ctotal / 1048576.0, gtotal / 1048576.0, repack_buft ? ggml_backend_buft_name(repack_buft) : "none");

    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(env.dev, &dev_free, &dev_total);
    if (env.gpu && dev_free > 0 && gtotal + (64ull << 20) > dev_free) {
        char buf[256];
        snprintf(buf, sizeof(buf), "not enough device memory for weights: need %.0f MiB, free %.0f MiB (lower --n-gpu-layers or use --device cpu)", gtotal / 1048576.0, dev_free / 1048576.0);
        err = buf;
        cleanup(false);
        return false;
    }

    ggml_backend_buffer_type_t main_buft = env.gpu ? env.buft : cpu_buft;
    const size_t main_total = env.gpu ? gtotal : ctotal;
    if (main_total > 0) {
        m.wbuf = ggml_backend_buft_alloc_buffer(main_buft, main_total);
        if (!m.wbuf) {
            err = "failed to allocate weight buffer (" + std::to_string(main_total >> 20) + " MiB) on " + ggml_backend_dev_name(env.dev);
            cleanup(false);
            return false;
        }
    }
    if (env.gpu && ctotal > 0) {
        m.wbuf_cpu = ggml_backend_buft_alloc_buffer(cpu_buft, ctotal);
        if (!m.wbuf_cpu) {
            err = "failed to allocate CPU weight buffer (" + std::to_string(ctotal >> 20) + " MiB)";
            cleanup(false);
            return false;
        }
    }
    if (rtotal > 0) {
        m.wbuf_repack = ggml_backend_buft_alloc_buffer(repack_buft, rtotal);
        if (!m.wbuf_repack) {
            err = "failed to allocate CPU repack weight buffer (" + std::to_string(rtotal >> 20) + " MiB)";
            cleanup(false);
            return false;
        }
    }

    ggml_init_params wp{ggml_tensor_overhead() * (specs.size() + 64) + (8u << 20), nullptr, true};
    m.wctx = ggml_init(wp);
    if (!m.wctx) {
        err = "ggml_init failed for weight metadata";
        cleanup(true);
        return false;
    }

    uint8_t* base = m.wbuf ? (uint8_t*) ggml_backend_buffer_get_base(m.wbuf) : nullptr;
    uint8_t* cbase = m.wbuf_cpu ? (uint8_t*) ggml_backend_buffer_get_base(m.wbuf_cpu) : nullptr;
    uint8_t* rbase = m.wbuf_repack ? (uint8_t*) ggml_backend_buffer_get_base(m.wbuf_repack) : nullptr;
    for (const auto& s : specs) {
        ggml_tensor* t = ggml_new_tensor(m.wctx, s.type, 4, s.ne);
        ggml_set_name(t, s.name.c_str());
        ggml_backend_buffer_t b;
        uint8_t* bp;
        if (s.dev == 1) {
            b = m.wbuf; bp = base;
        } else if (s.repack) {
            b = m.wbuf_repack; bp = rbase;
        } else if (env.gpu) {
            b = m.wbuf_cpu; bp = cbase;
        } else {
            b = m.wbuf; bp = base;
        }
        if (ggml_backend_tensor_alloc(b, t, bp + s.buf_off) != GGML_STATUS_SUCCESS) {
            err = "backend tensor allocation failed: " + s.name;
            cleanup(true);
            return false;
        }
        m.w[s.name] = t;
    }
    if (m.wbuf) ggml_backend_buffer_set_usage(m.wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (m.wbuf_cpu) ggml_backend_buffer_set_usage(m.wbuf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (m.wbuf_repack) ggml_backend_buffer_set_usage(m.wbuf_repack, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (!model_validate(m, err)) {
        cleanup(true);
        return false;
    }

    // Copy tensor data into the buffer.
    const double tc0 = now_ms();
    size_t loaded = 0;
    for (int si = 0; si < (int) shards.size(); ++si) {
        ShardFile& sh = shards[si];
        const size_t data_off = gguf_get_data_offset(sh.g);
        std::vector<const Spec*> list;
        for (const auto& s : specs) {
            if (s.shard == si) list.push_back(&s);
        }
#ifdef _WIN32
        HANDLE hf = CreateFileA(sh.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            err = "cannot open shard file: " + sh.path;
            cleanup(true);
            return false;
        }
        LARGE_INTEGER fsz{};
        GetFileSizeEx(hf, &fsz);
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        const uint8_t* map = hm ? (const uint8_t*) MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0) : nullptr;
        if (!hm || !map) {
            if (hm) CloseHandle(hm);
            CloseHandle(hf);
            err = "cannot map shard file: " + sh.path;
            cleanup(true);
            return false;
        }
        for (const Spec* s : list) {
            const size_t abs = data_off + s->off;
            if (abs + s->size > (size_t) fsz.QuadPart) {
                UnmapViewOfFile(map);
                CloseHandle(hm);
                CloseHandle(hf);
                err = "tensor data out of bounds: " + s->name;
                cleanup(true);
                return false;
            }
            ggml_backend_tensor_set(m.w[s->name], map + abs, 0, s->size);
            loaded++;
        }
        UnmapViewOfFile(map);
        CloseHandle(hm);
        CloseHandle(hf);
#else
        FILE* f = fopen(sh.path.c_str(), "rb");
        if (!f) {
            err = "cannot open shard file: " + sh.path;
            cleanup(true);
            return false;
        }
        std::vector<uint8_t> chunk(8u << 20);
        for (const Spec* s : list) {
            ggml_tensor* t = m.w[s->name];
            size_t done = 0;
            const uint64_t abs = (uint64_t) data_off + s->off;
            while (done < s->size) {
                const size_t n = std::min(chunk.size(), s->size - done);
                if (_fseeki64(f, (int64_t)(abs + done), SEEK_SET) != 0 || fread(chunk.data(), 1, n, f) != n) {
                    fclose(f);
                    err = "read failed: " + s->name;
                    cleanup(true);
                    return false;
                }
                ggml_backend_tensor_set(t, chunk.data(), done, n);
                done += n;
            }
            loaded++;
        }
        fclose(f);
#endif
    }
    m.load_copy_ms = now_ms() - tc0;
    cleanup(false);  // free GGUF metadata, keep weight buffer/context

    m.load_ms = now_ms() - t0;
    (void) loaded;
    return true;
}

bool kv_type_from_name(const std::string& s, ggml_type& out) {
    std::string l;
    for (char c : s) l += (char) std::tolower((unsigned char) c);
    if (l == "f16" || l == "fp16" || l == "half") { out = GGML_TYPE_F16; return true; }
    if (l == "f32" || l == "fp32") { out = GGML_TYPE_F32; return true; }
    if (l == "q8_0" || l == "q8") { out = GGML_TYPE_Q8_0; return true; }
    if (l == "q4_0" || l == "q4") { out = GGML_TYPE_Q4_0; return true; }
    return false;
}

bool model_fit_plan(const std::string& path, const GgmlEnv& env, const FitOptions& opt, FitPlan& plan, std::string& err) {
    plan = FitPlan();
    err.clear();
    plan.kv_k = opt.kv_k;
    plan.kv_v = opt.kv_v;
    plan.ctx = opt.ctx > 0 ? opt.ctx : 4096;

    const std::vector<std::string> shards = gguf_discover_shards(path);
    ggml_context* mctx0 = nullptr;
    gguf_context* g0 = gguf_init_from_file(shards[0].c_str(), {true, &mctx0});
    if (!g0) {
        err = "cannot open GGUF: " + path;
        return false;
    }
    const KeyReader kr{g0};
    const std::string arch = kr.str("general.architecture");
    const std::string A = arch + ".";
    auto key = [&](const char* suffix) { return A + suffix; };
    const uint32_t n_layer = kr.u32(key("block_count").c_str(), 0);
    const uint32_t n_embd = kr.u32(key("embedding_length").c_str(), 0);
    const uint32_t n_head = kr.u32(key("attention.head_count").c_str(), 0);
    const uint32_t n_head_kv = kr.u32(key("attention.head_count_kv").c_str(), n_head);
    const uint32_t head_dim = kr.u32(key("attention.key_length").c_str(), n_head ? n_embd / n_head : 0);
    const uint32_t head_dim_v = kr.u32(key("attention.value_length").c_str(), head_dim);
    const uint32_t n_ctx_train = kr.u32(key("context_length").c_str(), 0);
    const uint32_t n_expert = kr.u32(key("expert_count").c_str(), 0);
    // Gemma 3 sliding-window pattern: local layers need only a ring cache.
    const uint32_t swa_window = kr.u32(key("attention.sliding_window").c_str(), 0);
    const bool is_gpt_oss = (arch == "gpt-oss" || arch == "gptoss");
    const uint32_t def_pattern = is_gpt_oss ? 2 : (arch == "gemma2" ? 2 : (arch == "olmo2" ? 4 : 6));
    uint32_t swa_pattern = kr.u32(key("attention.sliding_window_pattern").c_str(), def_pattern);
    if (swa_pattern < 2) swa_pattern = def_pattern;
    if (swa_window == 0) swa_pattern = 0;
    if (n_layer == 0 || n_embd == 0 || head_dim == 0 || head_dim_v == 0) {
        err = "incomplete hyper-parameters in GGUF metadata";
        gguf_free(g0);
        if (mctx0) ggml_free(mctx0);
        return false;
    }

    std::vector<size_t> dense(n_layer, 0), exps(n_layer, 0);
    size_t head_bytes = 0, total_bytes = 0;
    for (size_t si = 0; si < shards.size(); ++si) {
        gguf_context* g = g0;
        ggml_context* smctx = mctx0;
        if (si > 0) {
            smctx = nullptr;
            g = gguf_init_from_file(shards[si].c_str(), {true, &smctx});
            if (!g) {
                err = "cannot open GGUF: " + shards[si];
                gguf_free(g0);
                if (mctx0) ggml_free(mctx0);
                return false;
            }
        }
        const int64_t nt = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; ++i) {
            const std::string name = gguf_get_tensor_name(g, i);
            const size_t sz = gguf_get_tensor_size(g, i);
            total_bytes += sz;
            // token_embd follows the head device: it is the output head when
            // embeddings are tied (no output.weight), so a GPU head needs it on
            // the GPU. output tensors also follow the head device; block
            // tensors follow their layer.
            if (name == "token_embd.weight" || name == "output.weight" || name == "output_norm.weight") {
                head_bytes += sz;
            } else if (name.rfind("blk.", 0) == 0) {
                const int il = atoi(name.c_str() + 4);
                if (il >= 0 && il < (int) n_layer) {
                    if (name.find("_exps.weight") != std::string::npos) exps[(size_t) il] += sz;
                    else dense[(size_t) il] += sz;
                }
            }
        }
        if (si > 0) {
            gguf_free(g);
            if (smctx) ggml_free(smctx);
        }
    }
    gguf_free(g0);
    if (mctx0) ggml_free(mctx0);
    plan.weights_bytes = total_bytes;

    if (!env.gpu) {
        int ctx = opt.ctx > 0 ? opt.ctx : 4096;
        if (n_ctx_train > 0 && ctx > (int) n_ctx_train) ctx = (int) n_ctx_train;
        plan.ok = true;
        plan.gpu = false;
        plan.ctx = ctx;
        plan.n_units = (int) n_layer + 1;
        plan.n_layer = (int) n_layer;
        plan.full_gpu = false;
        char buf[256];
        snprintf(buf, sizeof(buf), "device=%s (CPU): no GPU placement needed, weights=%.0f MiB, ctx=%d", ggml_backend_dev_name(env.dev), total_bytes / 1048576.0, ctx);
        plan.note = buf;
        return true;
    }

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(env.dev, &free_mem, &total_mem);
    size_t base = free_mem;
    if (opt.max_vram_bytes > 0 && (base == 0 || opt.max_vram_bytes < base)) base = opt.max_vram_bytes;
    const size_t allowed = base > opt.margin_bytes ? base - opt.margin_bytes : 0;
    plan.free_bytes = free_mem;
    plan.budget_bytes = allowed;
    if (base == 0 || allowed == 0) {
        char buf[256];
        snprintf(buf, sizeof(buf), "device budget too small (free=%.0f MiB, cap=%.0f MiB, margin=%.0f MiB)", free_mem / 1048576.0, opt.max_vram_bytes / 1048576.0,
                 opt.margin_bytes / 1048576.0);
        err = buf;
        return false;
    }

    // Engine KV layout matches HParams::kv_embd(): kv_heads * head_dim_v for K and V.
    const size_t n_embd_k = (size_t) n_head_kv * head_dim_v;
    const size_t n_embd_v = (size_t) n_head_kv * head_dim_v;
    const int units = (int) n_layer + 1;  // blocks + output head
    const int max_ngl = opt.n_gpu_layers < 0 ? units : std::min(opt.n_gpu_layers, units);
    const int min_ncmoe = std::min(std::max(opt.n_cpu_moe, 0), (int) n_layer);
    int desired_ctx = opt.ctx > 0 ? opt.ctx : 4096;
    if (n_ctx_train > 0 && desired_ctx > (int) n_ctx_train) desired_ctx = (int) n_ctx_train;
    if (desired_ctx < 256) desired_ctx = 256;

    // Quality tiers: the requested KV type and q8_0 (near-f16 with rotation)
    // are tried before q4_0, which stays lossy even with rotation. Within a
    // tier the planner maximizes GPU layer units, then prefers the requested
    // KV type, then fewer routed experts on CPU.
    // KV rows per layer: sliding-window layers keep a ring of
    // pad(swa_window + 255, 256) rows (engine uses n_batch >= 256); global
    // layers keep the full context. Approximated per layer for the planner.
    const bool has_swa = swa_window > 0 && swa_pattern > 1;
    int n_swa_layers = 0;
    if (has_swa) for (uint32_t il = 0; il < n_layer; ++il) if ((il % swa_pattern) != (swa_pattern - 1)) n_swa_layers++;
    const size_t swa_ring_fit = has_swa ? (size_t) (((int) swa_window + 255 + 255) / 256 * 256) : 0;
    auto kv_rows_avg = [&](int ctx) -> double {
        const size_t cp = (size_t) ((ctx + 255) / 256 * 256);
        const size_t sw = std::min(cp, swa_ring_fit);
        return ((double) (n_layer - n_swa_layers) * (double) cp + (double) n_swa_layers * (double) sw) / (double) n_layer;
    };
    auto gkv_for = [&](int ctx, int ngl, size_t per) -> size_t { return (size_t) ((double) (ngl - 1) * (double) per * kv_rows_avg(ctx)); };

    std::vector<std::pair<ggml_type, ggml_type>> kvs_good, kvs_poor;
    kvs_good.push_back({opt.kv_k, opt.kv_v});
    if (opt.kv_k == opt.kv_v && opt.kv_k == GGML_TYPE_F16) kvs_good.push_back({GGML_TYPE_Q8_0, GGML_TYPE_Q8_0});
    if (opt.kv_k == opt.kv_v && (opt.kv_k == GGML_TYPE_F16 || opt.kv_k == GGML_TYPE_Q8_0)) kvs_poor.push_back({GGML_TYPE_Q4_0, GGML_TYPE_Q4_0});
    auto kv_rank = [&](ggml_type kk, ggml_type kv) { return (kk == opt.kv_k && kv == opt.kv_v) ? 0 : (kk == GGML_TYPE_Q8_0 ? 1 : 2); };

    struct Cand {
        bool found = false;
        int ngl = 0, ncmoe = 0, ctx = 0;
        ggml_type kk = GGML_TYPE_F16, kv = GGML_TYPE_F16;
        size_t gw = 0, gkv = 0;
    };
    auto try_ctx = [&](int ctx, const std::vector<std::pair<ggml_type, ggml_type>>& kvs, Cand& best) -> bool {
        for (const auto& p : kvs) {
            const size_t k_per = ggml_row_size(p.first, (int64_t) n_embd_k);
            const size_t v_per = ggml_row_size(p.second, (int64_t) n_embd_v);
            for (int ngl = max_ngl; ngl >= 1; --ngl) {
                const int first_gpu = units - ngl;
                const size_t gkv = gkv_for(ctx, ngl, k_per + v_per);
                const int ncmoe_end = n_expert > 0 ? (int) n_layer : min_ncmoe;
                bool any = false;
                for (int ncmoe = min_ncmoe; ncmoe <= ncmoe_end; ++ncmoe) {
                    size_t gw = head_bytes;  // ngl >= 1: output head is on the GPU
                    for (int il = std::max(0, first_gpu); il < (int) n_layer; ++il) {
                        gw += dense[(size_t) il];
                        if (il >= ncmoe) gw += exps[(size_t) il];
                    }
                    if (gw + gkv > allowed) continue;
                    const int rank = kv_rank(p.first, p.second);
                    const int best_rank = kv_rank(best.kk, best.kv);
                    const bool better = !best.found || ngl > best.ngl ||
                                        (ngl == best.ngl && rank < best_rank) ||
                                        (ngl == best.ngl && rank == best_rank && ncmoe < best.ncmoe);
                    if (better) {
                        best.found = true;
                        best.ngl = ngl;
                        best.ncmoe = ncmoe;
                        best.ctx = ctx;
                        best.kk = p.first;
                        best.kv = p.second;
                        best.gw = gw;
                        best.gkv = gkv;
                    }
                    any = true;
                }
                // Lower ngl cannot beat a fitting ngl for this KV type (ngl is the top key).
                if (any) break;
            }
        }
        return best.found;
    };

    Cand best;
    auto try_all_at = [&](int ctx) -> bool {
        if (try_ctx(ctx, kvs_good, best)) return true;
        if (try_ctx(ctx, kvs_poor, best)) return true;
        return false;
    };
    if (!try_all_at(desired_ctx)) {
        // Last resort: shrink context (2048, 1024, 512, 256) before giving up.
        for (int c = 2048; c >= 256; c /= 2) {
            if (c >= desired_ctx) continue;
            if (try_all_at(c)) break;
        }
    }
    if (!best.found) {
        char buf[384];
        snprintf(buf, sizeof(buf),
                 "model does not fit in %.0f MiB device budget (weights=%.0f MiB; free=%.0f MiB, margin=%.0f MiB, cap=%.0f MiB); use --device cpu or allow more memory",
                 allowed / 1048576.0, total_bytes / 1048576.0, free_mem / 1048576.0, opt.margin_bytes / 1048576.0, opt.max_vram_bytes / 1048576.0);
        err = buf;
        return false;
    }

    bool grown = false;
    if (opt.ctx == 0) {
        const size_t per_layer = ggml_row_size(best.kk, (int64_t) n_embd_k) + ggml_row_size(best.kv, (int64_t) n_embd_v);
        const size_t gkv_tok = (size_t) (best.ngl - 1) * per_layer;
        if (gkv_tok > 0) {
            const size_t avail = allowed > best.gw ? allowed - best.gw : 0;
            int cap = 32768;
            if (has_swa) cap = n_ctx_train > 0 ? std::min<int>((int) n_ctx_train, 131072) : 65536;
            if (n_ctx_train > 0 && cap > (int) n_ctx_train) cap = (int) n_ctx_train / 256 * 256;
            int c;
            if (has_swa && per_layer > 0) {
                // Largest context whose KV fits: sliding-window rows are capped
                // at the ring size, so long contexts cost much less.
                int lo = best.ctx / 256, hi = cap / 256;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) / 2;
                    if (gkv_for(mid * 256, best.ngl, per_layer) <= avail) lo = mid;
                    else hi = mid - 1;
                }
                c = lo * 256;
            } else {
                c = (int) (avail / gkv_tok);
                c = (c / 256) * 256;
            }
            if (c < 256) c = 256;
            if (n_ctx_train > 0 && c > (int) n_ctx_train) c = (int) n_ctx_train / 256 * 256;
            if (c > cap) c = cap;
            if (c > best.ctx) {
                best.ctx = c;
                best.gkv = gkv_for(c, best.ngl, per_layer);
                grown = true;
            }
        }
    }

    plan.ok = true;
    plan.gpu = true;
    plan.n_gpu_layers = best.ngl;
    plan.n_cpu_moe = best.ncmoe;
    plan.kv_k = best.kk;
    plan.kv_v = best.kv;
    plan.ctx = best.ctx;
    plan.est_gpu_weights = best.gw;
    plan.est_gpu_kv = best.gkv;
    plan.spare_bytes = allowed > best.gw + best.gkv ? allowed - best.gw - best.gkv : 0;
    plan.n_units = units;
    plan.n_layer = (int) n_layer;
    plan.full_gpu = best.ngl == units && (n_expert == 0 || best.ncmoe == 0);
    char buf[768];
    const std::string cap_str = opt.max_vram_bytes > 0 ? std::to_string(opt.max_vram_bytes >> 20) + " MiB" : std::string("none");
    snprintf(buf, sizeof(buf),
             "device=%s free=%.0f MiB cap=%s margin=%.0f MiB allowed=%.0f MiB | weights=%.0f MiB | plan gpu_layers=%d/%d n_cpu_moe=%d/%u kv=%s/%s ctx=%d%s | est gpu_weights=%.0f MiB gpu_kv=%.0f MiB spare=%.0f MiB",
             ggml_backend_dev_name(env.dev), free_mem / 1048576.0, cap_str.c_str(), opt.margin_bytes / 1048576.0, allowed / 1048576.0, total_bytes / 1048576.0,              best.ngl,
             units, best.ncmoe, n_layer, ggml_type_name(best.kk), ggml_type_name(best.kv), best.ctx,
             (std::string(grown ? " (grown)" : "") + (kv_rank(best.kk, best.kv) == 2 ? " (q4_0 KV is lossy)" : "")).c_str(), best.gw / 1048576.0, best.gkv / 1048576.0,
             plan.spare_bytes / 1048576.0);
    plan.note = buf;
    return true;
}

static std::string plan_json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

std::string plan_json(const AutoPlan& p) {
    char buf[768];
    snprintf(buf, sizeof(buf),
             "{\"mode\":\"%s\",\"device\":\"%s\",\"gpu\":%s,\"fallback\":%s,\"gpu_layers\":%d,\"units\":%d,\"n_cpu_moe\":%d,\"layers\":%d,\"context\":%d,\"batch\":%d,"
             "\"kv_k\":\"%s\",\"kv_v\":\"%s\",\"weights_mib\":%.1f,\"est_gpu_weights_mib\":%.1f,\"est_gpu_kv_mib\":%.1f,\"spare_mib\":%.1f,\"reason\":\"%s\"}",
             plan_json_escape(p.mode).c_str(), plan_json_escape(p.device).c_str(), p.gpu ? "true" : "false", p.fallback ? "true" : "false", p.n_gpu_layers, p.n_units, p.n_cpu_moe, p.n_layer, p.ctx, p.batch,
             plan_json_escape(p.kv_k).c_str(), plan_json_escape(p.kv_v).c_str(), p.weights_bytes / 1048576.0, p.est_gpu_weights / 1048576.0, p.est_gpu_kv / 1048576.0,
             p.spare_bytes / 1048576.0, plan_json_escape(p.reason).c_str());
    return buf;
}

int model_auto_ctx(const Model& m, const GgmlEnv& env, ggml_type kv_type_k, ggml_type kv_type_v) {
    // Auto-fit: use the largest KV cache (multiple of 256 tokens) that fits in
    // the free device memory, keeping 256 MiB of headroom for compute buffers.
    // With partial offload only GPU weights and GPU-resident layers' KV count.
    const HParams& hp = m.hp;
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(env.dev, &free_mem, &total_mem);
    const size_t n_embd_k = (size_t) hp.kv_embd();
    const size_t n_embd_v = (size_t) hp.head_dim_v * hp.kv_heads();
    size_t kv_per_tok = ggml_row_size(kv_type_k, (int64_t) n_embd_k) + ggml_row_size(kv_type_v, (int64_t) n_embd_v);
    if (env.gpu && hp.n_layer > 0) {
        size_t gpu_layers = 0;
        for (int d : m.layer_dev) if (d == 1) gpu_layers++;
        kv_per_tok = kv_per_tok / hp.n_layer * gpu_layers;
    }
    const size_t used_gpu = m.gpu_bytes;
    const size_t headroom = 256ull << 20;
    const size_t used = used_gpu + headroom;
    const size_t avail = free_mem > used ? free_mem - used : 0;
    // Gemma 3 sliding-window layers hold a fixed-size ring, so only the global
    // layers grow with the context.
    const bool has_swa = hp.has_swa();
    int n_swa_layers = 0;
    if (has_swa) for (uint32_t il = 0; il < hp.n_layer; ++il) if (hp.is_swa(il)) n_swa_layers++;
    const size_t swa_ring = has_swa ? (size_t) (((int) hp.swa_window + 255 + 255) / 256 * 256) : 0;
    int ctx;
    int cap = has_swa ? (hp.n_ctx_train > 0 ? std::min<int>((int) hp.n_ctx_train, 131072) : 65536) : 32768;
    if (hp.n_ctx_train > 0 && cap > (int) hp.n_ctx_train) cap = (int) hp.n_ctx_train / 256 * 256;
    if (has_swa && hp.n_layer > 0) {
        const double s_tok = (double) kv_per_tok * (double) n_swa_layers / (double) hp.n_layer;
        const double g_tok = (double) kv_per_tok * (double) (hp.n_layer - n_swa_layers) / (double) hp.n_layer;
        const size_t fixed = (size_t) (s_tok * (double) swa_ring);
        if (avail <= fixed || g_tok <= 0.0) ctx = (int) ((double) avail / (s_tok + g_tok));
        else ctx = (int) ((double) (avail - fixed) / g_tok);
    } else {
        ctx = kv_per_tok ? (int) (avail / kv_per_tok) : 4096;
    }
    ctx = (ctx / 256) * 256;
    if (ctx < 256) ctx = 256;
    if (hp.n_ctx_train > 0 && (uint32_t) ctx > hp.n_ctx_train) ctx = (int) (hp.n_ctx_train / 256 * 256);
    if (ctx > cap) ctx = cap;
    NYALA_LOG("[mem] -c auto: context=%d (free=%.0f MiB, gpu weights=%.0f MiB, gpu kv/token=%.0f KiB)", ctx, free_mem / 1048576.0, used_gpu / 1048576.0, kv_per_tok / 1024.0);
    return ctx;
}

void model_free(Model& m) {
    if (m.wbuf) {
        ggml_backend_buffer_free(m.wbuf);
        m.wbuf = nullptr;
    }
    if (m.wbuf_cpu) {
        ggml_backend_buffer_free(m.wbuf_cpu);
        m.wbuf_cpu = nullptr;
    }
    if (m.wbuf_repack) {
        ggml_backend_buffer_free(m.wbuf_repack);
        m.wbuf_repack = nullptr;
    }
    if (m.wctx) {
        ggml_free(m.wctx);
        m.wctx = nullptr;
    }
    m.w.clear();
}

}  // namespace nyala
