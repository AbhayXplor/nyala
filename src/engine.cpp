// engine.cpp - KV cache, graph building (Qwen3 dense, Granite MoE) and execution.
//
// Two execution paths share one graph builder:
//  - prefill (n_tokens > 1): a fresh graph per batch;
//  - decode  (n_tokens == 1): a persistent graph that is reused across steps.
//
// The KV cache layout is 2D [kv_embd, n_ctx_pad] per layer (F16, position rows).
// New K/V rows are written with ggml_set_rows using an index input tensor, and
// attention reads a view whose width is padded up to a multiple of kv_pad (256).
// Together this keeps graph node shapes and pointers stable while n_past grows,
// which lets the backend capture and replay the decode graph (CUDA graph).
#include "nyala.h"

#include <algorithm>
#include <cassert>
#include <numeric>

namespace nyala {

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------
static uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}

static float rng_f32(uint64_t& s) {
    return (float) ((rng_next(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

int sample_token(const float* logits, int n_vocab, const SamplerCfg& cfg, const std::vector<int>& history, uint64_t& rng_state) {
    if (n_vocab <= 0) return 0;
    if (cfg.temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > bv) {
                bv = logits[i];
                best = i;
            }
        }
        return best;
    }

    std::vector<float> l(logits, logits + n_vocab);
    if (cfg.repeat_penalty != 1.0f && cfg.repeat_last_n > 0) {
        const int from = std::max(0, (int) history.size() - cfg.repeat_last_n);
        for (int i = from; i < (int) history.size(); ++i) {
            const int t = history[(size_t) i];
            if (t >= 0 && t < n_vocab) l[(size_t) t] = l[(size_t) t] > 0.0f ? l[(size_t) t] / cfg.repeat_penalty : l[(size_t) t] * cfg.repeat_penalty;
        }
    }

    const int k = cfg.top_k > 0 ? std::min(cfg.top_k, n_vocab) : n_vocab;
    std::vector<int> idx((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) idx[(size_t) i] = i;
    auto cmp = [&](int a, int b) { return l[(size_t) a] > l[(size_t) b]; };
    if (k < n_vocab) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
    } else {
        std::sort(idx.begin(), idx.end(), cmp);
    }

    const float maxv = l[(size_t) idx[0]];
    std::vector<double> probs((size_t) k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::exp(((double) l[(size_t) idx[(size_t) i]] - maxv) / cfg.temp);
        sum += probs[(size_t) i];
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] /= sum;

    int limit = k;
    if (cfg.top_p < 1.0f) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[(size_t) i];
            if (cum >= (double) cfg.top_p) {
                limit = i + 1;
                break;
            }
        }
    }
    double total = 0.0;
    for (int i = 0; i < limit; ++i) total += probs[(size_t) i];
    const double r = (double) rng_f32(rng_state) * total;
    double cum = 0.0;
    for (int i = 0; i < limit; ++i) {
        cum += probs[(size_t) i];
        if (r <= cum) return idx[(size_t) i];
    }
    return idx[(size_t) limit - 1];
}

int argmax_logits(const float* v, int n) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; ++i) {
        if (v[i] > bv) {
            bv = v[i];
            best = i;
        }
    }
    return best;
}

std::vector<int> ngram_draft(const std::vector<int>& history, int max_draft, int min_match) {
    std::vector<int> out;
    const int H = (int) history.size();
    const int m = std::max(1, min_match);
    if (max_draft <= 0 || H <= m) return out;
    const int last_start = H - m;
    const int limit = std::max(0, H - 1024);
    for (int pos = last_start - 1; pos >= limit; --pos) {
        bool eq = true;
        for (int j = 0; j < m; ++j) {
            if (history[(size_t) (pos + j)] != history[(size_t) (last_start + j)]) {
                eq = false;
                break;
            }
        }
        if (!eq) continue;
        const int from = pos + m;
        for (int k = 0; k < max_draft && from + k < H; ++k) out.push_back(history[(size_t) (from + k)]);
        if (!out.empty()) return out;
    }
    return out;
}

static int pad_up(int v, int a) { return (v + a - 1) / a * a; }

// Orthonormal Sylvester Hadamard matrix (entries +-1/sqrt(n)), symmetric and
// orthogonal: H H^T = I. Returns n*n row-major floats.
static std::vector<float> hadamard_matrix(int n) {
    std::vector<float> h(1, 1.0f);
    for (int m = 1; m < n; m *= 2) {
        std::vector<float> next((size_t) 4 * m * m);
        for (int r = 0; r < 2 * m; ++r) {
            for (int c = 0; c < 2 * m; ++c) {
                const float s = ((r < m) == (c < m)) ? 1.0f : -1.0f;
                next[(size_t) r * 2 * m + c] = s * h[(size_t) (r % m) * m + (c % m)];
            }
        }
        h.swap(next);
    }
    const float inv = 1.0f / std::sqrt((float) n);
    for (float& v : h) v *= inv;
    return h;
}

// Rotation block size: head dims that are a power of two in [64, 512].
static int rot_size(int d) {
    if (d < 64 || d > 512) return 0;
    return (d & (d - 1)) == 0 ? d : 0;
}

// ---------------------------------------------------------------------------
// Graph helpers
// ---------------------------------------------------------------------------
struct BuildCtx {
    Engine* e = nullptr;
    const Model* m = nullptr;
    ggml_context* ctx = nullptr;
    ggml_cgraph* gf = nullptr;
    ggml_tensor* inp_pos = nullptr;
    ggml_tensor* inp_k_idxs = nullptr;  // I64[n_tokens], destination rows in the KV cache
    ggml_tensor* inp_k_idxs_swa = nullptr;  // Gemma 3 ring rows: pos % swa_cache_rows
    ggml_tensor* mask = nullptr;        // F32/F16[n_kv_pad, n_tokens] causal mask
    ggml_tensor* mask_swa = nullptr;    // Gemma 3: sliding-window mask for local layers
    int n_past = 0;
    int n_tokens = 0;
    int n_kv = 0;  // padded KV view width (bucket)
};

static ggml_tensor* rms_w(ggml_context* ctx, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// Manual (non-flash) attention over the KV cache range [0, n_kv), where n_kv is
// the padded bucket width; positions >= n_past + n_tokens are masked out.
static ggml_tensor* build_attention(BuildCtx& b, int il, ggml_tensor* x, bool qk_norm) {
    const HParams& hp = b.m->hp;
    ggml_context* ctx = b.ctx;
    const Model& m = *b.m;
    const int64_t hd = hp.head_dim;
    const int64_t hdv = hp.head_dim_v;
    const int64_t n_head = hp.n_head;
    const int64_t n_kv_heads = hp.kv_heads();
    const int64_t n_tokens = b.n_tokens;
    // Gemma 3 sliding-window layers use a packed ring cache of swa_cache_rows
    // rows; the attention view and the window mask span min(bucket, ring) rows.
    const bool swa_ring = hp.is_swa((uint32_t) il) && b.e->swa_cache_rows > 0;
    const int64_t n_kv = swa_ring ? std::min<int64_t>(b.n_kv, b.e->swa_cache_rows) : b.n_kv;
    ggml_tensor* kidx = (swa_ring && b.inp_k_idxs_swa) ? b.inp_k_idxs_swa : b.inp_k_idxs;
    const int64_t n_embd_k = (int64_t) hp.kv_embd();
    const int64_t n_embd_v = hdv * n_kv_heads;

    ggml_tensor* wq = m.blk(il, "attn_q.weight");
    ggml_tensor* wk = m.blk(il, "attn_k.weight");
    ggml_tensor* wv = m.blk(il, "attn_v.weight");
    ggml_tensor* wo = m.blk(il, "attn_output.weight");

    ggml_tensor* q = ggml_mul_mat(ctx, wq, x);
    ggml_tensor* k = ggml_mul_mat(ctx, wk, x);
    ggml_tensor* v = ggml_mul_mat(ctx, wv, x);
    // Optional Q/K/V biases (Qwen2): 1D bias broadcasts over the token column.
    if (ggml_tensor* bq = m.blk(il, "attn_q.bias")) q = ggml_add(ctx, q, bq);
    if (ggml_tensor* bk = m.blk(il, "attn_k.bias")) k = ggml_add(ctx, k, bk);
    if (ggml_tensor* bv = m.blk(il, "attn_v.bias")) v = ggml_add(ctx, v, bv);
    // OLMo 2: RMS norm over the whole Q/K projection before splitting into heads.
    if (hp.f_qk_norm_full) {
        q = rms_w(ctx, q, m.blk(il, "attn_q_norm.weight"), hp.rms_eps);
        k = rms_w(ctx, k, m.blk(il, "attn_k_norm.weight"), hp.rms_eps);
    }

    q = ggml_reshape_3d(ctx, q, hd, n_head, n_tokens);
    k = ggml_reshape_3d(ctx, k, hd, n_kv_heads, n_tokens);
    v = ggml_reshape_3d(ctx, v, hdv, n_kv_heads, n_tokens);

    if (qk_norm) {
        q = rms_w(ctx, q, m.blk(il, "attn_q_norm.weight"), hp.rms_eps);
        k = rms_w(ctx, k, m.blk(il, "attn_k_norm.weight"), hp.rms_eps);
    }

    // Llama 3.x RoPE frequency factors (per-layer copy, or the global tensor).
    ggml_tensor* rope_ff = m.blk(il, "rope_freqs.weight");
    if (!rope_ff) rope_ff = m.get("rope_freqs.weight");
    // Gemma 3: sliding-window layers use their own RoPE base and no scaling.
    float rope_base = hp.rope_freq_base;
    float rope_scale = hp.rope_freq_scale;
    if (hp.arch == Arch::GEMMA3 && hp.is_swa((uint32_t) il)) {
        rope_base = hp.rope_freq_base_swa;
        rope_scale = 1.0f;
    }
    q = ggml_rope_ext(ctx, q, b.inp_pos, rope_ff, (int) hp.n_rot, hp.rope_type, hp.rope_n_ctx_orig, rope_base, rope_scale, hp.rope_ext_factor, hp.rope_attn_factor, hp.rope_beta_fast, hp.rope_beta_slow);
    k = ggml_rope_ext(ctx, k, b.inp_pos, rope_ff, (int) hp.n_rot, hp.rope_type, hp.rope_n_ctx_orig, rope_base, rope_scale, hp.rope_ext_factor, hp.rope_attn_factor, hp.rope_beta_fast, hp.rope_beta_slow);

    // Quantized KV rotation: rotate Q/K with one orthonormal Hadamard matrix and
    // V with another (unrotated again after attention). The same matrix per
    // layer lives on the device that owns the layer's KV cache.
    if (b.e->kv_rot_eff) {
        const bool on_gpu = b.e->env->gpu && il < (int) m.layer_dev.size() && m.layer_dev[il] == 1;
        ggml_tensor* hk = on_gpu ? b.e->rot_hk : (b.e->env->gpu ? b.e->rot_hk_cpu : b.e->rot_hk);
        ggml_tensor* hv = on_gpu ? b.e->rot_hv : (b.e->env->gpu ? b.e->rot_hv_cpu : b.e->rot_hv);
        auto rotate = [&](ggml_tensor* t, ggml_tensor* H, int64_t d, int64_t nh, int64_t nt) -> ggml_tensor* {
            ggml_tensor* t2 = ggml_reshape_2d(ctx, t, d, nh * nt);  // one column per head vector
            ggml_tensor* r = ggml_mul_mat(ctx, H, t2);
            ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
            return ggml_reshape_3d(ctx, r, d, nh, nt);
        };
        q = rotate(q, hk, hd, n_head, n_tokens);
        k = rotate(k, hk, hd, n_kv_heads, n_tokens);
        v = rotate(v, hv, hdv, n_kv_heads, n_tokens);
    }

    ggml_tensor* k_cache = b.e->kv_k[(size_t) il];  // [n_embd_k, n_ctx_pad] F16/Q8_0/Q4_0
    ggml_tensor* v_cache = b.e->kv_v[(size_t) il];  // [n_embd_v, n_ctx_pad] F16/Q8_0/Q4_0

    // Write the new K/V rows at positions given by the index input tensor.
    // set_rows converts the F32 rows to the cache type (F16 or quantized)
    // inside the kernel, so no explicit cast node is needed (same as llama.cpp).
    ggml_tensor* k2d = ggml_view_2d(ctx, k, n_embd_k, n_tokens, k->nb[2], 0);  // [n_embd_k, n_tokens]
    ggml_tensor* v2d = ggml_view_2d(ctx, v, n_embd_v, n_tokens, v->nb[2], 0);
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, k_cache, k2d, kidx));
    ggml_build_forward_expand(b.gf, ggml_set_rows(ctx, v_cache, v2d, kidx));

    // Views of the first n_kv (padded bucket) rows: [head_dim, kv_heads, n_kv] -> [head_dim, n_kv, kv_heads].
    // For quantized cache types the per-head stride is the quantized row size
    // (same layout llama.cpp uses), not head_dim * element size.
    const size_t k_head_row = ggml_row_size(k_cache->type, hd);
    const size_t v_head_row = ggml_row_size(v_cache->type, hdv);
    ggml_tensor* k3 = ggml_view_3d(ctx, k_cache, hd, n_kv_heads, n_kv, k_head_row, k_cache->nb[1], 0);
    ggml_tensor* v3 = ggml_view_3d(ctx, v_cache, hdv, n_kv_heads, n_kv, v_head_row, v_cache->nb[1], 0);
    ggml_tensor* kall = ggml_permute(ctx, k3, 0, 2, 1, 3);  // [hd, n_kv, kv_heads]
    ggml_tensor* vall = ggml_permute(ctx, v3, 0, 2, 1, 3);  // [hdv, n_kv, kv_heads]

    // Sliding-window layers (Gemma 3, GPT-OSS) use the windowed mask.
    ggml_tensor* amask = b.mask;
    if (hp.is_swa((uint32_t) il) && b.mask_swa) amask = b.mask_swa;
    // GPT-OSS attention sinks: one learned logit per query head added to the
    // softmax denominator (the sink carries no value vector).
    ggml_tensor* sinks = hp.arch == Arch::OPENAI_MOE ? m.blk(il, "attn_sinks.weight") : nullptr;

    // q: [hd, n_head, n_tokens] -> [hd, n_tokens, n_head]
    ggml_tensor* qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor* o = nullptr;
    if (b.e->flash_attn) {
        // Flash attention: q [hd, n_tokens, n_head], k/v [hd, n_kv, kv_heads], mask F16 [n_kv, n_tokens].
        ggml_tensor* fa = ggml_flash_attn_ext(ctx, qp, kall, vall, amask, hp.kq_scale(), 0.0f, hp.attn_logit_softcap);
        ggml_flash_attn_ext_set_n_kv_max(fa, (int32_t) n_kv);
        if (sinks) ggml_flash_attn_ext_add_sinks(fa, sinks);
        ggml_prec_set_acc(fa, GGML_PREC_F32);
        o = ggml_reshape_2d(ctx, fa, hdv * n_head, n_tokens);  // [n_head*hdv, n_tokens]
    } else {
        ggml_tensor* kq = ggml_mul_mat(ctx, kall, qp);  // [n_kv, n_tokens, n_head], GQA broadcast over head groups
        ggml_prec_set_acc(kq, GGML_PREC_F32);           // attention scores need F32 range (matches llama.cpp)
        if (hp.attn_logit_softcap > 0.0f) {
            // Gemma 2: cap * tanh(scale * qk / cap), then plain softmax.
            const float cap = hp.attn_logit_softcap;
            kq = ggml_scale(ctx, kq, hp.kq_scale() / cap);
            kq = ggml_tanh(ctx, kq);
            kq = ggml_scale(ctx, kq, cap);
            kq = ggml_soft_max_ext(ctx, kq, amask, 1.0f, 0.0f);
        } else {
            kq = ggml_soft_max_ext(ctx, kq, amask, hp.kq_scale(), 0.0f);
        }
        if (sinks) ggml_soft_max_add_sinks(kq, sinks);

        ggml_tensor* vt = ggml_cont(ctx, ggml_transpose(ctx, vall));  // [n_kv, hdv, kv_heads]
        ggml_tensor* kqv = ggml_mul_mat(ctx, vt, kq);                  // [hdv, n_tokens, n_head]
        o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)), hdv * n_head, n_tokens);
    }

    if (b.e->kv_rot_eff) {
        const bool on_gpu = b.e->env->gpu && il < (int) m.layer_dev.size() && m.layer_dev[il] == 1;
        ggml_tensor* hv = on_gpu ? b.e->rot_hv : (b.e->env->gpu ? b.e->rot_hv_cpu : b.e->rot_hv);
        ggml_tensor* o2 = ggml_reshape_2d(ctx, o, hdv, n_head * n_tokens);
        ggml_tensor* r = ggml_mul_mat(ctx, hv, o2);
        ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
        o = ggml_reshape_2d(ctx, r, hdv * n_head, n_tokens);
    }

    ggml_tensor* out = ggml_mul_mat(ctx, wo, o);
    if (m.blk(il, "attn_output.bias")) out = ggml_add(ctx, out, m.blk(il, "attn_output.bias"));
    return out;
}

static ggml_tensor* build_moe(BuildCtx& b, int il, ggml_tensor* x, uint32_t n_expert, uint32_t n_expert_used) {
    ggml_context* ctx = b.ctx;
    const Model& m = *b.m;
    const int64_t n_embd = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    ggml_tensor* logits = ggml_mul_mat(ctx, m.blk(il, "ffn_gate_inp.weight"), x);  // [n_expert, n_tokens]
    ggml_tensor* probs = ggml_soft_max(ctx, logits);                                // softmax over experts
    ggml_tensor* sel = ggml_argsort_top_k(ctx, probs, (int) n_expert_used);         // [k, n_tokens] I32

    ggml_tensor* probs3 = ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens);
    ggml_tensor* weights = ggml_get_rows(ctx, probs3, sel);  // [1, k, n_tokens]
    weights = ggml_reshape_2d(ctx, weights, n_expert_used, n_tokens);
    ggml_tensor* wsum = ggml_sum_rows(ctx, weights);  // [1, n_tokens]
    wsum = ggml_clamp(ctx, wsum, 6.103515625e-5f, INFINITY);
    weights = ggml_div(ctx, weights, wsum);
    weights = ggml_reshape_3d(ctx, weights, 1, n_expert_used, n_tokens);
    // Compute the routing weights before the expert matmuls (same order as
    // llama.cpp so the CUDA top-k-MoE fusion sees the same graph shape).
    ggml_build_forward_expand(b.gf, weights);

    ggml_tensor* cur3 = ggml_reshape_3d(ctx, x, n_embd, 1, n_tokens);
    ggml_tensor* up = ggml_mul_mat_id(ctx, m.blk(il, "ffn_up_exps.weight"), cur3, sel);      // [n_ff, k, n_tokens]
    ggml_tensor* gate = ggml_mul_mat_id(ctx, m.blk(il, "ffn_gate_exps.weight"), cur3, sel);  // [n_ff, k, n_tokens]
    ggml_tensor* h = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor* experts = ggml_mul_mat_id(ctx, m.blk(il, "ffn_down_exps.weight"), h, sel);  // [n_embd, k, n_tokens]
    experts = ggml_mul(ctx, experts, weights);

    ggml_tensor* out = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0);
    for (uint32_t i = 1; i < n_expert_used; ++i) {
        ggml_tensor* slice = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], (size_t) i * experts->nb[1]);
        out = ggml_add(ctx, out, slice);
    }
    return out;
}

// Generic layer driven by HParams feature flags. Covers dense models (llama,
// qwen2, qwen3, gemma2, gemma3, olmo2) and softmax-routed MoE models (granite,
// qwen3moe): QK norm, post-attention/post-FFN norms, GeGLU/SwiGLU, MoE plus
// optional shared expert, and Granite residual scaling. gpt-oss keeps its own
// builder (attention sinks, swiglu_oai, biased top-k router).
static ggml_tensor* build_layer_generic(BuildCtx& b, int il, ggml_tensor* cur) {
    const HParams& hp = b.m->hp;
    ggml_context* ctx = b.ctx;
    const Model& m = *b.m;

    ggml_tensor* inpSA = cur;
    ggml_tensor* x = hp.f_attn_norm ? rms_w(ctx, cur, m.blk(il, "attn_norm.weight"), hp.rms_eps) : cur;
    ggml_tensor* attn = build_attention(b, il, x, hp.f_qk_norm);
    if (hp.f_post_attn_norm) attn = rms_w(ctx, attn, m.blk(il, "post_attention_norm.weight"), hp.rms_eps);
    if (hp.residual_scale != 0.0f) attn = ggml_scale(ctx, attn, hp.residual_scale);
    ggml_tensor* ffn_inp = ggml_add(ctx, attn, inpSA);

    ggml_tensor* ffn = nullptr;
    if (hp.n_expert > 0) {
        x = rms_w(ctx, ffn_inp, m.blk(il, "ffn_norm.weight"), hp.rms_eps);
        ffn = build_moe(b, il, x, hp.n_expert, hp.n_expert_used);
        if (hp.n_ff_shexp > 0) {
            // Granite MoE shared expert (dense SwiGLU).
            ggml_tensor* sg = ggml_mul_mat(ctx, m.blk(il, "ffn_gate_shexp.weight"), x);
            ggml_tensor* su = ggml_mul_mat(ctx, m.blk(il, "ffn_up_shexp.weight"), x);
            ggml_tensor* sh = ggml_swiglu_split(ctx, sg, su);
            ggml_tensor* sd = ggml_mul_mat(ctx, m.blk(il, "ffn_down_shexp.weight"), sh);
            ffn = ggml_add(ctx, ffn, sd);
        }
        if (hp.residual_scale != 0.0f) ffn = ggml_scale(ctx, ffn, hp.residual_scale);
    } else {
        // olmo2 has no pre-FFN norm: the FFN reads the post-norm residual.
        if (ggml_tensor* fn = m.blk(il, "ffn_norm.weight")) x = rms_w(ctx, ffn_inp, fn, hp.rms_eps);
        else x = ffn_inp;
        ggml_tensor* gate = ggml_mul_mat(ctx, m.blk(il, "ffn_gate.weight"), x);
        ggml_tensor* up = ggml_mul_mat(ctx, m.blk(il, "ffn_up.weight"), x);
        ggml_tensor* h = hp.f_geglu ? ggml_geglu_split(ctx, gate, up) : ggml_swiglu_split(ctx, gate, up);
        ffn = ggml_mul_mat(ctx, m.blk(il, "ffn_down.weight"), h);
        if (hp.f_post_ffn_norm) ffn = rms_w(ctx, ffn, m.blk(il, "post_ffw_norm.weight"), hp.rms_eps);
    }
    return ggml_add(ctx, ffn, ffn_inp);
}

// GPT-OSS layer: RMSNorm, GQA with biases and attention sinks (even layers
// sliding window 128), post-attention norm, MXFP4 MoE FFN with top-4 softmax
// over the selected logits, expert biases and the swiglu_oai activation.
static ggml_tensor* build_layer_openai_moe(BuildCtx& b, int il, ggml_tensor* cur) {
    const HParams& hp = b.m->hp;
    ggml_context* ctx = b.ctx;
    const Model& m = *b.m;

    ggml_tensor* inpSA = cur;
    ggml_tensor* x = rms_w(ctx, cur, m.blk(il, "attn_norm.weight"), hp.rms_eps);
    ggml_tensor* attn = build_attention(b, il, x, false);
    ggml_tensor* ffn_inp = ggml_add(ctx, attn, inpSA);

    x = rms_w(ctx, ffn_inp, m.blk(il, "post_attention_norm.weight"), hp.rms_eps);
    const int64_t n_embd = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const uint32_t k = hp.n_expert_used;
    // Router: select top-k by the raw logits (with bias), then softmax over
    // the k selected logits only.
    ggml_tensor* logits = ggml_mul_mat(ctx, m.blk(il, "ffn_gate_inp.weight"), x);  // [E, T]
    logits = ggml_add(ctx, logits, m.blk(il, "ffn_gate_inp.bias"));
    ggml_tensor* sel = ggml_argsort_top_k(ctx, logits, (int) k);  // [k, T] I32
    ggml_tensor* probs3 = ggml_reshape_3d(ctx, logits, 1, hp.n_expert, n_tokens);
    ggml_tensor* weights = ggml_get_rows(ctx, probs3, sel);  // [1, k, T]
    weights = ggml_reshape_2d(ctx, weights, (int64_t) k, n_tokens);
    weights = ggml_soft_max(ctx, weights);
    weights = ggml_reshape_3d(ctx, weights, 1, (int64_t) k, n_tokens);
    ggml_build_forward_expand(b.gf, weights);

    ggml_tensor* cur3 = ggml_reshape_3d(ctx, x, n_embd, 1, n_tokens);
    ggml_tensor* up = ggml_mul_mat_id(ctx, m.blk(il, "ffn_up_exps.weight"), cur3, sel);  // [ff, k, T]
    up = ggml_add_id(ctx, up, m.blk(il, "ffn_up_exps.bias"), sel);
    ggml_tensor* gate = ggml_mul_mat_id(ctx, m.blk(il, "ffn_gate_exps.weight"), cur3, sel);
    gate = ggml_add_id(ctx, gate, m.blk(il, "ffn_gate_exps.bias"), sel);
    ggml_tensor* h = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
    ggml_tensor* experts = ggml_mul_mat_id(ctx, m.blk(il, "ffn_down_exps.weight"), h, sel);  // [embd, k, T]
    experts = ggml_add_id(ctx, experts, m.blk(il, "ffn_down_exps.bias"), sel);
    experts = ggml_mul(ctx, experts, weights);

    ggml_tensor* out = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], 0);
    for (uint32_t i = 1; i < k; ++i) {
        ggml_tensor* slice = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], (size_t) i * experts->nb[1]);
        out = ggml_add(ctx, out, slice);
    }
    return ggml_add(ctx, out, ffn_inp);
}

// Builds the whole model graph. Returns the logits tensor [n_vocab, 1].
// `bucket` is the padded KV view width; positions >= n_past + n_tokens are masked.
static ggml_tensor* build_model_graph(Engine& e, Model& m, ggml_context* ctx, ggml_cgraph* gf, ggml_tensor* inp_ids, ggml_tensor* inp_pos,
                                      ggml_tensor* inp_k_idxs, ggml_tensor* inp_k_idxs_swa, ggml_tensor* mask, ggml_tensor* mask_swa, int n_past, int n_tokens, int bucket, bool static_decode, bool all_logits = false) {
    const HParams& hp = m.hp;

    ggml_tensor* cur = ggml_get_rows(ctx, m.require("token_embd.weight"), inp_ids);  // [n_embd, n_tokens] F32
    if (hp.embedding_scale != 0.0f) cur = ggml_scale(ctx, cur, hp.embedding_scale);

    BuildCtx b;
    b.e = &e;
    b.m = &m;
    b.ctx = ctx;
    b.gf = gf;
    b.inp_pos = inp_pos;
    b.inp_k_idxs = inp_k_idxs;
    b.inp_k_idxs_swa = inp_k_idxs_swa;
    b.mask = mask;
    b.mask_swa = mask_swa;
    b.n_past = n_past;
    b.n_tokens = n_tokens;
    b.n_kv = bucket;

    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.arch == Arch::OPENAI_MOE) cur = build_layer_openai_moe(b, (int) il, cur);
        else cur = build_layer_generic(b, (int) il, cur);
    }

    cur = rms_w(ctx, cur, m.require("output_norm.weight"), hp.rms_eps);

    ggml_tensor* cur_last = cur;
    if (!all_logits) {
        if (n_tokens > 1) {
            // Only the last position needs logits for generation.
            cur_last = ggml_view_2d(ctx, cur, hp.n_embd, 1, cur->nb[1], (size_t) (n_tokens - 1) * cur->nb[1]);
        } else if (static_decode) {
            cur_last = ggml_reshape_2d(ctx, cur, hp.n_embd, 1);
        }
    }
    ggml_tensor* out_w = m.get("output.weight");
    if (!out_w) out_w = m.require("token_embd.weight");
    ggml_tensor* logits = ggml_mul_mat(ctx, out_w, cur_last);  // [n_vocab, 1]
    if (ggml_tensor* out_b = m.get("output.bias")) logits = ggml_add(ctx, logits, out_b);
    if (hp.logit_scale != 0.0f) logits = ggml_scale(ctx, logits, 1.0f / hp.logit_scale);
    if (hp.final_logit_softcap > 0.0f) {
        // Gemma 2: cap * tanh(logits / cap).
        const float cap = hp.final_logit_softcap;
        logits = ggml_scale(ctx, logits, 1.0f / cap);
        logits = ggml_tanh(ctx, logits);
        logits = ggml_scale(ctx, logits, cap);
    }
    ggml_build_forward_expand(gf, logits);
    return logits;
}

static size_t graph_mem_bytes() {
    return ggml_tensor_overhead() * (size_t) (Engine::graph_max_nodes + 512) + ggml_graph_overhead_custom((size_t) Engine::graph_max_nodes, false) + (4ull << 20);
}

// CPU-only mode: compute a persistent, already-allocated graph with a cached
// ggml_cplan (ggml_backend_graph_plan_create/compute) instead of going through
// the scheduler and re-planning every call. NYALA_CPU_PLAN=0 turns this off.
// Host causal mask for one batch: row j covers query position n_past + j.
// `swa` limits the visible keys to the last swa_window positions (Gemma 3).
static void fill_mask_host(const HParams& hp, int n_past, int n_tokens, int bucket, bool swa, std::vector<float>& out) {
    out.assign((size_t) bucket * (size_t) n_tokens, -INFINITY);
    for (int j = 0; j < n_tokens; ++j) {
        const int p = n_past + j;
        const int lo = swa ? std::max(0, p - (int) hp.swa_window + 1) : 0;
        float* row = out.data() + (size_t) j * (size_t) bucket;
        for (int k = lo; k <= p && k < bucket; ++k) row[k] = 0.0f;
    }
}

// Gemma 3 ring cache mask: row r holds position p = r + floor((q - r)/R)*R
// (the latest position <= q with p % R == r). The key is visible when it is
// inside the sliding window: q - p < swa_window. With ring_rows == 0 this is
// the plain windowed mask over rows 0..n_kv-1.
static void fill_mask_swa_host(const HParams& hp, int n_past, int n_tokens, int n_kv, int ring_rows, std::vector<float>& out) {
    out.assign((size_t) n_kv * (size_t) n_tokens, -INFINITY);
    const int W = (int) hp.swa_window;
    for (int j = 0; j < n_tokens; ++j) {
        const int q = n_past + j;
        float* row = out.data() + (size_t) j * (size_t) n_kv;
        for (int r = 0; r < n_kv && r <= q; ++r) {
            const int p = ring_rows > 0 ? r + ((q - r) / ring_rows) * ring_rows : r;
            if (q - p < W) row[r] = 0.0f;
        }
    }
}

static void upload_input(Engine& e, ggml_tensor* t, const void* data, size_t bytes);

static void upload_mask_host(Engine& e, ggml_tensor* t, const std::vector<float>& host) {
    if (e.flash_attn) {
        std::vector<ggml_fp16_t> m16(host.size());
        ggml_fp32_to_fp16_row(host.data(), m16.data(), (int64_t) host.size());
        upload_input(e, t, m16.data(), m16.size() * sizeof(ggml_fp16_t));
    } else {
        upload_input(e, t, host.data(), host.size() * sizeof(float));
    }
}

static ggml_status compute_cached(Engine& e, ggml_cgraph* gf, ggml_backend_graph_plan_t& plan) {
    if (!e.env->gpu) {
        const char* v = getenv("NYALA_CPU_PLAN");
        if (!v || atoi(v) != 0) {
            if (!plan) plan = ggml_backend_graph_plan_create(e.env->backend, gf);
            if (plan) return ggml_backend_graph_plan_compute(e.env->backend, plan);
        }
    }
    return ggml_backend_sched_graph_compute(e.sched, gf);
}

static void free_plan(Engine& e, ggml_backend_graph_plan_t& plan) {
    if (plan && e.env && e.env->backend) {
        ggml_backend_graph_plan_free(e.env->backend, plan);
    }
    plan = nullptr;
}

static bool fetch_logits(Engine& e, ggml_tensor* t, size_t offset, size_t bytes, void* dst) {
    // GPU mode: copy asynchronously into a pinned host buffer, synchronize once,
    // then copy to the caller. CPU mode: plain synchronous read.
    if (!e.env->gpu || !e.host_buft) {
        ggml_backend_tensor_get(t, dst, offset, bytes);
        return true;
    }
    if (bytes > e.stage_bytes) {
        if (e.stage_buf) {
            ggml_backend_buffer_free(e.stage_buf);
            e.stage_buf = nullptr;
            e.stage_ptr = nullptr;
            e.stage_bytes = 0;
        }
        const size_t want = std::max<size_t>(bytes, 2ull << 20);
        e.stage_buf = ggml_backend_buft_alloc_buffer(e.host_buft, want);
        if (e.stage_buf) {
            e.stage_ptr = (uint8_t*) ggml_backend_buffer_get_base(e.stage_buf);
            e.stage_bytes = e.stage_ptr ? want : 0;
        }
    }
    if (e.stage_ptr && bytes <= e.stage_bytes) {
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(e.sched, t);
        if (!be) be = e.env->backend;
        ggml_backend_tensor_get_async(be, t, e.stage_ptr, offset, bytes);
        ggml_backend_sched_synchronize(e.sched);
        memcpy(dst, e.stage_ptr, bytes);
    } else {
        ggml_backend_tensor_get(t, dst, offset, bytes);
    }
    return true;
}

static void upload_input(Engine& e, ggml_tensor* t, const void* data, size_t bytes) {
    // GPU inputs go through the backend stream asynchronously (ordered before
    // graph compute on the same stream); host inputs use a plain copy.
    if (e.env->gpu) {
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(e.sched, t);
        if (be && be == e.env->backend) {
            ggml_backend_tensor_set_async(be, t, data, 0, bytes);
            return;
        }
    }
    ggml_backend_tensor_set(t, data, 0, bytes);
}

static void free_verify_graph(Engine& e);
static void free_all_graphs(Engine& e) {
    free_plan(e, e.d_plan);
    free_plan(e, e.p_plan);
    free_verify_graph(e);
    if (e.sched) ggml_backend_sched_reset(e.sched);
    if (e.dctx) {
        ggml_free(e.dctx);
        e.dctx = nullptr;
    }
    e.dgraph = nullptr;
    e.d_bucket = 0;
    e.d_inp_ids = e.d_inp_pos = e.d_k_idxs = e.d_k_idxs_swa = e.d_mask = e.d_mask_swa = e.d_logits = nullptr;
    if (e.gctx) {
        ggml_free(e.gctx);
        e.gctx = nullptr;
    }
    e.pgraph = nullptr;
    e.p_n_tokens = 0;
    e.p_bucket = 0;
    e.p_inp_ids = e.p_inp_pos = e.p_k_idxs = e.p_k_idxs_swa = e.p_mask = e.p_mask_swa = e.p_logits = nullptr;
}

bool Engine::set_op_offload(bool on) {
    if (!env || !env->gpu) return true;
    if (sched && op_offload_eff == on) return true;
    free_all_graphs(*this);
    if (sched) {
        ggml_backend_sched_free(sched);
        sched = nullptr;
    }
    ggml_backend_t bes[2];
    int nb = 0;
    bes[nb++] = env->backend;
    if (env->cpu_backend && env->cpu_backend != env->backend) bes[nb++] = env->cpu_backend;
    sched = ggml_backend_sched_new(bes, nullptr, nb, (size_t) graph_max_nodes, false, on);
    if (!sched) return false;
    op_offload_eff = on;
    return true;
}

bool Engine::autotune(std::string& err) {
    if (op_offload >= 0 || !env || !env->gpu || !model) return true;
    if (model->cpu_bytes == 0 || model->gpu_bytes == 0) return true;  // single-device placement: nothing to probe
    if (const char* oo = getenv("NYALA_OP_OFFLOAD")) {
        if (!set_op_offload(atoi(oo) != 0)) {
            err = "failed to recreate scheduler";
            return false;
        }
        op_offload = op_offload_eff ? 1 : 0;
        return true;
    }
    // Probe with a real prefill batch: op offload pays one weight upload per
    // batch, so it only wins once the batch is large enough. For gpt-oss
    // (13 CPU expert layers, ~5.5 GB uploaded per batch) the crossover is near
    // 128 tokens, so the probe uses the actual prefill chunk size up to 256.
    const int n = std::min(256, std::min(n_batch, n_ctx));
    if (n < 16) return true;
    const int nv = (int) model->hp.n_vocab;
    std::vector<int> probe((size_t) n);
    for (int i = 0; i < n; ++i) probe[(size_t) i] = nv > 2 ? 1 + (i % std::min(nv - 2, 100)) : 0;
    auto probe_time = [&](bool on, double& t, std::string& e) -> bool {
        if (!set_op_offload(on)) {
            e = "failed to recreate scheduler";
            return false;
        }
        std::vector<float> logits;
        n_past = 0;
        if (!eval(probe, logits, e)) return false;  // warm-up: build graph, capture, load kernels
        t = 1e30;
        for (int r = 0; r < 2; ++r) {  // two timed runs, keep the faster one
            n_past = 0;
            const double t0 = now_ms();
            if (!eval(probe, logits, e)) return false;
            t = std::min(t, now_ms() - t0);
        }
        n_past = 0;
        return true;
    };
    double t_off = 0.0, t_on = 0.0;
    std::string e_off, e_on;
    const bool ok_off = probe_time(false, t_off, e_off);
    const bool ok_on = probe_time(true, t_on, e_on);
    if (!ok_off && !ok_on) {
        err = e_off.empty() ? e_on : e_off;
        return false;
    }
    const bool use = ok_on && (!ok_off || t_on < t_off * 0.97);
    if (!set_op_offload(use)) {
        err = "failed to recreate scheduler";
        return false;
    }
    free_all_graphs(*this);
    n_past = 0;
    op_offload = use ? 1 : 0;
    NYALA_LOG("[autotune] op_offload=%s (%d-token prefill: off %.1f ms, on %.1f ms)", use ? "on" : "off", n, t_off, t_on);
    return true;
}

static void free_verify_graph(Engine& e) {
    free_plan(e, e.v_plan);
    if (e.vctx) {
        if (e.sched) ggml_backend_sched_reset(e.sched);
        ggml_free(e.vctx);
        e.vctx = nullptr;
    }
    e.vgraph = nullptr;
    e.v_inp_ids = e.v_inp_pos = e.v_k_idxs = e.v_mask = e.v_mask_swa = e.v_logits = nullptr;
    e.v_n_tokens = 0;
    e.v_bucket = 0;
    e.v_logits_host.clear();
}

static void debug_graph_assignment(Engine& e, ggml_cgraph* gf) {
    if (!getenv("NYALA_DEBUG")) return;
    int n_main = 0, n_cpu = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor* node = ggml_graph_node(gf, i);
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(e.sched, node);
        if (be == e.env->backend) {
            n_main++;
        } else {
            n_cpu++;
            if (n_cpu <= 8) NYALA_LOG("[debug] node on other backend: %s (%s)", node->name, ggml_op_name(node->op));
        }
    }
    NYALA_LOG("[debug] graph nodes=%d main=%s:%d other=CPU:%d", ggml_graph_n_nodes(gf), ggml_backend_name(e.env->backend), n_main, n_cpu);
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
bool Engine::init(Model& m, GgmlEnv& env, int ctx_size, std::string& err) {
    model = &m;
    this->env = &env;
    const HParams& hp = m.hp;

    n_ctx = ctx_size > 0 ? ctx_size : 4096;
    if (hp.n_ctx_train > 0 && (uint32_t) n_ctx > hp.n_ctx_train) n_ctx = (int) hp.n_ctx_train;
    if (n_batch <= 0) n_batch = 256;
    if (n_batch > n_ctx) n_batch = n_ctx;
    n_past = 0;
    n_ctx_pad = pad_up(n_ctx, kv_pad);

    // Gemma 3 sliding-window layers: packed ring cache. All writes of a batch
    // happen before attention reads, so the ring must hold the whole window
    // plus one batch: R >= swa_window + max_batch - 1 (rounded to kv_pad).
    // Smaller contexts (n_ctx_pad <= that bound) never wrap.
    swa_cache_rows = 0;
    kv_rows.assign(hp.n_layer, n_ctx_pad);
    if (hp.has_swa()) {
        const int batch_need = std::max(n_batch, 128);
        swa_cache_rows = std::min(n_ctx_pad, pad_up((int) hp.swa_window + batch_need - 1, kv_pad));
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            if (hp.is_swa(il)) kv_rows[(size_t) il] = swa_cache_rows;
        }
        NYALA_LOG("[kv-swa] ring cache: %d rows for sliding-window layers (window=%u, batch=%d), global layers %d rows", swa_cache_rows, hp.swa_window, n_batch, n_ctx_pad);
    }

    const double t0 = now_ms();
    const int64_t n_embd_k = (int64_t) hp.kv_embd();
    const int64_t n_embd_v = (int64_t) hp.head_dim_v * hp.kv_heads();

    // KV cache element types: F16 (default), Q8_0, Q4_0 or F32.
    auto kv_type_ok = [](ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_F32 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
    };
    if (!kv_type_ok(kv_type_k) || !kv_type_ok(kv_type_v)) {
        err = "unsupported KV cache type (use f16, q8_0 or q4_0)";
        return false;
    }
    const bool kv_quant = kv_type_k != kv_type_v || (kv_type_k != GGML_TYPE_F16 && kv_type_k != GGML_TYPE_F32);
    if (kv_quant) {
        if (!flash_attn) {
            err = "quantized KV cache needs flash attention (do not pass --flash-attn 0)";
            return false;
        }
        const uint32_t blck = ggml_blck_size(kv_type_k);
        if ((blck > 1 && (n_embd_k % blck != 0 || hp.head_dim_v % blck != 0)) ||
            (ggml_blck_size(kv_type_v) > 1 && n_embd_v % ggml_blck_size(kv_type_v) != 0)) {
            err = "quantized KV cache needs kv width divisible by the type block size";
            return false;
        }
        if (env.gpu && kv_type_k != kv_type_v) {
            err = "CUDA flash attention needs the same K and V cache type";
            return false;
        }
    }
    const size_t k_row_bytes = (size_t) ggml_row_size(kv_type_k, n_embd_k);
    const size_t v_row_bytes = (size_t) ggml_row_size(kv_type_v, n_embd_v);
    kv_bytes = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) kv_bytes += (k_row_bytes + v_row_bytes) * (size_t) kv_rows[(size_t) il];

    // KV cache placement follows the layer's weights: GPU-resident layers keep
    // their KV on the GPU, CPU-resident layers keep their KV in host memory
    // (needed for partial offload; llama.cpp does the same).
    const bool gpu_layer = env.gpu && model && !model->layer_dev.empty();
    const size_t gpu_align = env.gpu ? std::max<size_t>(ggml_backend_buft_get_alignment(env.buft), 64) : 64;
    const size_t cpu_align = (env.gpu && env.cpu_buft) ? std::max<size_t>(ggml_backend_buft_get_alignment(env.cpu_buft), 64) : 64;

    kv_ctx = ggml_init({ggml_tensor_overhead() * (2 * hp.n_layer + 16) + 4096, nullptr, true});
    if (!kv_ctx) {
        err = "ggml_init failed for KV cache";
        return false;
    }
    kv_k.reserve(hp.n_layer);
    kv_v.reserve(hp.n_layer);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const int64_t rows = kv_rows[(size_t) il];
        ggml_tensor* k = ggml_new_tensor_2d(kv_ctx, kv_type_k, n_embd_k, rows);
        ggml_tensor* v = ggml_new_tensor_2d(kv_ctx, kv_type_v, n_embd_v, rows);
        ggml_format_name(k, "kv_k.%u", il);
        ggml_format_name(v, "kv_v.%u", il);
        kv_k.push_back(k);
        kv_v.push_back(v);
    }

    // Exact placement sizes: a buffer type can reserve extra bytes per tensor.
    // CUDA quantized buffers add one guard row per tensor for flash-attention
    // reads, so pack with ggml_backend_buft_get_alloc_size, not raw nbytes.
    ggml_backend_buffer_type_t gpu_kv_buft = env.gpu ? env.buft : nullptr;
    ggml_backend_buffer_type_t cpu_kv_buft = env.gpu ? env.cpu_buft : env.buft;
    auto kv_alloc_size = [&](ggml_backend_buffer_type_t bt, ggml_tensor* t) -> size_t {
        const size_t n = ggml_nbytes(t);
        if (!env.gpu || !bt) return n;
        const size_t a = ggml_backend_buft_get_alloc_size(bt, t);
        return a > n ? a : n;
    };
    auto kv_up = [](size_t v, size_t a) -> size_t { return (v + a - 1) / a * a; };
    size_t gpu_kv_raw = 0, cpu_kv_raw = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const bool on_gpu = gpu_layer && il < model->layer_dev.size() && model->layer_dev[(size_t) il] == 1;
        ggml_tensor* ts[2] = {kv_k[(size_t) il], kv_v[(size_t) il]};
        for (int ti = 0; ti < 2; ++ti) {
            if (on_gpu) gpu_kv_raw += kv_up(kv_alloc_size(gpu_kv_buft, ts[ti]), gpu_align);
            else cpu_kv_raw += kv_up(kv_alloc_size(cpu_kv_buft, ts[ti]), cpu_align);
        }
    }
    kv_gpu_bytes = gpu_kv_raw ? kv_up(gpu_kv_raw, gpu_align) : 0;
    kv_cpu_bytes = cpu_kv_raw ? kv_up(cpu_kv_raw, cpu_align) : 0;

    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(env.dev, &free_mem, &total_mem);
    if (env.gpu && free_mem > 0 && kv_gpu_bytes + (64ull << 20) > free_mem) {
        char buf[256];
        snprintf(buf, sizeof(buf), "not enough device memory for KV cache: need %.0f MiB, free %.0f MiB (reduce --ctx, lower --n-gpu-layers or use --device cpu)",
                 kv_gpu_bytes / 1048576.0, free_mem / 1048576.0);
        err = buf;
        return false;
    }

    // Allocate KV in the buffer of the device that owns each layer.
    if (kv_gpu_bytes > 0) {
        kv_buf = ggml_backend_buft_alloc_buffer(gpu_kv_buft, kv_gpu_bytes);
        if (!kv_buf) {
            err = "failed to allocate GPU KV cache buffer";
            return false;
        }
    }
    if (kv_cpu_bytes > 0) {
        kv_buf_cpu = ggml_backend_buft_alloc_buffer(cpu_kv_buft, kv_cpu_bytes);
        if (!kv_buf_cpu) {
            err = "failed to allocate CPU KV cache buffer";
            return false;
        }
    }
    uint8_t* gbase = kv_buf ? (uint8_t*) ggml_backend_buffer_get_base(kv_buf) : nullptr;
    uint8_t* cbase = kv_buf_cpu ? (uint8_t*) ggml_backend_buffer_get_base(kv_buf_cpu) : nullptr;
    size_t goff = 0, coff = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        const bool on_gpu = gpu_layer && il < model->layer_dev.size() && model->layer_dev[(size_t) il] == 1;
        ggml_tensor* ts[2] = {kv_k[(size_t) il], kv_v[(size_t) il]};
        for (int ti = 0; ti < 2; ++ti) {
            if (on_gpu) {
                goff = kv_up(goff, gpu_align);
                if (ggml_backend_tensor_alloc(kv_buf, ts[ti], gbase + goff) != GGML_STATUS_SUCCESS) {
                    err = "KV cache tensor allocation failed (GPU)";
                    return false;
                }
                goff += kv_up(kv_alloc_size(gpu_kv_buft, ts[ti]), gpu_align);
            } else {
                coff = kv_up(coff, cpu_align);
                if (ggml_backend_tensor_alloc(kv_buf_cpu, ts[ti], cbase + coff) != GGML_STATUS_SUCCESS) {
                    err = "KV cache tensor allocation failed (CPU)";
                    return false;
                }
                coff += kv_up(kv_alloc_size(cpu_kv_buft, ts[ti]), cpu_align);
            }
        }
    }

    // ----- orthogonal Hadamard rotation constants for quantized KV caches -----
    kv_rot_eff = false;
    kv_rot_k = 0;
    kv_rot_v = 0;
    {
        const int rk = rot_size((int) hp.head_dim);
        const int rv = rot_size((int) hp.head_dim_v);
        if (kv_rot && kv_quant) {
            if (rk > 0 && rv > 0 && (int) hp.head_dim == rk && (int) hp.head_dim_v == rv) {
                kv_rot_k = rk;
                kv_rot_v = rv;
                kv_rot_eff = true;
                const size_t hk_bytes = (size_t) rk * rk * sizeof(float);
                const size_t hv_bytes = (size_t) rv * rv * sizeof(float);
                const size_t off_v = (hk_bytes + 63) / 64 * 64;
                const size_t total = off_v + hv_bytes;
                rot_ctx = ggml_init({ggml_tensor_overhead() * 16 + 1024, nullptr, true});
                if (!rot_ctx) {
                    err = "ggml_init failed for KV rotation";
                    return false;
                }
                rot_hk = ggml_new_tensor_2d(rot_ctx, GGML_TYPE_F32, rk, rk);
                rot_hv = ggml_new_tensor_2d(rot_ctx, GGML_TYPE_F32, rv, rv);
                ggml_format_name(rot_hk, "rot.hk");
                ggml_format_name(rot_hv, "rot.hv");
                const std::vector<float> hk_data = hadamard_matrix(rk);
                const std::vector<float> hv_data = hadamard_matrix(rv);
                auto alloc_pair = [&](ggml_backend_buffer_type_t bt, ggml_backend_buffer_t& buf, ggml_tensor* tk, ggml_tensor* tv) -> bool {
                    buf = ggml_backend_buft_alloc_buffer(bt, total);
                    if (!buf) return false;
                    uint8_t* base_p = (uint8_t*) ggml_backend_buffer_get_base(buf);
                    if (ggml_backend_tensor_alloc(buf, tk, base_p) != GGML_STATUS_SUCCESS) return false;
                    if (ggml_backend_tensor_alloc(buf, tv, base_p + off_v) != GGML_STATUS_SUCCESS) return false;
                    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    return true;
                };
                if (!alloc_pair(env.buft, rot_buf, rot_hk, rot_hv)) {
                    err = "failed to allocate KV rotation buffer";
                    return false;
                }
                ggml_backend_tensor_set(rot_hk, hk_data.data(), 0, hk_data.size() * sizeof(float));
                ggml_backend_tensor_set(rot_hv, hv_data.data(), 0, hv_data.size() * sizeof(float));
                if (env.gpu) {
                    rot_hk_cpu = ggml_new_tensor_2d(rot_ctx, GGML_TYPE_F32, rk, rk);
                    rot_hv_cpu = ggml_new_tensor_2d(rot_ctx, GGML_TYPE_F32, rv, rv);
                    ggml_format_name(rot_hk_cpu, "rot.hk_cpu");
                    ggml_format_name(rot_hv_cpu, "rot.hv_cpu");
                    if (!alloc_pair(env.cpu_buft, rot_buf_cpu, rot_hk_cpu, rot_hv_cpu)) {
                        err = "failed to allocate CPU KV rotation buffer";
                        return false;
                    }
                    ggml_backend_tensor_set(rot_hk_cpu, hk_data.data(), 0, hk_data.size() * sizeof(float));
                    ggml_backend_tensor_set(rot_hv_cpu, hv_data.data(), 0, hv_data.size() * sizeof(float));
                }
                NYALA_LOG("[kv-rot] on: head_dim %d/%d (kv=%s/%s)", rk, rv, ggml_type_name(kv_type_k), ggml_type_name(kv_type_v));
            } else {
                NYALA_LOG("[kv-rot] disabled: head_dim %u/%u cannot be rotated (need power of two in 64..512)", hp.head_dim, hp.head_dim_v);
            }
        }
    }

    ggml_backend_t bes[2];
    int nb = 0;
    bes[nb++] = env.backend;
    if (env.cpu_backend && env.cpu_backend != env.backend) bes[nb++] = env.cpu_backend;
    // op_offload lets the scheduler run large-batch ops whose weights live on
    // the CPU on the GPU (the weights are copied per batch). That is much
    // faster for prefill of hybrid models, but pays a weight upload per batch,
    // so it is chosen per model: -1 = auto (load-time probe, see autotune()),
    // 0 = off, 1 = on. NYALA_OP_OFFLOAD overrides auto for testing.
    int oo_mode = op_offload;
    if (const char* oo = getenv("NYALA_OP_OFFLOAD")) oo_mode = atoi(oo) != 0 ? 1 : 0;
    const bool oo_on = env.gpu && oo_mode > 0;
    sched = ggml_backend_sched_new(bes, nullptr, nb, (size_t) graph_max_nodes, false, oo_on);
    if (!sched) {
        err = "failed to create ggml backend scheduler";
        return false;
    }
    op_offload_eff = oo_on;
    kv_alloc_ms = now_ms() - t0;
    host_buft = env.gpu ? ggml_backend_dev_host_buffer_type(env.dev) : nullptr;
    return true;
}

void Engine::free() {
    free_plan(*this, d_plan);
    free_plan(*this, p_plan);
    free_plan(*this, v_plan);
    if (dctx) {
        if (sched) ggml_backend_sched_reset(sched);
        ggml_free(dctx);
        dctx = nullptr;
    }
    dgraph = nullptr;
    d_inp_ids = d_inp_pos = d_k_idxs = d_mask = d_mask_swa = d_logits = nullptr;
    d_k_idxs_swa = nullptr;
    d_bucket = 0;
    if (vctx) {
        if (sched) ggml_backend_sched_reset(sched);
        ggml_free(vctx);
        vctx = nullptr;
    }
    vgraph = nullptr;
    v_inp_ids = v_inp_pos = v_k_idxs = v_mask = v_mask_swa = v_logits = nullptr;
    v_k_idxs_swa = nullptr;
    v_n_tokens = 0;
    v_bucket = 0;
    if (gctx) {
        if (sched) ggml_backend_sched_reset(sched);
        ggml_free(gctx);
        gctx = nullptr;
    }
    pgraph = nullptr;
    p_inp_ids = p_inp_pos = p_k_idxs = p_mask = p_mask_swa = p_logits = nullptr;
    p_k_idxs_swa = nullptr;
    p_n_tokens = 0;
    p_bucket = 0;
    if (sched) {
        ggml_backend_sched_free(sched);
        sched = nullptr;
    }
    if (kv_buf) {
        ggml_backend_buffer_free(kv_buf);
        kv_buf = nullptr;
    }
    if (kv_buf_cpu) {
        ggml_backend_buffer_free(kv_buf_cpu);
        kv_buf_cpu = nullptr;
    }
    if (kv_ctx) {
        ggml_free(kv_ctx);
        kv_ctx = nullptr;
    }
    kv_k.clear();
    kv_v.clear();
    kv_rows.clear();
    swa_cache_rows = 0;
    n_past = 0;
    kv_rot_eff = false;
    kv_rot_k = 0;
    kv_rot_v = 0;
    if (rot_buf) {
        ggml_backend_buffer_free(rot_buf);
        rot_buf = nullptr;
    }
    if (rot_buf_cpu) {
        ggml_backend_buffer_free(rot_buf_cpu);
        rot_buf_cpu = nullptr;
    }
    if (rot_ctx) {
        ggml_free(rot_ctx);
        rot_ctx = nullptr;
    }
    rot_hk = rot_hv = rot_hk_cpu = rot_hv_cpu = nullptr;
    if (stage_buf) {
        ggml_backend_buffer_free(stage_buf);
        stage_buf = nullptr;
    }
    stage_ptr = nullptr;
    stage_bytes = 0;
    v_logits_host.clear();
}

bool Engine::eval(const std::vector<int>& tokens, std::vector<float>& logits_last, std::string& err, bool greedy_argmax, int* argmax_out) {
    const int n_tokens = (int) tokens.size();
    if (n_tokens <= 0) {
        err = "empty token batch";
        return false;
    }
    if (n_past + n_tokens > n_ctx) {
        err = "context full (" + std::to_string(n_past + n_tokens) + " > " + std::to_string(n_ctx) + ")";
        return false;
    }

    const HParams& hp = model->hp;
    const int bucket = std::min(n_ctx_pad, pad_up(n_past + n_tokens, kv_pad));
    const bool decode = (n_tokens == 1);

    if (!decode) {
        // Prefill path: graph cached per (n_tokens, bucket), rebuilt when the shape changes.
        free_verify_graph(*this);
        if (dctx) {
            free_plan(*this, d_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(dctx);
            dctx = nullptr;
            dgraph = nullptr;
            d_inp_ids = d_inp_pos = d_k_idxs = d_mask = d_mask_swa = d_logits = nullptr;
    d_k_idxs_swa = nullptr;
            d_bucket = 0;
        }
        // Reuse the prefill graph when the shape (n_tokens, bucket) is unchanged.
        if (gctx && (p_n_tokens != n_tokens || p_bucket != bucket)) {
            free_plan(*this, p_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(gctx);
            gctx = nullptr;
            p_inp_ids = p_inp_pos = p_k_idxs = p_mask = p_mask_swa = p_logits = nullptr;
    p_k_idxs_swa = nullptr;
            p_n_tokens = 0;
            p_bucket = 0;
        }

        if (!gctx) {
        gctx = ggml_init({graph_mem_bytes(), nullptr, true});
        if (!gctx) {
            err = "ggml_init failed for compute graph";
            return false;
        }
        ggml_cgraph* gf_new = ggml_new_graph_custom(gctx, (size_t) graph_max_nodes, false);

        ggml_tensor* inp_ids = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_ids, "inp_ids");
        ggml_set_input(inp_ids);
        ggml_tensor* inp_pos = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(inp_pos, "inp_pos");
        ggml_set_input(inp_pos);
        ggml_tensor* inp_k_idxs = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(inp_k_idxs, "k_idxs");
        ggml_set_input(inp_k_idxs);
        ggml_tensor* inp_k_idxs_swa = nullptr;
        if (hp.has_swa()) {
            inp_k_idxs_swa = ggml_new_tensor_1d(gctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(inp_k_idxs_swa, "k_idxs_swa");
            ggml_set_input(inp_k_idxs_swa);
        }

        ggml_tensor* mask = ggml_new_tensor_2d(gctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, bucket, n_tokens);
        ggml_set_name(mask, "kq_mask");
        ggml_set_input(mask);
        ggml_tensor* mask_swa = nullptr;
        if (hp.has_swa()) {
            const int n_kv_swa = swa_cache_rows > 0 ? std::min(bucket, swa_cache_rows) : bucket;
            mask_swa = ggml_new_tensor_2d(gctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv_swa, n_tokens);
            ggml_set_name(mask_swa, "kq_mask_swa");
            ggml_set_input(mask_swa);
        }

        ggml_tensor* logits = build_model_graph(*this, *model, gctx, gf_new, inp_ids, inp_pos, inp_k_idxs, inp_k_idxs_swa, mask, mask_swa, n_past, n_tokens, bucket, false);

        if (!ggml_backend_sched_alloc_graph(sched, gf_new)) {
            err = "ggml_backend_sched_alloc_graph failed";
            return false;
        }
        debug_graph_assignment(*this, gf_new);
        p_inp_ids = inp_ids;
        p_inp_pos = inp_pos;
        p_k_idxs = inp_k_idxs;
        p_k_idxs_swa = inp_k_idxs_swa;
        p_mask = mask;
        p_mask_swa = mask_swa;
        p_logits = logits;
        p_n_tokens = n_tokens;
        p_bucket = bucket;
        pgraph = gf_new;
        }
        ggml_tensor* inp_ids = p_inp_ids;
        ggml_tensor* inp_pos = p_inp_pos;
        ggml_tensor* inp_k_idxs = p_k_idxs;
        ggml_tensor* inp_k_idxs_swa = p_k_idxs_swa;
        ggml_tensor* mask = p_mask;
        ggml_tensor* mask_swa = p_mask_swa;
        ggml_tensor* logits = p_logits;
        ggml_cgraph* gf = pgraph;

        std::vector<float> mask_host;
        fill_mask_host(hp, n_past, n_tokens, bucket, false, mask_host);
        std::vector<int32_t> ids32((size_t) n_tokens), pos32((size_t) n_tokens);
        std::vector<int64_t> kidx((size_t) n_tokens);
        for (int i = 0; i < n_tokens; ++i) {
            ids32[(size_t) i] = (int32_t) tokens[(size_t) i];
            pos32[(size_t) i] = (int32_t) (n_past + i);
            kidx[(size_t) i] = (int64_t) (n_past + i);
        }
        upload_input(*this, inp_ids, ids32.data(), ids32.size() * sizeof(int32_t));
        upload_input(*this, inp_pos, pos32.data(), pos32.size() * sizeof(int32_t));
        upload_input(*this, inp_k_idxs, kidx.data(), kidx.size() * sizeof(int64_t));
        if (inp_k_idxs_swa) {
            std::vector<int64_t> kswa((size_t) n_tokens);
            for (int i = 0; i < n_tokens; ++i) kswa[(size_t) i] = (int64_t) ((n_past + i) % swa_cache_rows);
            upload_input(*this, inp_k_idxs_swa, kswa.data(), kswa.size() * sizeof(int64_t));
        }
        upload_mask_host(*this, mask, mask_host);
        if (mask_swa) {
            std::vector<float> swa_host;
            fill_mask_swa_host(hp, n_past, n_tokens, (int) mask_swa->ne[0], swa_cache_rows, swa_host);
            upload_mask_host(*this, mask_swa, swa_host);
        }

        const bool prof = getenv("NYALA_PROFILE") != nullptr;
        const double tc0 = prof ? now_ms() : 0.0;
        const ggml_status st = compute_cached(*this, gf, p_plan);
        if (st != GGML_STATUS_SUCCESS) {
            err = "graph compute failed with status " + std::to_string((int) st);
            return false;
        }
        const double tc1 = prof ? now_ms() : 0.0;

        logits_last.resize(hp.n_vocab);
        fetch_logits(*this, logits, 0, (size_t) hp.n_vocab * sizeof(float), logits_last.data());
        if (prof) {
            NYALA_LOG("[profile] prefill tokens=%d bucket=%d graph_compute=%.2f ms output_get=%.2f ms", n_tokens, bucket, tc1 - tc0, now_ms() - tc1);
        }
        n_past += n_tokens;
        return true;
    }

    // Decode path: persistent single-token graph, rebuilt only when the bucket changes.
    free_verify_graph(*this);
    if (dgraph && d_bucket != bucket) {
        free_plan(*this, d_plan);
        ggml_backend_sched_reset(sched);
        ggml_free(dctx);
        dctx = nullptr;
        dgraph = nullptr;
        d_inp_ids = d_inp_pos = d_k_idxs = d_mask = d_mask_swa = d_logits = nullptr;
    d_k_idxs_swa = nullptr;
        d_bucket = 0;
    }
    if (!dgraph) {
        if (gctx) {
            free_plan(*this, p_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(gctx);
            gctx = nullptr;
            p_inp_ids = p_inp_pos = p_k_idxs = p_mask = p_mask_swa = p_logits = nullptr;
    p_k_idxs_swa = nullptr;
            p_n_tokens = 0;
            p_bucket = 0;
            pgraph = nullptr;
        }
        if (dctx) {
            free_plan(*this, d_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(dctx);
            dctx = nullptr;
        }
        dctx = ggml_init({graph_mem_bytes(), nullptr, true});
        if (!dctx) {
            err = "ggml_init failed for decode graph";
            return false;
        }
        dgraph = ggml_new_graph_custom(dctx, (size_t) graph_max_nodes, false);

        d_inp_ids = ggml_new_tensor_1d(dctx, GGML_TYPE_I32, 1);
        ggml_set_name(d_inp_ids, "inp_ids");
        ggml_set_input(d_inp_ids);
        d_inp_pos = ggml_new_tensor_1d(dctx, GGML_TYPE_I32, 1);
        ggml_set_name(d_inp_pos, "inp_pos");
        ggml_set_input(d_inp_pos);
        d_k_idxs = ggml_new_tensor_1d(dctx, GGML_TYPE_I64, 1);
        ggml_set_name(d_k_idxs, "k_idxs");
        ggml_set_input(d_k_idxs);
        d_k_idxs_swa = nullptr;
        if (hp.has_swa()) {
            d_k_idxs_swa = ggml_new_tensor_1d(dctx, GGML_TYPE_I64, 1);
            ggml_set_name(d_k_idxs_swa, "k_idxs_swa");
            ggml_set_input(d_k_idxs_swa);
        }
        d_mask = ggml_new_tensor_2d(dctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, bucket, 1);
        ggml_set_name(d_mask, "kq_mask");
        ggml_set_input(d_mask);
        d_mask_swa = nullptr;
        if (hp.has_swa()) {
            const int n_kv_swa = swa_cache_rows > 0 ? std::min(bucket, swa_cache_rows) : bucket;
            d_mask_swa = ggml_new_tensor_2d(dctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv_swa, 1);
            ggml_set_name(d_mask_swa, "kq_mask_swa");
            ggml_set_input(d_mask_swa);
        }

        d_logits = build_model_graph(*this, *model, dctx, dgraph, d_inp_ids, d_inp_pos, d_k_idxs, d_k_idxs_swa, d_mask, d_mask_swa, n_past, 1, bucket, true);
        // Device argmax for greedy decode: one int32 readback instead of the
        // full vocabulary logits row (0.6-0.8 MB per token for large vocabs).
        d_argmax = ggml_argmax(dctx, d_logits);
        ggml_build_forward_expand(dgraph, d_argmax);
        d_bucket = bucket;

        if (!ggml_backend_sched_alloc_graph(sched, dgraph)) {
            err = "ggml_backend_sched_alloc_graph failed (decode)";
            return false;
        }
        debug_graph_assignment(*this, dgraph);
    }

    const int32_t id32 = (int32_t) tokens[0];
    const int32_t pos32 = (int32_t) n_past;
    const int64_t kidx = (int64_t) n_past;
    upload_input(*this, d_inp_ids, &id32, sizeof(id32));
    upload_input(*this, d_inp_pos, &pos32, sizeof(pos32));
    upload_input(*this, d_k_idxs, &kidx, sizeof(kidx));
    if (d_k_idxs_swa) {
        const int64_t kswa = (int64_t) (n_past % swa_cache_rows);
        upload_input(*this, d_k_idxs_swa, &kswa, sizeof(kswa));
    }
    std::vector<float> mask_host;
    fill_mask_host(hp, n_past, 1, bucket, false, mask_host);
    upload_mask_host(*this, d_mask, mask_host);
    if (d_mask_swa) {
        std::vector<float> swa_host;
        fill_mask_swa_host(hp, n_past, 1, (int) d_mask_swa->ne[0], swa_cache_rows, swa_host);
        upload_mask_host(*this, d_mask_swa, swa_host);
    }

    const bool prof = getenv("NYALA_PROFILE") != nullptr;
    const double tc0 = prof ? now_ms() : 0.0;
    const ggml_status st = compute_cached(*this, dgraph, d_plan);
    if (st != GGML_STATUS_SUCCESS) {
        err = "decode graph compute failed with status " + std::to_string((int) st);
        return false;
    }
    const double tc1 = prof ? now_ms() : 0.0;

    if (greedy_argmax && env->gpu && d_argmax) {
        int32_t idx = 0;
        fetch_logits(*this, d_argmax, 0, sizeof(idx), &idx);
        if (argmax_out) *argmax_out = (int) idx;
    } else {
        logits_last.resize(hp.n_vocab);
        fetch_logits(*this, d_logits, 0, (size_t) hp.n_vocab * sizeof(float), logits_last.data());
        if (greedy_argmax && argmax_out) *argmax_out = argmax_logits(logits_last.data(), (int) logits_last.size());
    }
    if (prof) {
        NYALA_LOG("[profile] decode pos=%d bucket=%d graph_compute=%.2f ms output_get=%.2f ms", n_past, bucket, tc1 - tc0, now_ms() - tc1);
    }
    n_past += 1;
    return true;
}

bool Engine::eval_batch_logits(const std::vector<int>& tokens, std::string& err) {
    const int n_tokens = (int) tokens.size();
    if (n_tokens <= 0) {
        err = "empty token batch";
        return false;
    }
    if (n_past + n_tokens > n_ctx) {
        err = "context full (" + std::to_string(n_past + n_tokens) + " > " + std::to_string(n_ctx) + ")";
        return false;
    }
    const int bucket = std::min(n_ctx_pad, pad_up(n_past + n_tokens, kv_pad));
    const HParams& hp = model->hp;

    if (vgraph && (v_n_tokens != n_tokens || v_bucket != bucket)) {
        free_plan(*this, v_plan);
        ggml_backend_sched_reset(sched);
        ggml_free(vctx);
        vctx = nullptr;
        vgraph = nullptr;
        v_inp_ids = v_inp_pos = v_k_idxs = v_mask = v_mask_swa = v_logits = nullptr;
    v_k_idxs_swa = nullptr;
        v_n_tokens = 0;
        v_bucket = 0;
    }
    if (!vgraph) {
        if (dctx) {
            free_plan(*this, d_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(dctx);
            dctx = nullptr;
            dgraph = nullptr;
            d_inp_ids = d_inp_pos = d_k_idxs = d_mask = d_mask_swa = d_logits = nullptr;
    d_k_idxs_swa = nullptr;
            d_bucket = 0;
        }
        if (gctx) {
            free_plan(*this, p_plan);
            ggml_backend_sched_reset(sched);
            ggml_free(gctx);
            gctx = nullptr;
            pgraph = nullptr;
            p_inp_ids = p_inp_pos = p_k_idxs = p_mask = p_mask_swa = p_logits = nullptr;
    p_k_idxs_swa = nullptr;
            p_n_tokens = 0;
            p_bucket = 0;
        }
        vctx = ggml_init({graph_mem_bytes(), nullptr, true});
        if (!vctx) {
            err = "ggml_init failed for verify graph";
            return false;
        }
        vgraph = ggml_new_graph_custom(vctx, (size_t) graph_max_nodes, false);
        v_inp_ids = ggml_new_tensor_1d(vctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(v_inp_ids, "v_inp_ids");
        ggml_set_input(v_inp_ids);
        v_inp_pos = ggml_new_tensor_1d(vctx, GGML_TYPE_I32, n_tokens);
        ggml_set_name(v_inp_pos, "v_inp_pos");
        ggml_set_input(v_inp_pos);
        v_k_idxs = ggml_new_tensor_1d(vctx, GGML_TYPE_I64, n_tokens);
        ggml_set_name(v_k_idxs, "v_k_idxs");
        ggml_set_input(v_k_idxs);
        v_k_idxs_swa = nullptr;
        if (hp.has_swa()) {
            v_k_idxs_swa = ggml_new_tensor_1d(vctx, GGML_TYPE_I64, n_tokens);
            ggml_set_name(v_k_idxs_swa, "v_k_idxs_swa");
            ggml_set_input(v_k_idxs_swa);
        }
        v_mask = ggml_new_tensor_2d(vctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, bucket, n_tokens);
        ggml_set_name(v_mask, "v_kq_mask");
        ggml_set_input(v_mask);
        v_mask_swa = nullptr;
        if (hp.has_swa()) {
            const int n_kv_swa = swa_cache_rows > 0 ? std::min(bucket, swa_cache_rows) : bucket;
            v_mask_swa = ggml_new_tensor_2d(vctx, flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32, n_kv_swa, n_tokens);
            ggml_set_name(v_mask_swa, "v_kq_mask_swa");
            ggml_set_input(v_mask_swa);
        }
        v_logits = build_model_graph(*this, *model, vctx, vgraph, v_inp_ids, v_inp_pos, v_k_idxs, v_k_idxs_swa, v_mask, v_mask_swa, n_past, n_tokens, bucket, false, true);
        // Greedy verify needs only the argmax of each row, not the logits.
        v_argmax = ggml_argmax(vctx, v_logits);
        ggml_build_forward_expand(vgraph, v_argmax);
        if (!ggml_backend_sched_alloc_graph(sched, vgraph)) {
            err = "ggml_backend_sched_alloc_graph failed (verify)";
            return false;
        }
        debug_graph_assignment(*this, vgraph);
        v_n_tokens = n_tokens;
        v_bucket = bucket;
    }

    std::vector<float> mask_host;
    fill_mask_host(hp, n_past, n_tokens, bucket, false, mask_host);
    std::vector<int32_t> ids32((size_t) n_tokens), pos32((size_t) n_tokens);
    std::vector<int64_t> kidx((size_t) n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        ids32[(size_t) i] = (int32_t) tokens[(size_t) i];
        pos32[(size_t) i] = (int32_t) (n_past + i);
        kidx[(size_t) i] = (int64_t) (n_past + i);
    }
    upload_input(*this, v_inp_ids, ids32.data(), ids32.size() * sizeof(int32_t));
    upload_input(*this, v_inp_pos, pos32.data(), pos32.size() * sizeof(int32_t));
    upload_input(*this, v_k_idxs, kidx.data(), kidx.size() * sizeof(int64_t));
    if (v_k_idxs_swa) {
        std::vector<int64_t> kswa((size_t) n_tokens);
        for (int i = 0; i < n_tokens; ++i) kswa[(size_t) i] = (int64_t) ((n_past + i) % swa_cache_rows);
        upload_input(*this, v_k_idxs_swa, kswa.data(), kswa.size() * sizeof(int64_t));
    }
    upload_mask_host(*this, v_mask, mask_host);
    if (v_mask_swa) {
        std::vector<float> swa_host;
        fill_mask_swa_host(hp, n_past, n_tokens, (int) v_mask_swa->ne[0], swa_cache_rows, swa_host);
        upload_mask_host(*this, v_mask_swa, swa_host);
    }

    const bool prof = getenv("NYALA_PROFILE") != nullptr;
    const double tc0 = prof ? now_ms() : 0.0;
    const ggml_status st = compute_cached(*this, vgraph, v_plan);
    if (st != GGML_STATUS_SUCCESS) {
        err = "verify graph compute failed with status " + std::to_string((int) st);
        return false;
    }
    // Read only the per-row argmax (n_tokens int32) instead of all logits rows
    // (n_tokens * vocab floats); logits_row() still fetches rows on demand.
    v_logits_host.clear();
    v_argmax_host.assign((size_t) std::max(1, n_tokens), 0);
    if (v_argmax) fetch_logits(*this, v_argmax, 0, (size_t) n_tokens * sizeof(int32_t), v_argmax_host.data());
    if (prof) {
        NYALA_LOG("[profile] verify tokens=%d pos=%d bucket=%d graph_compute=%.2f ms", n_tokens, n_past, bucket, now_ms() - tc0);
    }
    n_past += n_tokens;
    return true;
}

bool Engine::argmax_row(int row, int* out) const {
    if (!out || row < 0 || (size_t) row >= v_argmax_host.size()) return false;
    *out = v_argmax_host[(size_t) row];
    return true;
}

bool Engine::logits_row(int row, int n_vocab, float* out) const {
    if (!out || row < 0 || n_vocab <= 0) return false;
    const size_t need = (size_t) (row + 1) * (size_t) n_vocab;
    if (v_logits_host.size() >= need) {
        memcpy(out, v_logits_host.data() + (size_t) row * (size_t) n_vocab, (size_t) n_vocab * sizeof(float));
        return true;
    }
    if (!v_logits || n_vocab != (int) model->hp.n_vocab) return false;
    const int64_t total = v_logits->ne[0] * v_logits->ne[1];
    if ((int64_t) row * n_vocab + n_vocab > total) return false;
    ggml_backend_tensor_get(v_logits, out, (size_t) row * (size_t) n_vocab * sizeof(float), (size_t) n_vocab * sizeof(float));
    return true;
}

}  // namespace nyala
