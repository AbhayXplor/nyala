// ref_logits.cpp - reference helper: dump last-position logits using llama.cpp (oracle for tests).
// Links the prebuilt llama.dll / ggml runtime only; not part of the nyala engine.
#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: ref_logits MODEL.gguf PROMPT NGL OUT.bin [CTX] [THREADS]\n");
        return 1;
    }
    const char* model_path = argv[1];
    const std::string prompt = argv[2];
    const int ngl = atoi(argv[3]);
    const char* out_path = argv[4];
    const int n_ctx = argc > 5 ? atoi(argv[5]) : 1024;
    const int n_threads = argc > 6 ? atoi(argv[6]) : 6;

    if (!getenv("REF_LOG")) llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    llama_backend_init();
    ggml_backend_load_all_from_path(getenv("NYALA_GGML_DIR") ? getenv("NYALA_GGML_DIR") : "runtime/ggml");

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    // For ngl == 0, restrict the model to the CPU device. With an empty device
    // list llama.cpp would still load CUDA and use op-offload for host weights
    // (op_offload in llama_context_params cannot be set from these headers:
    // the prebuilt runtime has extra fields there, so writing it corrupts the struct).
    static ggml_backend_dev_t cpu_only[2] = {nullptr, nullptr};
    if (ngl == 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_only[0] = d;
                mp.devices = cpu_only;
                break;
            }
        }
    }
    llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) n_ctx;
    cp.n_batch = 64;
    cp.n_ubatch = 64;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    // Optional KV cache types (fields before moe_cache_size match the runtime ABI).
    auto kv_type = [](const char* name, ggml_type def) {
        if (!name) return def;
        if (!strcmp(name, "q8_0")) return GGML_TYPE_Q8_0;
        if (!strcmp(name, "q4_0")) return GGML_TYPE_Q4_0;
        if (!strcmp(name, "f16")) return GGML_TYPE_F16;
        return def;
    };
    cp.type_k = kv_type(getenv("REF_KV_T"), cp.type_k);
    cp.type_v = kv_type(getenv("REF_KV_T"), cp.type_v);
    cp.type_k = kv_type(getenv("REF_KV_K"), cp.type_k);
    cp.type_v = kv_type(getenv("REF_KV_V"), cp.type_v);
    if (const char* fa = getenv("REF_FA")) {
        cp.flash_attn_type = atoi(fa) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }

    int n = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, true, true);
    if (n < 0) n = -n;
    std::vector<llama_token> tokens((size_t) n);
    int rc = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), tokens.data(), n, true, true);
    if (rc < 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }
    tokens.resize((size_t) rc);

    // Feed the prompt in batches of the context batch size (64) and ask for
    // the logits of the last token only. This also covers prompts longer than
    // one batch (e.g. the sliding-window ring cache test prompt).
    const int n_batch = (int) cp.n_batch;
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    for (int off = 0; off < (int) tokens.size(); off += n_batch) {
        const int nt = std::min(n_batch, (int) tokens.size() - off);
        batch.n_tokens = nt;
        for (int i = 0; i < nt; ++i) {
            batch.token[i] = tokens[(size_t) (off + i)];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (off + i == (int) tokens.size() - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed at offset %d\n", off);
            return 1;
        }
    }
    const float* logits = llama_get_logits_ith(ctx, -1);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (!logits) {
        fprintf(stderr, "no logits\n");
        return 1;
    }
    FILE* f = fopen(out_path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", out_path);
        return 1;
    }
    uint32_t nv = (uint32_t) n_vocab;
    fwrite(&nv, sizeof(nv), 1, f);
    fwrite(logits, sizeof(float), (size_t) n_vocab, f);
    fclose(f);
    fprintf(stderr, "wrote %d logits to %s (%zu tokens)\n", n_vocab, out_path, tokens.size());

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
