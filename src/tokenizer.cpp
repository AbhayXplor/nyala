// tokenizer.cpp - tokenizer and chat-template wrapper.
//
// For v0 this reuses the mature vocabulary implementation from llama.cpp
// (llama_vocab, MIT licence) through a vocab_only model load. The engine's own
// weight loading, graph building and execution do not use libllama.
#include "nyala.h"

namespace nyala {

static void quiet_log(ggml_log_level, const char*, void*) {}

bool Tokenizer::load(const std::string& gguf_path, std::string& err) {
    // Keep stderr clean: libllama otherwise prints the full GGUF metadata dump.
    if (!getenv("NYALA_LLAMA_LOG")) llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    lmodel = llama_model_load_from_file(gguf_path.c_str(), mp);
    if (!lmodel) {
        err = "llama_vocab load failed for " + gguf_path;
        return false;
    }
    vocab = llama_model_get_vocab(lmodel);
    if (!vocab) {
        err = "llama_model_get_vocab returned null";
        return false;
    }
    n_vocab = llama_vocab_n_tokens(vocab);
    const char* tmpl = llama_model_chat_template(lmodel, nullptr);
    chat_template = tmpl ? tmpl : "";
    return true;
}

void Tokenizer::free() {
    if (lmodel) {
        llama_model_free(lmodel);
        lmodel = nullptr;
    }
    vocab = nullptr;
    n_vocab = 0;
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_special, bool parse_special) const {
    if (!vocab || text.empty()) return {};
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_special, parse_special);
    if (n < 0) n = -n;
    if (n == 0) return {};
    std::vector<int> out((size_t) n);
    int rc = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), n, add_special, parse_special);
    if (rc < 0) {
        out.resize((size_t) (-rc));
        rc = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    }
    if (rc < 0) return {};
    out.resize((size_t) rc);
    return out;
}

std::string Tokenizer::piece(int tok, bool special) const {
    if (!vocab) return "";
    char buf[256];
    int n = llama_token_to_piece(vocab, (llama_token) tok, buf, (int32_t) sizeof(buf), 0, special);
    if (n >= 0) return std::string(buf, (size_t) n);
    std::vector<char> big((size_t) (-n));
    n = llama_token_to_piece(vocab, (llama_token) tok, big.data(), (int32_t) big.size(), 0, special);
    return n > 0 ? std::string(big.data(), (size_t) n) : std::string();
}

bool Tokenizer::is_eog(int tok) const { return vocab && llama_vocab_is_eog(vocab, (llama_token) tok); }
int Tokenizer::bos() const { return vocab ? (int) llama_vocab_bos(vocab) : -1; }
int Tokenizer::eos() const { return vocab ? (int) llama_vocab_eos(vocab) : -1; }

std::string Tokenizer::apply_chat(const std::vector<std::pair<std::string, std::string>>& msgs, bool add_assistant) const {
    if (!vocab) return "";
    std::vector<llama_chat_message> cm;
    cm.reserve(msgs.size());
    for (const auto& m : msgs) cm.push_back({m.first.c_str(), m.second.c_str()});
    const char* tmpl = chat_template.empty() ? nullptr : chat_template.c_str();
    int n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_assistant, nullptr, 0);
    if (n <= 0) {
        // Fall back to a simple ChatML-like format if the model has no template.
        std::string out;
        for (const auto& m : msgs) out += "<|im_start|>" + m.first + "\n" + m.second + "<|im_end|>\n";
        if (add_assistant) out += "<|im_start|>assistant\n";
        return out;
    }
    std::vector<char> buf((size_t) n + 1);
    n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_assistant, buf.data(), (int32_t) buf.size());
    if (n <= 0) return "";
    return std::string(buf.data(), (size_t) n);
}

}  // namespace nyala
