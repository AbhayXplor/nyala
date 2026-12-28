// serve.cpp - minimal HTTP server with OpenAI-style endpoints for nyala.
// Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions.
// One request is handled at a time. Completions support "stream": true via SSE.
#include "nyala.h"
#include "ui_html.h"

#include <algorithm>
#include <ctime>
#include <functional>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

namespace nyala {

// ---------------------------------------------------------------------------
// Tiny JSON value + parser (objects, arrays, strings, numbers, bool, null)
// ---------------------------------------------------------------------------
struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* get(const char* key) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct JParser {
    const std::string& s;
    size_t i = 0;
    explicit JParser(const std::string& src) : s(src) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool parse_string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                char e = s[i++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        if (i + 4 > s.size()) return false;
                        unsigned cp = (unsigned) strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        // encode BMP code point as UTF-8 (no surrogate pairs)
                        if (cp < 0x80) {
                            out += (char) cp;
                        } else if (cp < 0x800) {
                            out += (char) (0xC0 | (cp >> 6));
                            out += (char) (0x80 | (cp & 0x3F));
                        } else {
                            out += (char) (0xE0 | (cp >> 12));
                            out += (char) (0x80 | ((cp >> 6) & 0x3F));
                            out += (char) (0x80 | (cp & 0x3F));
                        }
                        break;
                    }
                    default: out += e; break;
                }
            } else {
                out += c;
            }
        }
        return false;
    }
    bool parse(JVal& v) {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '{') {
            ++i;
            v.type = JVal::OBJ;
            ws();
            if (i < s.size() && s[i] == '}') {
                ++i;
                return true;
            }
            while (true) {
                ws();
                std::string key;
                if (!parse_string(key)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return false;
                ++i;
                JVal child;
                if (!parse(child)) return false;
                v.obj.emplace_back(std::move(key), std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == '}') {
                    ++i;
                    return true;
                }
                return false;
            }
        }
        if (c == '[') {
            ++i;
            v.type = JVal::ARR;
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            while (true) {
                JVal child;
                if (!parse(child)) return false;
                v.arr.push_back(std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < s.size() && s[i] == ']') {
                    ++i;
                    return true;
                }
                return false;
            }
        }
        if (c == '"') {
            v.type = JVal::STR;
            return parse_string(v.s);
        }
        if (s.compare(i, 4, "true") == 0) {
            i += 4;
            v.type = JVal::BOOL;
            v.b = true;
            return true;
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            v.type = JVal::BOOL;
            return true;
        }
        if (s.compare(i, 4, "null") == 0) {
            i += 4;
            v.type = JVal::NUL;
            return true;
        }
        char* end = nullptr;
        const double num = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        i = (size_t) (end - s.c_str());
        v.type = JVal::NUM;
        v.n = num;
        return true;
    }
};

static std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Serving state
// ---------------------------------------------------------------------------
struct ServeState {
    GgmlEnv env;
    Model model;
    Tokenizer tok;
    Engine eng;
    std::string model_id;
    AutoPlan plan;  // automatic plan shown by GET /v1/system
    int threads = 0;
    bool prefix_cache = true;
    int spec = 0;  // greedy n-gram speculation: max draft tokens (0 = off)
    bool spec_auto = false;  // true when serve chose the 8-token default (no --spec given)
    int spec_min_match = 3;
    // Single-entry prefix cache: exact token sequence whose KV rows are valid.
    bool kv_valid = false;
    std::vector<int> kv_tokens;
    ImageManager img;  // managed sd-server subprocess (lazy start)
    // Text fallback: managed llama-server subprocess used when the built-in
    // engine cannot load the model (e.g. an architecture it does not support).
    struct Fallback {
        bool active = false;
        void* proc = nullptr;
        int port = 0;
        int ctx = 0;
        int batch = 256;
        std::string log_path;
        std::string reason;  // why the built-in engine was not used
    } fb;
    // External text engine: an Ollama server owned by the user (local HTTP).
    struct External {
        bool active = false;
        int port = 0;
        bool local_fallback = false;  // local GGUF exists: switch to it if Ollama fails
        std::string url, model, version;
    } ext;
    ServeOptions opts;        // copy of the serve options (engine starts and switches)
    TextSelectKey selkey;     // experience-store key for this model + plan + workload
    TextSelection sel;        // current engine selection (with scores and failures)
    std::string hw;           // hardware fingerprint
    bool own_compatible = false;  // built-in engine can run this model
    // Snapshots for GET /v1/system (written under g_state_cs; never blocks on inference).
    std::string active_backend = "nyala";
    std::string active_device;
    int active_ctx = 0;
    int active_batch = 256;
    std::string active_reason;
};

struct Reply {
    int status = 200;
    std::string body;
    std::string ctype = "application/json";
    bool streamed = false;  // response already written to the socket (SSE)
};

static bool send_all(SOCKET fd, const std::string& data);

static std::string reason(int status) {
    switch (status) {
        case 200: return "OK";
        case 202: return "Accepted";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 409: return "Conflict";
        case 410: return "Gone";
        case 500: return "Internal Server Error";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        default: return "Error";
    }
}

static Reply make_error(int status, const std::string& msg) {
    Reply r;
    r.status = status;
    r.body = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
    return r;
}

static bool run_generate(ServeState& S, const std::vector<int>& prompt_tokens, int max_tokens, SamplerCfg samp,
                         const std::function<void(const std::string&)>& on_piece,
                         std::string& text, int& n_gen, int& cached_tokens, std::string& finish, std::string& err) {
    Engine& E = S.eng;
    const int n_prompt = (int) prompt_tokens.size();
    if (n_prompt + max_tokens > E.n_ctx) {
        err = "prompt (" + std::to_string(prompt_tokens.size()) + " tokens) + max_tokens (" + std::to_string(max_tokens) +
              ") exceeds context (" + std::to_string(E.n_ctx) + ")";
        return false;
    }
    // Prefix reuse: longest common prefix with the tokens whose KV rows are live.
    // Recompute the last two prompt tokens as a prefill batch so the suffix goes
    // through the multi-token prefill graph (same path as an uncached request)
    // and produces logits for the last position.
    int reuse = 0;
    if (S.prefix_cache && S.kv_valid) {
        const int lim = std::min((int) S.kv_tokens.size(), n_prompt);
        while (reuse < lim && S.kv_tokens[(size_t) reuse] == prompt_tokens[(size_t) reuse]) reuse++;
        reuse = std::min(reuse, n_prompt >= 2 ? n_prompt - 2 : 0);
        if (reuse < 0) reuse = 0;
    }
    cached_tokens = reuse;
    E.reset();
    E.n_past = reuse;  // KV rows [0, reuse) stay valid; later rows are masked out
    std::vector<float> logits;
    for (int i = reuse; i < n_prompt; i += E.n_batch) {
        const int n = std::min(E.n_batch, n_prompt - i);
        std::vector<int> chunk(prompt_tokens.begin() + i, prompt_tokens.begin() + i + n);
        if (!E.eval(chunk, logits, err)) {
            S.kv_valid = false;
            S.kv_tokens.clear();
            return false;
        }
    }
    uint64_t rng = samp.seed ? samp.seed : (uint64_t) time(nullptr) * 0x9e3779b97f4a7c15ull;
    std::vector<int> history = prompt_tokens;
    int next = sample_token(logits.data(), (int) logits.size(), samp, history, rng);
    const bool greedy = samp.temp <= 0.0f;
    // Greedy n-gram speculation (same verify path as the CLI).
    const bool use_spec = S.spec > 0 && greedy;
    const int spec_max = use_spec ? std::min(S.spec, 32) : 0;
    const int spec_M = spec_max + 1;
    const int spec_match = std::max(1, S.spec_min_match);
    int spec_drafts = 0, spec_accepted = 0, spec_steps = 0;
    int spec_zero_streak = 0, spec_cooldown = 0;
    auto drop = [&]() {
        S.kv_valid = false;
        S.kv_tokens.clear();
    };
    text.clear();
    n_gen = 0;
    finish = "length";
    while (n_gen < max_tokens) {
        if (S.tok.is_eog(next)) {
            finish = "stop";
            break;
        }
        const std::string piece = S.tok.piece(next, false);
        text += piece;
        if (on_piece && !piece.empty()) on_piece(piece);
        history.push_back(next);
        n_gen++;
        if (n_gen >= max_tokens) break;
        if (E.n_past >= E.n_ctx) break;
        if (use_spec && spec_cooldown > 0) --spec_cooldown;
        if (use_spec && spec_cooldown == 0 && E.n_past + spec_M <= E.n_ctx) {
            const std::vector<int> drafts = ngram_draft(history, spec_max, spec_match);
            if (!drafts.empty()) {
                std::vector<int> batch;
                batch.reserve((size_t) spec_M);
                batch.push_back(next);
                batch.insert(batch.end(), drafts.begin(), drafts.end());
                while ((int) batch.size() < spec_M) batch.push_back(0);
                const int base_past = E.n_past;
                if (!E.eval_batch_logits(batch, err)) {
                    drop();
                    return false;
                }
                int acc = 0;
                bool row_ok = true;
                for (; acc < (int) drafts.size(); ++acc) {
                    int a = -1;
                    if (!E.argmax_row(acc, &a)) {
                        row_ok = false;
                        break;
                    }
                    if (a != drafts[(size_t) acc]) break;
                }
                int bonus = -1;
                if (!row_ok || !E.argmax_row(acc, &bonus)) {
                    err = "verify argmax read failed";
                    drop();
                    return false;
                }
                E.n_past = base_past + 1 + acc;
                spec_drafts += (int) drafts.size();
                spec_accepted += acc;
                spec_steps++;
                if (acc == 0) {
                    if (++spec_zero_streak >= 2) {
                        spec_cooldown = 32;
                        spec_zero_streak = 0;
                    }
                } else {
                    spec_zero_streak = 0;
                }
                bool stop = false;
                for (int i = 0; i < acc; ++i) {
                    const int tk = drafts[(size_t) i];
                    if (S.tok.is_eog(tk)) {
                        finish = "stop";
                        stop = true;
                        break;
                    }
                    const std::string tp = S.tok.piece(tk, false);
                    text += tp;
                    if (on_piece && !tp.empty()) on_piece(tp);
                    history.push_back(tk);
                    n_gen++;
                    if (n_gen >= max_tokens) {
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
        if (!E.eval({next}, logits, err, greedy, greedy ? &greedy_tok : nullptr)) {
            drop();
            return false;
        }
        next = greedy ? greedy_tok : sample_token(logits.data(), (int) logits.size(), samp, history, rng);
    }
    if (use_spec && spec_steps > 0) {
        NYALA_LOG("[spec] drafts=%d accepted=%d steps=%d accept=%.3f", spec_drafts, spec_accepted, spec_steps, spec_drafts ? (double) spec_accepted / spec_drafts : 0.0);
    }
    // Tokens whose KV rows are live: history is prompt + generated tokens in
    // order, and every eval wrote the token at position E.n_past, so the live
    // KV sequence is exactly the first E.n_past tokens of history.
    if (S.prefix_cache) {
        const size_t live = std::min((size_t) E.n_past, history.size());
        S.kv_tokens.assign(history.begin(), history.begin() + live);
        S.kv_valid = true;
    } else {
        S.kv_valid = false;
        S.kv_tokens.clear();
    }
    return true;
}

static SamplerCfg sampler_from(const JVal* req, int& max_tokens, bool& bad_numbers) {
    SamplerCfg samp;
    samp.temp = 0.7f;
    max_tokens = 64;
    bad_numbers = false;
    if (!req || req->type != JVal::OBJ) return samp;
    if (const JVal* v = req->get("max_tokens")) {
        if (v->type == JVal::NUM) max_tokens = (int) v->n;
    } else if (const JVal* v2 = req->get("max_completion_tokens")) {
        if (v2->type == JVal::NUM) max_tokens = (int) v2->n;
    }
    if (const JVal* v = req->get("temperature")) {
        if (v->type == JVal::NUM) samp.temp = (float) v->n;
    }
    if (const JVal* v = req->get("top_p")) {
        if (v->type == JVal::NUM) samp.top_p = (float) v->n;
    }
    if (const JVal* v = req->get("top_k")) {
        if (v->type == JVal::NUM) samp.top_k = (int) v->n;
    }
    if (const JVal* v = req->get("seed")) {
        if (v->type == JVal::NUM) samp.seed = (uint64_t) v->n;
    }
    if (const JVal* v = req->get("repeat_penalty")) {
        if (v->type == JVal::NUM) samp.repeat_penalty = (float) v->n;
    }
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 8192) max_tokens = 8192;
    if (samp.temp < 0.0f) samp.temp = 0.0f;
    if (samp.top_p <= 0.0f || samp.top_p > 1.0f) samp.top_p = 0.95f;
    return samp;
}

// Read a local image file path into a data URL; leave base64/data URLs as-is.
static bool read_file_as_data_url(const std::string& path, std::string& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string d;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) d.append(buf, n);
    fclose(f);
    out = "data:image/png;base64," + base64_encode(d);
    return true;
}

static std::string image_input(const JVal* v) {
    if (!v || v->type != JVal::STR || v->s.empty()) return "";
    if (v->s.rfind("data:", 0) == 0) return v->s;
    if (v->s.size() < 1024 && v->s.find('\n') == std::string::npos) {
        std::string b64;
        if (read_file_as_data_url(v->s, b64)) return b64;
    }
    return v->s;  // raw base64
}

static std::string job_json_lite(const ImageJob& j, const std::string& status_url) {
    std::string s = "{\"id\":\"" + json_escape(j.id) + "\",\"object\":\"image.generation.job\",\"status\":\"" + json_escape(j.status) + "\"";
    if (!status_url.empty()) s += ",\"status_url\":\"" + json_escape(status_url) + "\",\"cancel_url\":\"" + json_escape(status_url) + "/cancel\"";
    return s + "}";
}

// Image requests run on worker threads (see image_conn_thread), so text
// requests stay responsive while an image generates. The image server queues
// concurrent image jobs itself; lazy server startup is serialized in
// image_server_ensure().
static CRITICAL_SECTION g_engine_cs;
static bool g_engine_cs_init = []() {
    InitializeCriticalSection(&g_engine_cs);
    return true;
}();
static CRITICAL_SECTION g_state_cs;
static bool g_state_cs_init = []() {
    InitializeCriticalSection(&g_state_cs);
    return true;
}();

static Reply handle_image(ServeState& S, const std::string& path, const std::string& body) {
    JVal req;
    JParser p(body);
    if (!p.parse(req) || req.type != JVal::OBJ) return make_error(400, "request body is not valid JSON");
    const bool is_edit = (path == "/v1/images/edits");
    const JVal* pr = req.get("prompt");
    std::string prompt;
    if (pr && pr->type == JVal::STR) prompt = pr->s;
    else if (pr && pr->type == JVal::ARR && !pr->arr.empty() && pr->arr[0].type == JVal::STR) prompt = pr->arr[0].s;
    if (prompt.empty()) return make_error(400, "prompt is required");

    ImageRequest ir;
    ir.prompt = prompt;
    if (const JVal* v = req.get("negative_prompt"); v && v->type == JVal::STR) ir.negative_prompt = v->s;
    if (const JVal* v = req.get("model")) {
        if (v->type == JVal::STR) {
            const std::string m = v->s;
            // Ignore OpenAI names such as dall-e-3 / gpt-image-1: use the default image model.
            if (image_recipe_known(m)) ir.recipe = m;
            else if (!m.empty() && m.rfind("dall-e", 0) != 0 && m.rfind("gpt-image", 0) != 0) return make_error(400, "unknown image model '" + m + "'");
        }
    }
    if (const JVal* v = req.get("n"); v && v->type == JVal::NUM) ir.batch = (int) v->n;
    else if (const JVal* v2 = req.get("batch_count"); v2 && v2->type == JVal::NUM) ir.batch = (int) v2->n;
    if (ir.batch < 1) ir.batch = 1;
    if (ir.batch > 4) ir.batch = 4;
    if (const JVal* v = req.get("size"); v && v->type == JVal::STR) {
        int w = 0, h = 0;
        if (sscanf(v->s.c_str(), "%dx%d", &w, &h) == 2) {
            ir.width = w;
            ir.height = h;
        }
    }
    if (const JVal* v = req.get("width"); v && v->type == JVal::NUM) ir.width = (int) v->n;
    if (const JVal* v = req.get("height"); v && v->type == JVal::NUM) ir.height = (int) v->n;
    if (const JVal* v = req.get("steps"); v && v->type == JVal::NUM) ir.steps = (int) v->n;
    else if (const JVal* v2 = req.get("num_inference_steps"); v2 && v2->type == JVal::NUM) ir.steps = (int) v2->n;
    if (const JVal* v = req.get("cfg_scale"); v && v->type == JVal::NUM) ir.cfg_scale = (float) v->n;
    else if (const JVal* v2 = req.get("guidance_scale"); v2 && v2->type == JVal::NUM) ir.cfg_scale = (float) v2->n;
    if (const JVal* v = req.get("seed"); v && v->type == JVal::NUM) ir.seed = (int) v->n;
    if (const JVal* v = req.get("strength"); v && v->type == JVal::NUM) ir.strength = (float) v->n;
    if (const JVal* v = req.get("sampler"); v && v->type == JVal::STR) ir.sampler = v->s;
    else if (const JVal* v2 = req.get("sample_method"); v2 && v2->type == JVal::STR) ir.sampler = v2->s;
    else if (const JVal* v3 = req.get("sampling_method"); v3 && v3->type == JVal::STR) ir.sampler = v3->s;
    if (const JVal* v = req.get("scheduler"); v && v->type == JVal::STR) ir.scheduler = v->s;
    if (const JVal* v = req.get("flow_shift"); v && v->type == JVal::NUM) ir.flow_shift = (float) v->n;
    if (const JVal* v = req.get("distilled_guidance"); v && v->type == JVal::NUM) ir.distilled_guidance = (float) v->n;
    if (const JVal* v = req.get("clip_skip"); v && v->type == JVal::NUM) ir.clip_skip = (int) v->n;
    if (const JVal* v = req.get("vae_tiling")) {
        if (v->type == JVal::BOOL) ir.vae_tiling = v->b ? 1 : 0;
        else if (v->type == JVal::NUM) ir.vae_tiling = v->n > 0 ? 1 : 0;
    }
    if (ir.width < 0 || ir.height < 0 || ir.width > 4096 || ir.height > 4096) return make_error(400, "width and height must be 1..4096");
    if (ir.steps < 0 || ir.steps > 1000) return make_error(400, "steps must be 1..1000");
    if (const JVal* v = req.get("output_format"); v && v->type == JVal::STR) ir.output_format = v->s;
    if (const JVal* v = req.get("response_format")) {
        if (v->type == JVal::STR && v->s != "b64_json" && v->s != "url") return make_error(400, "response_format must be b64_json");
    }
    bool async = false;
    if (const JVal* v = req.get("async"); v && v->type == JVal::BOOL) async = v->b;
    if (const JVal* v2 = req.get("background"); v2 && v2->type == JVal::BOOL) async = v2->b;
    ir.async = async;

    std::string image_b64 = image_input(req.get("image"));
    if (image_b64.empty()) {
        if (const JVal* arr = req.get("images"); arr && arr->type == JVal::ARR && !arr->arr.empty()) image_b64 = image_input(&arr->arr[0]);
    }
    if (image_b64.empty()) image_b64 = image_input(req.get("init_image"));
    std::string mask_b64 = image_input(req.get("mask"));
    if (mask_b64.empty()) mask_b64 = image_input(req.get("mask_image"));
    if (!mask_b64.empty()) {
        // Inpainting: the input image is the init image and the mask selects the edited area.
        if (image_b64.empty()) return make_error(400, "mask needs an input image");
        ir.init_image = image_b64;
        ir.mask_image = mask_b64;
        if (ir.strength <= 0.0f) ir.strength = 0.75f;
    } else if (!image_b64.empty()) {
        if (is_edit) {
            // Reference-image edit (FLUX.2 klein, Kontext-style models).
            ir.ref_images.push_back(image_b64);
        } else {
            ir.init_image = image_b64;
        }
    } else if (is_edit) {
        return make_error(400, "image is required (base64, data URL, or a local file path)");
    }
    if (const JVal* refs = req.get("ref_images"); refs && refs->type == JVal::ARR) {
        for (const auto& rv : refs->arr) {
            const std::string b = image_input(&rv);
            if (!b.empty()) ir.ref_images.push_back(b);
        }
    }

    ImageJob job;
    std::string err;
    const double t0 = now_ms();
    if (!image_generate(S.img, ir, job, err)) return make_error(err.find("HTTP 400") != std::string::npos ? 400 : 500, err);
    const long long created = (long long) time(nullptr);
    if (async) {
        Reply r;
        r.status = 202;
        r.body = job_json_lite(job, "/v1/jobs/" + job.id);
        r.body.pop_back();
        r.body += ",\"created\":" + std::to_string(created) + ",\"model\":\"" + json_escape(job.recipe) + "\"}";
        return r;
    }
    NYALA_LOG("[serve] image %s model=%s n=%d wall=%.1f s gen=%.1f s", is_edit ? "edit" : "generate", job.recipe.c_str(), (int) job.images_b64.size(), (now_ms() - t0) / 1000.0,
              job.elapsed_ms / 1000.0);
    Reply r;
    char head[256];
    snprintf(head, sizeof(head), "{\"created\":%lld,\"output_format\":\"%s\",\"model\":\"%s\",\"seconds\":%.2f,\"data\":[", created,
             json_escape(job.output_format.empty() ? std::string("png") : job.output_format).c_str(), json_escape(job.recipe).c_str(), job.elapsed_ms / 1000.0);
    std::string out = head;
    for (size_t i = 0; i < job.images_b64.size(); ++i) {
        if (i) out += ",";
        std::string b = job.images_b64[i];
        const size_t c = b.find("base64,");
        if (c != std::string::npos) b = b.substr(c + 7);
        out += "{\"b64_json\":\"";
        out += b;  // base64 has no JSON special characters
        out += "\"}";
    }
    out += "]}";
    r.body = std::move(out);
    return r;
}

// ---------------------------------------------------------------------------
// Managed llama.cpp fallback (llama-server.exe, MIT, separate subprocess).
// Used by serve when the built-in engine cannot load a model (unsupported
// architecture or load failure). Nyala keeps the API, UI, image routes and
// model store; text requests are proxied to the local llama-server.
// ---------------------------------------------------------------------------
static bool local_file_exists(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static std::string qarg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

static std::string find_llama_server(const ServeOptions& o) { return find_llama_server_path(o.ggml_dir, o.llama_server); }

static int fallback_free_port() {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    int port = 0;
    if (bind(s, (sockaddr*) &a, sizeof(a)) == 0) {
        sockaddr_in b{};
        int len = sizeof(b);
        if (getsockname(s, (sockaddr*) &b, &len) == 0) port = ntohs(b.sin_port);
    }
    closesocket(s);
    return port;
}

static std::string read_tail(const std::string& path, size_t max_bytes = 1200) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return "";
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    const long start = sz > (long) max_bytes ? sz - (long) max_bytes : 0;
    fseek(f, start, SEEK_SET);
    std::string s((size_t) (sz - start), '\0');
    if (!s.empty()) {
        const size_t n = fread(&s[0], 1, s.size(), f);
        s.resize(n);
    }
    fclose(f);
    for (char& c : s)
        if (c == '\r' || c == '\n') c = ' ';
    return s;
}

static SOCKET connect_local(int port, int timeout_s) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return INVALID_SOCKET;
    DWORD tv = (DWORD) timeout_s * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*) &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*) &tv, sizeof(tv));
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short) port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(s, (sockaddr*) &a, sizeof(a)) != 0) {
        closesocket(s);
        return INVALID_SOCKET;
    }
    return s;
}

static bool send_upstream(SOCKET s, const std::string& method, const std::string& path, const std::string& body, const std::string& accept) {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    if (!accept.empty()) req += "Accept: " + accept + "\r\n";
    req += "Connection: close\r\n\r\n";
    req += body;
    size_t off = 0;
    while (off < req.size()) {
        const int n = send(s, req.data() + off, (int) std::min<size_t>(req.size() - off, 1 << 20), 0);
        if (n <= 0) return false;
        off += (size_t) n;
    }
    return true;
}

static int recv_some(SOCKET s, std::string& buf) {
    char tmp[16384];
    const int n = recv(s, tmp, sizeof(tmp), 0);
    if (n > 0) buf.append(tmp, (size_t) n);
    return n;
}

struct UpHead {
    int status = 0;
    std::string ctype;
    bool chunked = false;
    long long content_length = -1;
};

static bool parse_up_head(const std::string& head, UpHead& h) {
    const size_t sp = head.find(' ');
    if (sp == std::string::npos) return false;
    h.status = atoi(head.c_str() + sp + 1);
    std::string low = head;
    for (char& c : low) c = (char) tolower((unsigned char) c);
    const size_t ct = low.find("\r\ncontent-type:");
    if (ct != std::string::npos) {
        size_t s = ct + 15;
        while (s < head.size() && head[s] == ' ') s++;
        const size_t e = head.find("\r\n", s);
        h.ctype = head.substr(s, e == std::string::npos ? std::string::npos : e - s);
    }
    h.chunked = low.find("transfer-encoding: chunked") != std::string::npos;
    const size_t cl = low.find("\r\ncontent-length:");
    if (cl != std::string::npos) {
        size_t s = cl + 17;
        while (s < low.size() && low[s] == ' ') s++;
        h.content_length = strtoll(low.c_str() + s, nullptr, 10);
    }
    return h.status > 0;
}

static UpHead upstream_get(int port, const std::string& path, std::string& body, bool& ok) {
    ok = false;
    UpHead h;
    SOCKET s = connect_local(port, 2);
    if (s == INVALID_SOCKET) return h;
    if (!send_upstream(s, "GET", path, "", "")) {
        closesocket(s);
        return h;
    }
    std::string data;
    while (data.find("\r\n\r\n") == std::string::npos) {
        if (recv_some(s, data) <= 0) break;
    }
    const size_t he = data.find("\r\n\r\n");
    if (he == std::string::npos || !parse_up_head(data.substr(0, he), h)) {
        closesocket(s);
        return h;
    }
    body = data.substr(he + 4);
    for (;;) {
        const int n = recv_some(s, body);
        if (n <= 0) break;
    }
    closesocket(s);
    ok = true;
    return h;
}

static std::string decode_chunked_body(const std::string& in) {
    std::string out;
    size_t i = 0;
    while (i < in.size()) {
        const size_t le = in.find("\r\n", i);
        if (le == std::string::npos) break;
        const size_t sz = (size_t) strtoull(in.substr(i, le - i).c_str(), nullptr, 16);
        if (sz == 0) break;
        if (le + 2 + sz > in.size()) {
            out.append(in, le + 2, in.size() - (le + 2));
            break;
        }
        out.append(in, le + 2, sz);
        i = le + 2 + sz + 2;
    }
    return out;
}

// Relay an upstream chunked body (SSE) to the client as soon as data arrives.
static void relay_chunked_stream(SOCKET up, SOCKET down, std::string buf) {
    size_t want = std::string::npos;
    for (;;) {
        if (want == std::string::npos) {
            const size_t le = buf.find("\r\n");
            if (le == std::string::npos) {
                if (buf.size() > (1u << 20)) return;
                if (recv_some(up, buf) <= 0) return;
                continue;
            }
            const std::string line = buf.substr(0, le);
            buf.erase(0, le + 2);
            const size_t semi = line.find(';');
            const size_t sz = (size_t) strtoull((semi == std::string::npos ? line : line.substr(0, semi)).c_str(), nullptr, 16);
            if (sz == 0) return;
            want = sz;
        }
        if (buf.size() < want) {
            if (recv_some(up, buf) <= 0) return;
            continue;
        }
        const std::string chunk = buf.substr(0, want);
        buf.erase(0, want);
        want = std::string::npos;
        while (buf.size() < 2) {
            if (recv_some(up, buf) <= 0) break;
        }
        if (buf.size() >= 2) buf.erase(0, 2);
        if (!send_all(down, chunk)) return;  // client closed the stream
    }
}

// Set the top-level "model" string in a JSON request body without reserializing
// other fields (used when proxying to an external OpenAI-compatible server).
static std::string set_json_model(const std::string& body, const std::string& model) {
    const std::string key = "\"model\"";
    const std::string val = "\"" + json_escape(model) + "\"";
    size_t i = 0;
    while (i < body.size()) {
        const size_t pos = body.find(key, i);
        if (pos == std::string::npos) break;
        size_t j = pos + key.size();
        while (j < body.size() && (body[j] == ' ' || body[j] == '\t' || body[j] == '\r' || body[j] == '\n')) j++;
        if (j >= body.size() || body[j] != ':') {
            i = pos + key.size();
            continue;
        }
        j++;
        while (j < body.size() && (body[j] == ' ' || body[j] == '\t' || body[j] == '\r' || body[j] == '\n')) j++;
        if (j >= body.size() || body[j] != '"') {
            i = pos + key.size();
            continue;
        }
        size_t end = j + 1;
        while (end < body.size()) {
            if (body[end] == '\\') {
                end += 2;
                continue;
            }
            if (body[end] == '"') {
                ++end;
                break;
            }
            ++end;
        }
        return body.substr(0, pos) + key + ":" + val + body.substr(end);
    }
    // No model field: insert one after the opening brace.
    const size_t open = body.find('{');
    if (open == std::string::npos) return body;
    return body.substr(0, open + 1) + key + ":" + val + "," + body.substr(open + 1);
}

static Reply proxy_upstream_request(SOCKET fd, int port, const std::string& label, const std::string& path, const std::string& body) {
    Reply r;
    bool stream = false;
    {
        JVal req;
        JParser p(body);
        if (p.parse(req) && req.type == JVal::OBJ) {
            if (const JVal* st = req.get("stream"); st && st->type == JVal::BOOL) stream = st->b;
        }
    }
    SOCKET up = connect_local(port, 600);
    if (up == INVALID_SOCKET) return make_error(502, label + " is not reachable");
    if (!send_upstream(up, "POST", path, body, stream ? "text/event-stream" : "*/*")) {
        closesocket(up);
        return make_error(502, "cannot send request to " + label);
    }
    std::string buf;
    while (buf.find("\r\n\r\n") == std::string::npos) {
        if (recv_some(up, buf) <= 0) break;
        if (buf.size() > (1u << 20)) break;
    }
    const size_t he = buf.find("\r\n\r\n");
    UpHead h;
    if (he == std::string::npos || !parse_up_head(buf.substr(0, he), h)) {
        closesocket(up);
        return make_error(502, "invalid response from " + label);
    }
    std::string rest = buf.substr(he + 4);
    if (h.ctype.rfind("text/event-stream", 0) == 0) {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n";
        if (!send_all(fd, hdr)) {
            closesocket(up);
            r.streamed = true;
            return r;
        }
        if (h.chunked) {
            relay_chunked_stream(up, fd, rest);
        } else {
            if (!rest.empty()) send_all(fd, rest);
            char tmp[16384];
            for (;;) {
                const int n = recv(up, tmp, sizeof(tmp), 0);
                if (n <= 0) break;
                if (!send_all(fd, std::string(tmp, (size_t) n))) break;
            }
        }
        closesocket(up);
        r.streamed = true;
        return r;
    }
    std::string payload = rest;
    if (h.content_length >= 0) {
        while ((long long) payload.size() < h.content_length) {
            if (recv_some(up, payload) <= 0) break;
        }
        if ((long long) payload.size() > h.content_length) payload.resize((size_t) h.content_length);
    } else {
        for (;;) {
            if (recv_some(up, payload) <= 0) break;
        }
    }
    closesocket(up);
    if (h.chunked) payload = decode_chunked_body(payload);
    r.status = h.status;
    r.body = payload;
    r.ctype = h.ctype.empty() ? "application/json" : h.ctype;
    return r;
}

static HANDLE g_text_job = nullptr;

static void text_fallback_stop(ServeState& S) {
    if (S.fb.proc) {
        HANDLE h = (HANDLE) S.fb.proc;
        TerminateProcess(h, 0);
        WaitForSingleObject(h, 3000);
        CloseHandle(h);
        S.fb.proc = nullptr;
    }
    if (g_text_job) {
        CloseHandle(g_text_job);
        g_text_job = nullptr;
    }
    S.fb.active = false;
    S.fb.port = 0;
}

static bool text_fallback_start(ServeState& S, const ServeOptions& o, const std::string& exe, int ctx, const std::string& reason, bool mark_fallback, std::string& err) {
    std::string root = o.models_dir;
    for (char& c : root)
        if (c == '\\') c = '/';
    CreateDirectoryA(root.c_str(), nullptr);
    const std::string cache = root + "/.cache";
    CreateDirectoryA(cache.c_str(), nullptr);
    S.fb.log_path = cache + "/llama-server.log";
    const int port = fallback_free_port();
    if (port <= 0) {
        err = "cannot find a free local port for the llama.cpp fallback server";
        return false;
    }
    const int batch = o.batch > 0 ? o.batch : 256;
    const int threads = o.threads > 0 ? o.threads : 6;
    // Map the built-in plan to llama.cpp flags: -ngl counts transformer blocks
    // (layer units in Nyala = blocks + output head), plus expert split, KV
    // types and flash attention.
    int ngl = 99;
    if (o.device == "cpu") ngl = 0;
    else if (o.plan.n_units > 0 && o.plan.n_gpu_layers >= o.plan.n_units) ngl = 99;
    else if (o.n_gpu_layers >= 0) ngl = std::max(0, o.n_gpu_layers - 1);
    int ncmoe = o.plan.n_cpu_moe > 0 ? o.plan.n_cpu_moe : o.n_cpu_moe;
    if (o.plan.n_layer > 0 && ncmoe > o.plan.n_layer) ncmoe = o.plan.n_layer;
    if (ncmoe < 0) ncmoe = 0;
    LlamaLaunch l;
    l.exe = exe;
    l.model = o.model;
    l.model_id = S.model_id;
    l.log_path = S.fb.log_path;
    l.port = port;
    l.ctx = ctx;
    l.threads = threads;
    l.ngl = ngl;
    l.ncmoe = ncmoe;
    l.batch = batch;
    l.kv_k = ggml_type_name(o.kv_type_k);
    l.kv_v = ggml_type_name(o.kv_type_v);
    l.flash_attn = o.flash_attn;
    const std::string cmd = llama_server_command(l);
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE logf = CreateFileA(S.fb.log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    HANDLE nul = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = logf;
    si.hStdError = logf;
    PROCESS_INFORMATION pi{};
    std::vector<char> cmdbuf(cmd.begin(), cmd.end());
    cmdbuf.push_back('\0');
    NYALA_LOG("[serve] llama.cpp engine: starting %s (log: %s)", exe.c_str(), S.fb.log_path.c_str());
    const BOOL ok = CreateProcessA(exe.c_str(), cmdbuf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (logf != INVALID_HANDLE_VALUE) CloseHandle(logf);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        err = "cannot start llama-server.exe (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    g_text_job = CreateJobObjectA(nullptr, nullptr);
    if (g_text_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (SetInformationJobObject(g_text_job, JobObjectExtendedLimitInformation, &li, sizeof(li))) AssignProcessToJobObject(g_text_job, pi.hProcess);
    }
    S.fb.proc = pi.hProcess;
    S.fb.port = port;
    const double t0 = now_ms();
    while (now_ms() - t0 < 180000.0) {
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            const std::string tail = read_tail(S.fb.log_path);
            text_fallback_stop(S);
            err = "llama-server exited during startup: " + tail;
            return false;
        }
        std::string b;
        bool got = false;
        const UpHead h = upstream_get(port, "/health", b, got);
        if (got && h.status == 200) {
            S.fb.active = true;
            S.fb.ctx = ctx;
            S.fb.batch = batch;
            S.fb.reason = reason;
            if (mark_fallback) {
                S.plan.gpu = false;
                S.plan.fallback = true;
                S.plan.device = "llama.cpp";
                S.plan.ctx = ctx;
                S.plan.reason = (reason.rfind("built-in engine unavailable", 0) == 0) ? reason : ("built-in engine unavailable; using llama.cpp fallback: " + reason);
            }
            NYALA_LOG("[serve] text backend: llama.cpp (port=%d, ctx=%d, ngl=%d, ncmoe=%d, kv=%s/%s, fa=%d, threads=%d)", port, ctx, ngl, ncmoe, l.kv_k.c_str(), l.kv_v.c_str(),
                       (int) l.flash_attn, threads);
            return true;
        }
        Sleep(150);
    }
    const std::string tail = read_tail(S.fb.log_path);
    text_fallback_stop(S);
    err = "llama.cpp server did not become ready in 180 s: " + tail;
    return false;
}

// ---------------------------------------------------------------------------
// Smart text engine selection and runtime recovery (issue #59)
// ---------------------------------------------------------------------------
static int serve_select_ctx(const ServeOptions& o) {
    if (o.ctx > 0) return o.ctx;
    if (o.plan.ctx >= 256) return o.plan.ctx;
    return 4096;
}

static void own_engine_stop(ServeState& S) {
    S.eng.free();
    S.tok.free();
    model_free(S.model);
    env_free(S.env);
    S.env = GgmlEnv();
    S.model = Model();
    S.tok = Tokenizer();
    S.eng = Engine();
    S.kv_valid = false;
    S.kv_tokens.clear();
}

static bool own_engine_start(ServeState& S, const ServeOptions& o, std::string& err) {
    own_engine_stop(S);
    if (!env_init(S.env, o.ggml_dir, o.device, o.threads, err)) return false;
    S.model.n_gpu_layers = o.n_gpu_layers;
    S.model.n_cpu_moe = o.n_cpu_moe;
    if (!model_load(S.model, S.env, o.model, err)) {
        own_engine_stop(S);
        return false;
    }
    if (!S.tok.load(o.model, err)) {
        own_engine_stop(S);
        return false;
    }
    S.eng.n_batch = o.batch > 0 ? o.batch : 256;
    S.eng.flash_attn = o.flash_attn;
    S.eng.op_offload = o.op_offload;
    S.eng.kv_type_k = o.kv_type_k;
    S.eng.kv_type_v = o.kv_type_v;
    S.eng.kv_rot = o.kv_rot;
    const int ctx = o.ctx > 0 ? o.ctx : model_auto_ctx(S.model, S.env, o.kv_type_k, o.kv_type_v);
    if (!S.eng.init(S.model, S.env, ctx, err) || !S.eng.autotune(err)) {
        own_engine_stop(S);
        return false;
    }
    S.kv_valid = false;
    S.kv_tokens.clear();
    return true;
}

static void publish_state(ServeState& S) {
    EnterCriticalSection(&g_state_cs);
    if (S.ext.active) {
        S.active_backend = "ollama";
        S.active_device = "ollama";
        S.active_ctx = 0;
        S.active_batch = 0;
        S.active_reason = S.sel.reason;
    } else if (S.fb.active) {
        S.active_backend = "llama.cpp";
        S.active_device = "llama.cpp";
        S.active_ctx = S.fb.ctx;
        S.active_batch = S.fb.batch;
        S.active_reason = S.fb.reason;
    } else {
        S.active_backend = "nyala";
        S.active_device = S.env.dev ? std::string(ggml_backend_dev_name(S.env.dev)) : std::string("CPU");
        S.active_ctx = S.eng.n_ctx;
        S.active_batch = S.eng.n_batch;
        S.active_reason = S.sel.reason;
    }
    LeaveCriticalSection(&g_state_cs);
}

// Switch to the other compatible engine after a hard failure. The caller holds
// g_engine_cs (no text request is using the engine). Updates the experience
// store so the next start also knows what failed.
static bool serve_recover_text(ServeState& S, const std::string& failed, const std::string& reason, std::string& err) {
    ServeOptions& o = S.opts;
    NYALA_LOG("[serve] text engine failure on %s: %s", failed.c_str(), reason.c_str());
    TextSelection sel = S.sel;
    sel.workload = selection_workload(o.workload);
    const std::string exe = find_llama_server_path(o.ggml_dir, o.llama_server);
    const int ctx = serve_select_ctx(o);
    const double now = (double) time(nullptr);
    if (failed == "nyala") {
        sel.fail_nyala++;
        sel.nyala.ok = false;
        sel.nyala.error = reason.substr(0, 180);
        if (sel.fail_nyala >= 2) sel.failed_nyala = true;
        if (exe.empty()) {
            err = "built-in engine failed and llama-server.exe is not available";
            S.sel = sel;
            return false;
        }
        own_engine_stop(S);
        if (!text_fallback_start(S, o, exe, ctx, "recovered from built-in engine failure: " + reason.substr(0, 140), false, err)) return false;
        sel.engine = "llama";
        sel.source = "recovered";
        sel.basis = "recovered";
        sel.failed_llama = false;
        sel.reason = "switched to llama.cpp after built-in engine failure: " + reason.substr(0, 140);
        sel.updated = now;
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[serve] recovered: now using llama.cpp (%s)", S.sel.reason.c_str());
        return true;
    }
    sel.fail_llama++;
    sel.llama.ok = false;
    sel.llama.error = reason.substr(0, 180);
    if (sel.fail_llama >= 2) sel.failed_llama = true;
    const int ctx_eff = ctx;
    if (!exe.empty()) {
        text_fallback_stop(S);
        std::string lerr;
        if (text_fallback_start(S, o, exe, ctx_eff, "restarted llama.cpp after failure: " + reason.substr(0, 120), false, lerr)) {
            sel.engine = "llama";
            sel.source = "recovered";
            sel.basis = "recovered";
            sel.reason = "restarted llama.cpp after failure: " + reason.substr(0, 140);
            sel.failed_llama = sel.fail_llama >= 2;
            sel.updated = now;
            S.sel = sel;
            experience_text_save(S.selkey, S.sel);
            publish_state(S);
            NYALA_LOG("[serve] recovered: llama.cpp restarted (%s)", S.sel.reason.c_str());
            return true;
        }
        err = lerr;
    }
    text_fallback_stop(S);
    std::string oerr;
    if (own_engine_start(S, o, oerr)) {
        S.own_compatible = true;
        sel.engine = "nyala";
        sel.source = "recovered";
        sel.basis = "recovered";
        sel.reason = "switched to built-in engine after llama.cpp failure: " + reason.substr(0, 140);
        sel.failed_llama = sel.fail_llama >= 2;
        sel.updated = now;
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[serve] recovered: now using built-in engine (%s)", S.sel.reason.c_str());
        return true;
    }
    err = "no text engine could be recovered: llama: " + (err.empty() ? reason : err) + "; built-in: " + oerr;
    return false;
}

static bool serve_local_model_file(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static bool ollama_pick_model(const std::vector<std::string>& models, const std::string& requested, std::string& out, std::string& err) {
    for (const auto& m : models)
        if (m == requested) {
            out = m;
            return true;
        }
    if (requested.find(':') == std::string::npos) {
        const std::string latest = requested + ":latest";
        for (const auto& m : models)
            if (m == latest) {
                out = m;
                return true;
            }
        std::vector<std::string> base;
        for (const auto& m : models) {
            const size_t c = m.find(':');
            if ((c == std::string::npos ? m : m.substr(0, c)) == requested) base.push_back(m);
        }
        if (base.size() == 1) {
            out = base[0];
            return true;
        }
        if (base.size() > 1) {
            std::string list;
            for (const auto& m : base) list += (list.empty() ? "" : ", ") + m;
            err = "ambiguous model name; matches: " + list;
            return false;
        }
    }
    std::string avail;
    for (const auto& m : models) avail += (avail.empty() ? "" : ", ") + m;
    err = avail.empty() ? "no models installed" : ("installed models: " + avail);
    return false;
}

// Serve an installed Ollama model through Nyala's API. Ollama is discovered
// locally; its native /api/generate timings feed the experience store and
// requests are proxied to its OpenAI-compatible endpoints.
static bool serve_ollama_select(ServeState& S, std::string& err) {
    const ServeOptions& o = S.opts;
    const std::string url = ollama_default_url(o.ollama_url);
    const std::string workload = selection_workload(o.workload);
    S.hw = hw_fingerprint(o.ggml_dir, o.device, o.threads);
    OllamaInfo info = ollama_discover(url);
    if (!info.reachable) {
        err = "Ollama is not reachable at " + url + (info.error.empty() ? "" : " (" + info.error + ")") +
              "; start Ollama or pass -m MODEL.gguf for a local engine";
        return false;
    }
    std::string resolved, perr;
    if (!ollama_pick_model(info.models, o.model, resolved, perr)) {
        err = "Ollama at " + info.url + " has no model '" + o.model + "' (" + perr + ")";
        return false;
    }
    S.model_id = resolved;
    S.selkey = make_ollama_select_key(o.models_dir, info.url, resolved, info.version, S.hw, workload);
    TextSelection cached;
    const bool have_cache = experience_text_load(S.selkey, cached);
    const double now = (double) time(nullptr);
    TextSelection sel;
    sel.workload = workload;
    sel.updated = now;
    if (have_cache && cached.engine == "ollama" && cached.ollama.ok) {
        sel = cached;
        sel.source = "cache";
        sel.updated = now;
    } else if (o.engine_bench == "off") {
        sel.engine = "ollama";
        sel.basis = "external";
        sel.source = "external";
        sel.ollama.ok = true;
        sel.ollama.updated = now;
        sel.reason = "Ollama " + info.url + " (model " + resolved + (info.version.empty() ? "" : ", v" + info.version) + "); probe skipped (--engine-bench off)";
    } else {
        const int pctx = o.ctx > 0 ? o.ctx : 4096;
        const std::string probe_prompt = probe_prompt_text_for(workload, pctx, 12);
        TextProbeResult rp = probe_ollama_model(info.url, resolved, 12, probe_prompt);
        sel.engine = "ollama";
        sel.basis = "external";
        sel.source = o.text_backend == "ollama" ? "forced" : "external";
        sel.ollama.ok = rp.ok;
        sel.ollama.prefill_tps = rp.prefill_tps;
        sel.ollama.decode_tps = rp.decode_tps;
        sel.ollama.error = rp.error;
        sel.ollama.updated = now;
        sel.ollama.score = rp.ok ? selection_score(rp.prefill_tps, rp.decode_tps, workload) : 0.0;
        char rb[640];
        if (rp.ok) {
            snprintf(rb, sizeof(rb), "external Ollama %s (model %s%s): benchmark (%s, probe %d tokens): %.1f tok/s prefill, %.1f tok/s decode (score %.1f)", info.url.c_str(),
                     resolved.c_str(), info.version.empty() ? "" : (", v" + info.version).c_str(), workload.c_str(), rp.prompt_tokens, rp.prefill_tps, rp.decode_tps,
                     sel.ollama.score);
        } else {
            snprintf(rb, sizeof(rb), "external Ollama %s (model %s%s): probe failed: %s", info.url.c_str(), resolved.c_str(),
                     info.version.empty() ? "" : (", v" + info.version).c_str(), rp.error.substr(0, 180).c_str());
        }
        sel.reason = rb;
        if (rp.ok) experience_text_save(S.selkey, sel);
    }
    S.sel = sel;
    S.ext.active = true;
    S.ext.port = info.port;
    S.ext.url = info.url;
    S.ext.model = resolved;
    S.ext.version = info.version;
    S.ext.local_fallback = false;
    S.own_compatible = false;
    publish_state(S);
    if (S.sel.source == "cache") NYALA_LOG("[auto] engine ollama (cache, %s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
    else NYALA_LOG("[auto] engine ollama (%s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
    return true;
}

// Resolve an Ollama model paired with a local GGUF: explicit --ollama-model,
// or automatic /api/show metadata match (same architecture, shape and quant).
static bool serve_local_ollama_candidate(ServeState& S, const ServeOptions& o, OllamaMatch& om) {
    (void) S;
    const std::string url = ollama_default_url(o.ollama_url);
    if (!o.ollama_model.empty()) {
        OllamaInfo info = ollama_discover(url);
        if (!info.reachable) {
            om.error = "Ollama not reachable at " + url + (info.error.empty() ? "" : ": " + info.error);
            return false;
        }
        std::string resolved, perr;
        if (!ollama_pick_model(info.models, o.ollama_model, resolved, perr)) {
            om.error = "Ollama has no model '" + o.ollama_model + "' (" + perr + ")";
            return false;
        }
        om.found = true;
        om.url = info.url;
        om.port = info.port;
        om.version = info.version;
        om.model = resolved;
        om.reason = "explicit --ollama-model " + resolved;
        return true;
    }
    GgufSignature sig;
    std::string serr;
    if (!gguf_signature(o.model, sig, serr)) {
        om.error = serr;
        return false;
    }
    om = ollama_match_model(url, sig);
    return om.found;
}

static void serve_ext_activate(ServeState& S, const OllamaMatch& om, bool local_fallback) {
    S.ext.active = true;
    S.ext.port = om.port;
    S.ext.url = om.url;
    S.ext.model = om.model;
    S.ext.version = om.version;
    S.ext.local_fallback = local_fallback;
}

// Runtime recovery for a local GGUF served through Ollama: stop the external
// engine, remember the failure and start the best local engine.
static bool serve_recover_ollama(ServeState& S, const std::string& reason, std::string& err) {
    ServeOptions& o = S.opts;
    NYALA_LOG("[serve] text engine failure on ollama: %s", reason.c_str());
    TextSelection sel = S.sel;
    sel.workload = selection_workload(o.workload);
    const double now = (double) time(nullptr);
    sel.fail_ollama++;
    sel.ollama.ok = false;
    sel.ollama.error = reason.substr(0, 180);
    if (sel.fail_ollama >= 2) sel.failed_ollama = true;
    const std::string exe = find_llama_server_path(o.ggml_dir, o.llama_server);
    const int ctx = serve_select_ctx(o);
    S.ext.active = false;
    S.ext.port = 0;
    S.ext.local_fallback = false;
    S.ext.url.clear();
    S.ext.model.clear();
    S.ext.version.clear();
    const bool want_llama = !exe.empty() && !sel.failed_llama && sel.llama.ok &&
                            (!sel.nyala.ok || sel.llama.score > sel.nyala.score * (1.0 + engine_switch_margin()));
    const bool first_llama = want_llama;
    if (first_llama) {
        std::string lerr;
        if (text_fallback_start(S, o, exe, ctx, "recovered from Ollama failure: " + reason.substr(0, 120), false, lerr)) {
            sel.engine = "llama";
            sel.source = "recovered";
            sel.basis = "recovered";
            sel.reason = "switched to llama.cpp after Ollama failure: " + reason.substr(0, 140);
            sel.updated = now;
            S.sel = sel;
            experience_text_save(S.selkey, S.sel);
            publish_state(S);
            NYALA_LOG("[serve] recovered: now using llama.cpp (%s)", S.sel.reason.c_str());
            return true;
        }
        err = lerr;
    }
    std::string oerr;
    if (own_engine_start(S, o, oerr)) {
        S.own_compatible = true;
        sel.engine = "nyala";
        sel.source = "recovered";
        sel.basis = "recovered";
        sel.reason = "switched to built-in engine after Ollama failure: " + reason.substr(0, 140);
        sel.updated = now;
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[serve] recovered: now using built-in engine (%s)", S.sel.reason.c_str());
        return true;
    }
    if (!first_llama && !exe.empty()) {
        std::string lerr;
        if (text_fallback_start(S, o, exe, ctx, "recovered from Ollama failure: " + reason.substr(0, 120), false, lerr)) {
            sel.engine = "llama";
            sel.source = "recovered";
            sel.basis = "recovered";
            sel.reason = "switched to llama.cpp after Ollama failure: " + reason.substr(0, 140);
            sel.updated = now;
            S.sel = sel;
            experience_text_save(S.selkey, S.sel);
            publish_state(S);
            NYALA_LOG("[serve] recovered: now using llama.cpp (%s)", S.sel.reason.c_str());
            return true;
        }
        oerr += "; llama: " + lerr;
    }
    err = "no local text engine could be recovered after Ollama failure: " + (oerr.empty() ? reason : oerr);
    return false;
}

// Choose and start the text engine: reuse a cached decision, benchmark the
// compatible engines (built-in, llama.cpp and a matching Ollama model) once,
// or fall back to the only compatible engine.
static bool serve_engine_select(ServeState& S, std::string& err) {
    const ServeOptions& o = S.opts;
    const std::string exe = find_llama_server_path(o.ggml_dir, o.llama_server);
    const std::string workload = selection_workload(o.workload);
    if (!serve_local_model_file(o.model)) {
        if (o.text_backend == "nyala" || o.text_backend == "llama") {
            err = "model file not found: " + o.model;
            return false;
        }
        return serve_ollama_select(S, err);
    }
    // Local GGUF: pair with an Ollama model (same architecture, shape and
    // quantization). The cache key includes the candidate tag so a newly
    // installed Ollama model gets one fresh three-engine benchmark.
    OllamaMatch om;
    bool om_found = false;
    std::string om_tag;
    {
        om_found = serve_local_ollama_candidate(S, o, om);
        if (om_found) {
            om_tag = "ollama=" + om.model + "@" + om.url + "@" + om.version;
        } else if (o.text_backend == "ollama") {
            err = "cannot use Ollama for local model " + o.model + ": " + (om.error.empty() ? "no matching model" : om.error);
            return false;
        } else if (o.text_backend == "auto" && !o.ollama_model.empty()) {
            NYALA_LOG("warning: Ollama model '%s' unavailable: %s; using local engines", o.ollama_model.c_str(), om.error.c_str());
        } else if (o.text_backend == "auto") {
            NYALA_LOG("[auto] ollama candidate: %s", om.error.empty() ? "no match" : om.error.c_str());
        }
    }
    S.hw = hw_fingerprint(o.ggml_dir, o.device, o.threads);
    S.selkey = make_text_select_key(o.models_dir, o.model, S.hw, o.plan, o.batch, o.threads, workload, o.ggml_dir, o.llama_server, om_tag);
    TextSelection cached;
    const bool have_cache = experience_text_load(S.selkey, cached);
    if (have_cache) S.sel = cached;
    unsigned long long model_bytes = 0;
    {
        FILE* mf = fopen(o.model.c_str(), "rb");
        if (mf) {
            fseek(mf, 0, SEEK_END);
            const long sz = ftell(mf);
            if (sz > 0) model_bytes = (unsigned long long) sz;
            fclose(mf);
        }
    }
    const bool can_bench = (o.engine_bench == "on") || (o.engine_bench == "auto" && model_bytes > 0 && model_bytes <= (4ull << 30));
    const int ctx = serve_select_ctx(o);
    const double now = (double) time(nullptr);

    // Forced Ollama for a local model: benchmark/probe once and serve it.
    if (o.text_backend == "ollama") {
        TextSelection sel;
        sel.workload = workload;
        sel.updated = now;
        sel.engine = "ollama";
        sel.basis = "forced";
        sel.source = "forced";
        if (o.engine_bench != "off") {
            const std::string probe_prompt = probe_prompt_text_for(workload, ctx, 12);
            TextProbeResult ro = probe_ollama_model(om.url, om.model, 12, probe_prompt);
            sel.ollama.ok = ro.ok;
            sel.ollama.prefill_tps = ro.prefill_tps;
            sel.ollama.decode_tps = ro.decode_tps;
            sel.ollama.error = ro.error;
            sel.ollama.updated = now;
            sel.ollama.score = ro.ok ? selection_score(ro.prefill_tps, ro.decode_tps, workload) : 0.0;
            char fb[640];
            if (ro.ok) snprintf(fb, sizeof(fb), "Ollama model %s (%s): benchmark (%s, probe %d tokens): %.1f tok/s prefill, %.1f tok/s decode (score %.1f)", om.model.c_str(), om.reason.c_str(),
                                workload.c_str(), ro.prompt_tokens, ro.prefill_tps, ro.decode_tps, sel.ollama.score);
            else snprintf(fb, sizeof(fb), "Ollama model %s (%s): forced; probe failed: %s", om.model.c_str(), om.reason.c_str(), ro.error.substr(0, 180).c_str());
            sel.reason = fb;
        } else {
            sel.reason = "Ollama model " + om.model + " (" + om.reason + "); forced by --text-backend ollama; probe skipped (--engine-bench off)";
        }
        serve_ext_activate(S, om, false);
        S.sel = sel;
        S.own_compatible = false;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine ollama (forced): %s", sel.reason.c_str());
        return true;
    }

    // Forced llama.cpp keeps the explicit behavior.
    if (o.text_backend == "llama") {
        if (exe.empty()) {
            NYALA_LOG("error: llama-server.exe not found (pass --llama-server PATH or place it in runtime/llama/)");
            return false;
        }
        if (!text_fallback_start(S, o, exe, ctx, "selected by --text-backend llama", true, err)) return false;
        S.sel = TextSelection();
        S.sel.engine = "llama";
        S.sel.basis = "forced";
        S.sel.source = "forced";
        S.sel.reason = "selected by --text-backend llama";
        S.sel.workload = workload;
        S.sel.updated = now;
        S.sel.failed_nyala = have_cache ? cached.failed_nyala : false;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        return true;
    }

    const bool can_probe_llama = !exe.empty() && !S.sel.failed_llama;
    const bool can_probe_ollama = om_found && !S.sel.failed_ollama;
    const bool can_probe_any = can_bench && (can_probe_llama || can_probe_ollama);
    const bool upgrade_heuristic = have_cache && S.sel.basis == "heuristic" && can_probe_any;
    const bool reuse_cached = have_cache && !upgrade_heuristic;

    // Cached Ollama decision for a local model: use Ollama directly when the
    // matching model is still available; otherwise switch to a local engine.
    if (reuse_cached && S.sel.engine == "ollama" && !S.sel.failed_ollama) {
        if (om_found) {
            serve_ext_activate(S, om, true);
            S.own_compatible = false;
            S.sel.source = "cache";
            S.sel.workload = workload;
            publish_state(S);
            NYALA_LOG("[auto] engine ollama (cache, %s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
            return true;
        }
        NYALA_LOG("[serve] cached Ollama engine unavailable (%s); switching to a local engine", om.error.empty() ? "no match" : om.error.c_str());
        TextSelection sel = S.sel;
        sel.fail_ollama++;
        sel.ollama.ok = false;
        sel.ollama.error = ("Ollama unavailable: " + om.error).substr(0, 180);
        if (sel.fail_ollama >= 2) sel.failed_ollama = true;
        const bool prefer_llama = !exe.empty() && !sel.failed_llama && cached.llama.ok &&
                                  (!cached.nyala.ok || cached.llama.score > cached.nyala.score * (1.0 + engine_switch_margin()));
        bool llama_ok = false;
        std::string lerr;
        if (prefer_llama) llama_ok = text_fallback_start(S, o, exe, ctx, "recovered from Ollama failure", false, lerr);
        bool own_ok = false;
        std::string own_err;
        if (!llama_ok) own_ok = own_engine_start(S, o, own_err);
        if (!own_ok && !llama_ok && !prefer_llama && !exe.empty()) llama_ok = text_fallback_start(S, o, exe, ctx, "recovered from Ollama failure", false, lerr);
        if (!llama_ok && !own_ok) {
            err = "cached Ollama engine unavailable and no local engine could start: " + om.error + "; built-in: " + own_err + "; llama: " + lerr;
            return false;
        }
        sel.engine = llama_ok ? "llama" : "nyala";
        S.own_compatible = own_ok && !llama_ok;
        sel.source = "recovered";
        sel.basis = "recovered";
        sel.workload = workload;
        sel.updated = now;
        sel.reason = "Ollama engine unavailable; switched to " + sel.engine + " (" + om.error.substr(0, 120) + ")";
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine %s (recovered): %s", S.sel.engine.c_str(), S.sel.reason.c_str());
        return true;
    }

    // Cached llama.cpp decision: start it directly (no need to load the built-in engine).
    if (reuse_cached && S.sel.engine == "llama" && !S.sel.failed_llama) {
        if (!exe.empty()) {
            std::string lerr;
            if (text_fallback_start(S, o, exe, ctx, S.sel.reason, false, lerr)) {
                if (S.sel.failed_nyala) NYALA_LOG("[serve] built-in engine unavailable (cached): %s", S.sel.nyala.error.c_str());
                S.sel.source = "cache";
                S.sel.workload = workload;
                publish_state(S);
                NYALA_LOG("[auto] engine llama.cpp (cache, %s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
                return true;
            }
            NYALA_LOG("[serve] cached llama.cpp engine failed to start: %s", lerr.c_str());
            S.sel.fail_llama++;
            if (S.sel.fail_llama >= 2) S.sel.failed_llama = true;
            S.sel.llama.ok = false;
            S.sel.llama.error = lerr.substr(0, 180);
        }
    }

    // Try the built-in engine unless the cache says it cannot load this model
    // and llama.cpp was cached as the working choice.
    const bool skip_own = have_cache && cached.engine == "llama" && cached.failed_nyala && reuse_cached;
    bool own_ok = false;
    std::string own_err;
    if (skip_own) {
        own_err = cached.nyala.error;
        NYALA_LOG("[serve] built-in engine unavailable (cached): %s", own_err.c_str());
    } else {
        own_ok = own_engine_start(S, o, own_err);
        if (!own_ok && o.text_backend != "nyala") NYALA_LOG("[serve] built-in engine unavailable: %s", own_err.c_str());
    }
    S.own_compatible = own_ok;

    if (o.text_backend == "nyala") {
        if (!own_ok) {
            NYALA_LOG("error: %s", own_err.c_str());
            return false;
        }
        S.sel = TextSelection();
        S.sel.engine = "nyala";
        S.sel.basis = "forced";
        S.sel.source = "forced";
        S.sel.reason = "selected by --text-backend nyala";
        S.sel.workload = workload;
        S.sel.updated = now;
        S.sel.nyala.ok = true;
        S.sel.nyala.updated = now;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        return true;
    }

    // Built-in engine cannot load this model: managed llama.cpp fallback.
    if (!own_ok) {
        if (exe.empty()) {
            NYALA_LOG("error: %s", own_err.c_str());
            NYALA_LOG("hint: automatic fallback to llama.cpp needs llama-server.exe (pass --llama-server PATH or place it in runtime/llama/)");
            return false;
        }
        const std::string reason = "built-in engine unavailable; using llama.cpp fallback: " + own_err;
        NYALA_LOG("[serve] %s", reason.c_str());
        if (!text_fallback_start(S, o, exe, ctx, reason, true, err)) {
            NYALA_LOG("error: %s", err.c_str());
            return false;
        }
        S.sel = have_cache ? cached : TextSelection();
        S.sel.engine = "llama";
        S.sel.source = have_cache ? "cache" : "fallback";
        S.sel.basis = "fallback";
        S.sel.reason = reason;
        S.sel.workload = workload;
        S.sel.updated = now;
        S.sel.failed_nyala = true;
        S.sel.failed_llama = false;
        S.sel.nyala.ok = false;
        S.sel.nyala.error = own_err;
        S.sel.nyala.updated = now;
        S.sel.llama.ok = true;
        S.sel.llama.updated = now;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine llama.cpp (%s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
        return true;
    }

    // Built-in is compatible. If the cached decision was llama.cpp but its
    // start failed above, recover to the built-in engine and remember it.
    if (reuse_cached && cached.engine == "llama" && !cached.failed_llama) {
        TextSelection sel = S.sel;
        sel.engine = "nyala";
        sel.source = "recovered";
        sel.basis = "recovered";
        sel.reason = "llama.cpp failed to start; using built-in engine (" + sel.llama.error.substr(0, 120) + ")";
        sel.workload = workload;
        sel.updated = now;
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine nyala (recovered): %s", S.sel.reason.c_str());
        return true;
    }

    // Cached built-in decision: reuse without benchmarking.
    if (reuse_cached && S.sel.engine == "nyala") {
        S.sel.source = "cache";
        S.sel.workload = workload;
        publish_state(S);
        NYALA_LOG("[auto] engine nyala (cache, %s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
        return true;
    }

    // Fresh decision without a benchmark: built-in engine heuristic.
    if (!can_probe_any) {
        TextSelection sel;
        if (have_cache) {
            sel = S.sel;
            if (sel.failed_llama) sel.failed_llama = true;
        }
        sel.engine = "nyala";
        sel.basis = "heuristic";
        sel.source = "heuristic";
        sel.reason = (exe.empty() && !om_found)
                         ? "built-in engine selected (llama-server.exe not found and no matching Ollama model)"
                         : (sel.failed_llama ? "built-in engine selected (llama.cpp previously failed)"
                                             : "built-in engine selected (benchmark skipped: --engine-bench off or model larger than 4 GiB; run nyala tune -m MODEL to measure)");
        sel.workload = workload;
        sel.updated = now;
        sel.failed_nyala = false;
        sel.nyala.ok = true;
        sel.nyala.updated = now;
        if (exe.empty()) {
            sel.llama.ok = false;
            sel.llama.error = "llama-server.exe not found";
        }
        if (!om_found) {
            sel.ollama.ok = false;
            sel.ollama.error = om.error.empty() ? "no matching Ollama model" : om.error;
        }
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine nyala (%s): %s", sel.basis.c_str(), sel.reason.c_str());
        return true;
    }

    // Benchmark the compatible engines once and remember the winner.
    NYALA_LOG("[auto] engine probe: benchmarking built-in%s%s (workload=%s)", exe.empty() ? "" : " and llama.cpp",
              om_found ? (" and Ollama (" + om.model + ")").c_str() : "", workload.c_str());
    TextSelection sel;
    if (have_cache) {
        sel.fail_nyala = cached.fail_nyala;
        sel.fail_llama = cached.fail_llama;
        sel.fail_ollama = cached.fail_ollama;
        sel.failed_ollama = cached.failed_ollama;
    }
    sel.workload = workload;
    sel.updated = now;
    // Same workload-aware probe text for every engine (issue #66).
    const std::string probe_prompt = probe_prompt_text_for(workload, ctx, 12);
    TextProbeResult rn = probe_nyala_loaded(S.eng, S.tok, 12, probe_prompt);
    S.kv_valid = false;
    S.kv_tokens.clear();
    sel.nyala.ok = rn.ok;
    sel.nyala.prefill_tps = rn.prefill_tps;
    sel.nyala.decode_tps = rn.decode_tps;
    sel.nyala.error = rn.error;
    sel.nyala.updated = now;
    sel.nyala.score = rn.ok ? selection_score(rn.prefill_tps, rn.decode_tps, workload) : 0.0;
    own_engine_stop(S);

    TextProbeResult rl;
    std::string llama_start_err;
    bool llama_started = false;
    if (can_probe_llama) {
        llama_started = text_fallback_start(S, o, exe, ctx, "engine probe", false, llama_start_err);
        if (llama_started) {
            rl = probe_llama_server(S.fb.port, 12, probe_prompt);
            rl.load_ok = true;
            text_fallback_stop(S);
        } else {
            rl.ok = false;
            rl.error = llama_start_err;
        }
    } else {
        rl.ok = false;
        rl.error = exe.empty() ? "llama-server.exe not found" : "llama.cpp previously failed";
    }
    sel.llama.ok = rl.ok;
    sel.llama.prefill_tps = rl.prefill_tps;
    sel.llama.decode_tps = rl.decode_tps;
    sel.llama.error = rl.error;
    sel.llama.updated = now;
    sel.llama.score = rl.ok ? selection_score(rl.prefill_tps, rl.decode_tps, workload) : 0.0;

    TextProbeResult ro;
    if (can_probe_ollama) {
        ro = probe_ollama_model(om.url, om.model, 12, probe_prompt);
    } else {
        ro.ok = false;
        ro.error = om_found ? "Ollama previously failed for this model" : (om.error.empty() ? "no matching Ollama model" : om.error);
    }
    sel.ollama.ok = ro.ok;
    sel.ollama.prefill_tps = ro.prefill_tps;
    sel.ollama.decode_tps = ro.decode_tps;
    sel.ollama.error = ro.error;
    sel.ollama.updated = now;
    sel.ollama.score = ro.ok ? selection_score(ro.prefill_tps, ro.decode_tps, workload) : 0.0;
    sel.failed_nyala = false;
    sel.failed_llama = !exe.empty() && !llama_started;

    std::string rb;
    char fb[640];
    const int probe_tokens = rn.ok ? rn.prompt_tokens : (rl.ok ? rl.prompt_tokens : (ro.ok ? ro.prompt_tokens : 0));
    if (rn.ok && rl.ok) {
        snprintf(fb, sizeof(fb), "benchmark (%s, probe %d tokens): built-in %.1f tok/s prefill, %.1f tok/s decode (score %.1f); llama.cpp %.1f prefill, %.1f decode (score %.1f)", workload.c_str(), rn.prompt_tokens,
                 rn.prefill_tps, rn.decode_tps, sel.nyala.score, rl.prefill_tps, rl.decode_tps, sel.llama.score);
        rb = fb;
    } else if (rn.ok) {
        snprintf(fb, sizeof(fb), "benchmark (%s, probe %d tokens): built-in score %.1f; llama.cpp probe failed: %s", workload.c_str(), rn.prompt_tokens, sel.nyala.score, rl.error.substr(0, 120).c_str());
        rb = fb;
    } else if (rl.ok) {
        snprintf(fb, sizeof(fb), "benchmark (%s, probe %d tokens): llama.cpp score %.1f; built-in probe failed: %s", workload.c_str(), rl.prompt_tokens, sel.llama.score, rn.error.substr(0, 120).c_str());
        rb = fb;
    } else {
        snprintf(fb, sizeof(fb), "benchmark failed for local engines; built-in: %s; llama.cpp: %s", rn.error.substr(0, 80).c_str(), rl.error.substr(0, 80).c_str());
        rb = fb;
    }
    if (om_found) {
        if (ro.ok) {
            snprintf(fb, sizeof(fb), "; Ollama %s (%s): %.1f prefill, %.1f decode (score %.1f)", om.model.c_str(), om.reason.c_str(), ro.prefill_tps, ro.decode_tps, sel.ollama.score);
            rb += fb;
        } else {
            snprintf(fb, sizeof(fb), "; Ollama %s probe failed: %s", om.model.c_str(), ro.error.substr(0, 120).c_str());
            rb += fb;
        }
        if (probe_tokens > 0 && rb.find("probe ") == std::string::npos) {
            // keep probe token count visible when only Ollama produced a probe
            char pb[96];
            snprintf(pb, sizeof(pb), " [probe %d tokens]", probe_tokens);
            rb += pb;
        }
    }
    sel.reason = rb;
    std::string choice = "nyala";
    double best_score = rn.ok ? sel.nyala.score : 0.0;
    bool llama_qual = rl.ok && !sel.failed_llama && sel.llama.score > sel.nyala.score * (1.0 + engine_switch_margin());
    bool ollama_qual = ro.ok && om_found && !sel.failed_ollama && sel.ollama.score > sel.nyala.score * (1.0 + engine_switch_margin());
    if (!rn.ok) {
        llama_qual = rl.ok && !sel.failed_llama;
        ollama_qual = ro.ok && om_found && !sel.failed_ollama;
    }
    if (llama_qual && sel.llama.score > best_score) {
        choice = "llama";
        best_score = sel.llama.score;
    }
    if (ollama_qual && sel.ollama.score > best_score) {
        choice = "ollama";
        best_score = sel.ollama.score;
    }
    if (choice == "ollama") {
        serve_ext_activate(S, om, true);
        S.own_compatible = false;
        sel.engine = "ollama";
        sel.basis = "bench";
        sel.source = "bench";
        S.sel = sel;
        experience_text_save(S.selkey, S.sel);
        publish_state(S);
        NYALA_LOG("[auto] engine ollama (%s): %s", S.sel.basis.c_str(), S.sel.reason.c_str());
        return true;
    }
    bool choose_llama = (choice == "llama");
    if (choose_llama) {
        if (text_fallback_start(S, o, exe, ctx, sel.reason, false, err)) {
            sel.engine = "llama";
        } else {
            sel.failed_llama = true;
            sel.engine = "nyala";
            sel.source = "recovered";
            sel.basis = "recovered";
            sel.reason += "; llama.cpp restart failed, using built-in: " + err.substr(0, 120);
            if (!own_engine_start(S, o, err)) return false;
            choose_llama = false;
        }
    } else {
        if (!own_engine_start(S, o, err)) {
            if (exe.empty() || !text_fallback_start(S, o, exe, ctx, "built-in reload failed", true, err)) {
                NYALA_LOG("error: %s", err.c_str());
                return false;
            }
            sel.engine = "llama";
            sel.failed_nyala = true;
            sel.nyala.ok = false;
            sel.nyala.error = "built-in reload failed: " + err.substr(0, 120);
            sel.source = "recovered";
            sel.basis = "recovered";
        } else {
            sel.engine = "nyala";
        }
    }
    if (sel.basis != "recovered") {
        sel.basis = "bench";
        sel.source = "bench";
    }
    S.sel = sel;
    experience_text_save(S.selkey, S.sel);
    publish_state(S);
    NYALA_LOG("[auto] engine %s (%s): %s", S.sel.engine.c_str(), S.sel.basis.c_str(), S.sel.reason.c_str());
    return true;
}

static Reply handle_request(ServeState& S, SOCKET fd, const std::string& method, const std::string& path, const std::string& body, bool allow_recover = true) {
    if (method == "GET" && path == "/health") return {200, "{\"status\":\"ok\"}"};
    if (method == "GET" && (path == "/" || path == "/index.html" || path == "/ui")) {
        Reply r;
        r.body = kNyalaUiHtml;
        r.ctype = "text/html; charset=utf-8";
        return r;
    }
    if (method == "GET" && path == "/favicon.ico") return {204, "", "image/x-icon"};
    if (method == "GET" && path == "/v1/models/local") return {200, models_json(S.img.models_dir)};
    if (method == "GET" && path == "/v1/models") {
        Reply r;
        r.body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(S.model_id) + "\",\"object\":\"model\",\"owned_by\":\"nyala\",\"modalities\":[\"text\"]}";
        const std::string imgs = image_recipes_json(S.img.models_dir);
        if (imgs.size() > 2) r.body += "," + imgs.substr(1, imgs.size() - 2);
        r.body += "]}";
        return r;
    }
    if (method == "GET" && path == "/v1/system") {
        Reply r;
        const bool running = S.img.port > 0 || S.img.external;
        std::string img_url;
        if (running) {
            const char* ext = getenv("NYALA_SD_URL");
            img_url = (ext && *ext) ? std::string(ext) : "http://127.0.0.1:" + std::to_string(S.img.port);
        }
        std::string backend, dev, active_reason;
        int ctx = 0, batch = 256;
        TextSelection sel_snap;
        AutoPlan plan_snap;
        bool ext_active = false;
        std::string ext_url, ext_model, ext_ver;
        EnterCriticalSection(&g_state_cs);
        backend = S.active_backend;
        dev = S.active_device;
        ctx = S.active_ctx;
        batch = S.active_batch;
        active_reason = S.active_reason;
        sel_snap = S.sel;
        plan_snap = S.plan;
        ext_active = S.ext.active;
        ext_url = S.ext.url;
        ext_model = S.ext.model;
        ext_ver = S.ext.version;
        LeaveCriticalSection(&g_state_cs);
        const bool fb = (backend == "llama.cpp");
        const bool spec_on = S.spec > 0 && !ext_active;
        std::string ext_field;
        if (ext_active) {
            ext_field = ",\"ollama\":{\"url\":\"" + json_escape(ext_url) + "\",\"model\":\"" + json_escape(ext_model) + "\",\"version\":\"" + json_escape(ext_ver) +
                        "\",\"note\":\"external engine owned by Ollama; context and sampling options follow the Ollama model\"}";
        }
        r.body = "{\"version\":\"" + json_escape(version()) + "\",\"text_model\":\"" + json_escape(S.model_id) + "\",\"text_backend\":\"" + backend + "\"" +
                 (fb ? ",\"fallback_reason\":\"" + json_escape(active_reason) + "\"" : "") + ext_field + ",\"device\":\"" + json_escape(dev) +
                 "\",\"context\":" + std::to_string(ctx) + ",\"threads\":" + std::to_string(S.threads) + ",\"batch\":" + std::to_string(batch) +
                 ",\"plan\":" + plan_json(plan_snap) + ",\"engine_selection\":" + text_selection_json(sel_snap) + ",\"image_selection\":" + image_selection_json(image_selection_get(S.img)) +
                 ",\"speculation\":{\"enabled\":" + std::string(spec_on ? "true" : "false") + ",\"draft_tokens\":" + std::to_string(spec_on ? S.spec : 0) +
                 ",\"kind\":\"" + std::string(spec_on ? "ngram" : "none") + "\",\"automatic\":" + std::string((S.spec_auto && !ext_active) ? "true" : "false") + ",\"min_match\":" +
                 std::to_string(spec_on ? S.spec_min_match : 0) + "}" +
                 ",\"experience\":\"" + json_escape(experience_path_of(S.img.models_dir)) +
                 "\",\"models_dir\":\"" + json_escape(S.img.models_dir) + "\",\"image\":{\"running\":" + (running ? "true" : "false") +
                 ",\"url\":\"" + json_escape(img_url) + "\",\"idle_ttl_s\":" + std::to_string(S.img.idle_ttl) + ",\"recipes\":" + image_recipes_json(S.img.models_dir) + "}}";
        return r;
    }
    if (path.rfind("/v1/jobs/", 0) == 0) {
        std::string id = path.substr(9);
        bool cancel = false;
        if (id.size() > 7 && id.substr(id.size() - 7) == "/cancel") {
            cancel = true;
            id = id.substr(0, id.size() - 7);
        }
        if (method == "POST" && cancel) {
            std::string err;
            if (!image_job_cancel(S.img, id, err)) return make_error(404, err);
            return {200, "{\"id\":\"" + json_escape(id) + "\",\"cancel_requested\":true}"};
        }
        if (method == "GET" && !cancel) {
            ImageJob job;
            std::string err;
            if (!image_job_get(S.img, id, job, err)) return make_error(404, err);
            return {200, job.raw};
        }
        return make_error(405, "use GET /v1/jobs/<id> or POST /v1/jobs/<id>/cancel");
    }
    if (path == "/v1/images/generations" || path == "/v1/images/edits") {
        if (method != "POST") return make_error(405, "use POST for " + path);
        return handle_image(S, path, body);
    }
    if (path != "/v1/completions" && path != "/v1/chat/completions") return make_error(404, "unknown endpoint: " + path);
    if (method != "POST") return make_error(405, "use POST for " + path);
    // One text request at a time: protects the built-in engine's KV cache and
    // makes engine switches safe after a failure. Health, model listing,
    // system info, UI and image routes do not take this lock.
    struct EngineLock {
        CRITICAL_SECTION& cs;
        explicit EngineLock(CRITICAL_SECTION& c) : cs(c) { EnterCriticalSection(&cs); }
        ~EngineLock() { LeaveCriticalSection(&cs); }
    };
    EngineLock eng_lock(g_engine_cs);
    if (S.ext.active) {
        const std::string body2 = set_json_model(body, S.ext.model);
        Reply r = proxy_upstream_request(fd, S.ext.port, "Ollama server", path, body2);
        if (r.status != 502 || !allow_recover || !S.ext.local_fallback) return r;
        std::string rerr;
        if (!serve_recover_ollama(S, "Ollama server is not reachable", rerr)) return r;
        if (S.ext.active) return proxy_upstream_request(fd, S.ext.port, "Ollama server", path, set_json_model(body, S.ext.model));
        // Switched to a local engine: fall through and handle the request there.
        allow_recover = false;
    }
    if (S.fb.active) {
        Reply r = proxy_upstream_request(fd, S.fb.port, "llama.cpp fallback server", path, body);
        if (r.status != 502) return r;
        if (!allow_recover) return r;
        std::string rerr;
        const bool recovered = serve_recover_text(S, "llama", "llama.cpp server is not reachable", rerr);
        if (!recovered) return r;
        if (S.fb.active) {
            Reply r2 = proxy_upstream_request(fd, S.fb.port, "llama.cpp fallback server", path, body);
            return r2;
        }
        // Switched to the built-in engine: fall through and handle the request there.
        allow_recover = false;
    }

    JVal req;
    JParser p(body);
    if (!p.parse(req) || req.type != JVal::OBJ) return make_error(400, "request body is not valid JSON");
    bool stream = false;
    if (const JVal* st = req.get("stream")) {
        if (st->type == JVal::BOOL) stream = st->b;
    }

    int max_tokens = 64;
    bool bad = false;
    SamplerCfg samp = sampler_from(&req, max_tokens, bad);

    std::vector<int> prompt_tokens;
    const bool is_chat = (path == "/v1/chat/completions");
    if (is_chat) {
        const JVal* msgs = req.get("messages");
        if (!msgs || msgs->type != JVal::ARR || msgs->arr.empty()) return make_error(400, "messages must be a non-empty array");
        std::vector<std::pair<std::string, std::string>> conv;
        for (const auto& m : msgs->arr) {
            const JVal* role = m.get("role");
            const JVal* content = m.get("content");
            if (!role || role->type != JVal::STR || !content || content->type != JVal::STR) return make_error(400, "each message needs string role and content");
            conv.emplace_back(role->s, content->s);
        }
        const std::string text = S.tok.apply_chat(conv, true);
        if (text.empty()) return make_error(400, "failed to apply the model chat template");
        prompt_tokens = S.tok.encode(text, false, true);
    } else {
        const JVal* pr = req.get("prompt");
        if (!pr) return make_error(400, "prompt is required");
        std::string prompt;
        if (pr->type == JVal::STR) {
            prompt = pr->s;
        } else if (pr->type == JVal::ARR && !pr->arr.empty() && pr->arr[0].type == JVal::STR) {
            prompt = pr->arr[0].s;
        } else {
            return make_error(400, "prompt must be a string or an array of strings");
        }
        prompt_tokens = S.tok.encode(prompt, true, true);
    }
    if (prompt_tokens.empty()) return make_error(400, "prompt produced no tokens");

    const int pt = (int) prompt_tokens.size();
    const long long created = (long long) time(nullptr);
    const unsigned long long rid = (unsigned long long) now_ms();
    std::string text, finish, err;
    int n_gen = 0;
    int cached_tokens = 0;

    if (stream) {
        // Server-sent events: one JSON chunk per token, then a finish chunk
        // and [DONE]. Headers go out before generation starts; a failure after
        // that is reported as an error chunk.
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if (!send_all(fd, hdr)) {
            Reply r;
            r.status = 204;
            r.streamed = true;
            return r;
        }
        auto chunk = [&](const std::string& piece, const char* finish_reason) {
            std::string s = "data: {\"id\":\"nyala-" + std::to_string(rid) + "\",\"object\":\"" +
                            (is_chat ? "chat.completion.chunk" : "text_completion") + "\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + json_escape(S.model_id) + "\",\"choices\":[{\"index\":0,";
            if (is_chat) {
                s += "\"delta\":{\"content\":\"" + json_escape(piece) + "\"}";
            } else {
                s += "\"text\":\"" + json_escape(piece) + "\"";
            }
            s += ",\"finish_reason\":";
            s += finish_reason ? (std::string("\"") + finish_reason + "\"") : "null";
            s += "}]}\n\n";
            send_all(fd, s);
        };
        if (is_chat) {
            // First chunk carries the assistant role, as OpenAI clients expect.
            std::string s = "data: {\"id\":\"nyala-" + std::to_string(rid) + "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                            ",\"model\":\"" + json_escape(S.model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n";
            send_all(fd, s);
        }
        bool ok = run_generate(S, prompt_tokens, max_tokens, samp, [&](const std::string& piece) { chunk(piece, nullptr); }, text, n_gen, cached_tokens, finish, err);
        if (!ok) {
            send_all(fd, "data: {\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}\n\n");
            if (allow_recover && err.find("exceeds context") == std::string::npos) {
                std::string rerr;
                serve_recover_text(S, "nyala", err, rerr);
            }
        } else {
            chunk("", finish.c_str());
        }
        send_all(fd, "data: [DONE]\n\n");
        Reply r;
        r.streamed = true;
        return r;
    }

    if (!run_generate(S, prompt_tokens, max_tokens, samp, nullptr, text, n_gen, cached_tokens, finish, err)) {
        if (err.find("exceeds context") != std::string::npos) return make_error(400, err);
        if (allow_recover) {
            std::string rerr;
            if (serve_recover_text(S, "nyala", err, rerr)) {
                if (S.fb.active) return proxy_upstream_request(fd, S.fb.port, "llama.cpp fallback server", path, body);
                // Built-in engine reloaded: retry the request once.
                if (!run_generate(S, prompt_tokens, max_tokens, samp, nullptr, text, n_gen, cached_tokens, finish, err)) {
                    return make_error(err.find("exceeds context") != std::string::npos ? 400 : 500, err);
                }
            } else {
                return make_error(500, err);
            }
        } else {
            return make_error(500, err);
        }
    }
    NYALA_LOG("[serve] %s prompt=%d cached=%d gen=%d finish=%s", is_chat ? "chat" : "completion", pt, cached_tokens, n_gen, finish.c_str());
    Reply r;
    std::string out;
    char head[256];
    snprintf(head, sizeof(head), "{\"id\":\"nyala-%llu\",\"object\":\"%s\",\"created\":%lld,\"model\":\"%s\",", rid, is_chat ? "chat.completion" : "text_completion",
             created, json_escape(S.model_id).c_str());
    out = head;
    if (is_chat) {
        out += "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) + "\"},\"finish_reason\":\"" + finish + "\"}],";
    } else {
        out += "\"choices\":[{\"index\":0,\"text\":\"" + json_escape(text) + "\",\"finish_reason\":\"" + finish + "\"}],";
    }
    char usage[384];
    snprintf(usage, sizeof(usage), "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}", pt, n_gen,
             pt + n_gen, cached_tokens);
    out += usage;
    r.body = std::move(out);
    return r;
}

static bool send_all(SOCKET fd, const std::string& data) {
    size_t off = 0;
    while (off < data.size()) {
        const int n = send(fd, data.data() + off, (int) std::min<size_t>(data.size() - off, 1 << 20), 0);
        if (n <= 0) return false;
        off += (size_t) n;
    }
    return true;
}

struct Conn {
    ServeState* S = nullptr;
    SOCKET fd = INVALID_SOCKET;
    std::string method, path, body;
};

static void send_reply(SOCKET fd, const Reply& r);

// One worker thread per connection. Text requests serialize on g_engine_cs;
// health, model listing, system info and image routes answer immediately even
// while a long text generation or image job is running.
static DWORD WINAPI conn_thread(LPVOID arg) {
    Conn* c = (Conn*) arg;
    Reply rep = handle_request(*c->S, c->fd, c->method, c->path, c->body);
    if (!rep.streamed) send_reply(c->fd, rep);
    closesocket(c->fd);
    delete c;
    return 0;
}

static void send_reply(SOCKET fd, const Reply& r) {
    std::string out = "HTTP/1.1 " + std::to_string(r.status) + " " + reason(r.status) + "\r\n";
    out += "Content-Type: " + r.ctype + "\r\n";
    out += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
    out += "Access-Control-Allow-Origin: *\r\n";
    out += "Connection: close\r\n\r\n";
    out += r.body;
    send_all(fd, out);
}

int serve_run(const ServeOptions& o) {
    ServeState S;
    std::string err;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        NYALA_LOG("error: WSAStartup failed");
        return 1;
    }
#endif
    S.opts = o;
    S.plan = o.plan;
    S.threads = o.threads;
    S.prefix_cache = o.prefix_cache;
    // Automatic execution strategy: greedy requests use n-gram speculation in
    // serve unless the user sets --spec explicitly (--spec 0 disables it).
    S.spec = o.spec_set ? std::max(0, std::min(o.spec, 32)) : 8;
    S.spec_auto = !o.spec_set;
    // Automatic suffix match is stricter (5 tokens): on fresh prose a 3-token
    // match proposed rejected drafts (0.75x decode), while 5 tokens kept prose
    // neutral (+3%) and still matched repeated code/text/numbers. Explicit
    // --spec keeps the documented 3-token default unless --spec-min-match is set.
    if (o.spec_min_match_set) S.spec_min_match = o.spec_min_match;
    else if (S.spec_auto) S.spec_min_match = 5;
    else S.spec_min_match = o.spec_min_match;
    S.img.models_dir = o.models_dir;
    S.img.sd_dir = o.sd_dir;
    S.img.idle_ttl = o.image_idle_ttl;
    S.img.attn = o.image_attn;
    S.img.image_opt = o.image_opt;
    S.img.linear_override = o.image_linear;
    S.img.cache_mode_override = o.image_cache_mode;
    S.img.cache_option_override = o.image_cache_option;
    S.img.low_vram = o.image_low_vram;
    S.img.max_vram = o.image_max_vram;
    S.img.ggml_dir = o.ggml_dir;
    S.img.device = (o.plan.device == "CPU") ? "cpu" : o.device;
    S.img.threads = o.threads;
    S.img.selection.requested = o.image_attn;
    {
        std::string id = o.model;
        for (char& c : id)
            if (c == '\\') c = '/';
        const size_t sl = id.find_last_of('/');
        S.model_id = sl == std::string::npos ? id : id.substr(sl + 1);
    }
    // Select and start the text engine: cached decision, one-time benchmark of
    // both engines, or the only compatible engine (see auto.cpp, issue #59).
    if (!serve_engine_select(S, err)) {
        NYALA_LOG("error: %s", err.c_str());
        return 1;
    }
    if (S.ext.active) {
        S.spec = 0;
        S.spec_auto = false;
    }

#ifdef _WIN32
    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) {
        NYALA_LOG("error: socket() failed");
        return 1;
    }
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*) &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((u_short) o.port);
    if (inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr) != 1) {
        NYALA_LOG("error: invalid --host address: %s", o.host.c_str());
        closesocket(srv);
        WSACleanup();
        return 1;
    }
    if (bind(srv, (sockaddr*) &addr, sizeof(addr)) != 0 || listen(srv, 8) != 0) {
        NYALA_LOG("error: cannot listen on %s:%d (port in use?)", o.host.c_str(), o.port);
        closesocket(srv);
        WSACleanup();
        return 1;
    }
    if (S.ext.active) {
        NYALA_LOG("[serve] %s on http://%s:%d  (model=%s, backend=ollama, url=%s, selection=%s)", version(), o.host.c_str(), o.port, S.model_id.c_str(), S.ext.url.c_str(), S.sel.basis.c_str());
    } else if (S.fb.active) {
        NYALA_LOG("[serve] %s on http://%s:%d  (model=%s, backend=llama.cpp, ctx=%d, selection=%s)", version(), o.host.c_str(), o.port, S.model_id.c_str(), S.fb.ctx, S.sel.basis.c_str());
    } else {
        NYALA_LOG("[serve] %s on http://%s:%d  (model=%s, device=%s, ctx=%d, fa=%d, selection=%s)", model_summary(S.model).c_str(), o.host.c_str(), o.port, S.model_id.c_str(),
                   ggml_backend_dev_name(S.env.dev), S.eng.n_ctx, (int) S.eng.flash_attn, S.sel.basis.c_str());
    }
    NYALA_LOG("[serve] UI: http://%s:%d/  (browser chat, image generation, system status)", o.host.c_str(), o.port);
    NYALA_LOG("[serve] endpoints: GET /health, /v1/models, /v1/models/local, /v1/system, /v1/jobs/{id}; POST /v1/completions, /v1/chat/completions (SSE when stream=true), /v1/images/generations, /v1/images/edits; prefix_cache=%d, spec=%d", (int) S.prefix_cache, S.spec);
    if (S.ext.active) {
        NYALA_LOG("[serve] external engine: Ollama %s at %s (model store and options are managed by Ollama)", S.ext.version.empty() ? "" : ("v" + S.ext.version).c_str(), S.ext.url.c_str());
    } else if (S.spec_auto) NYALA_LOG("[serve] greedy speculation: automatic n-gram drafter, %d draft tokens, suffix match %d (use --spec 0 to disable)", S.spec, S.spec_min_match);
    else if (S.spec > 0) NYALA_LOG("[serve] greedy speculation: n-gram drafter, %d draft tokens, suffix match %d", S.spec, S.spec_min_match);
    else NYALA_LOG("[serve] greedy speculation: off (--spec 0)");

    for (;;) {
        SOCKET c = accept(srv, nullptr, nullptr);
        if (c == INVALID_SOCKET) continue;
        DWORD timeout_ms = 120000;
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, (const char*) &timeout_ms, sizeof(timeout_ms));

        std::string data;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        while (data.size() < (64u << 20)) {
            const int n = recv(c, buf, sizeof(buf), 0);
            if (n <= 0) break;
            data.append(buf, (size_t) n);
            hdr_end = data.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                const size_t clpos = data.substr(0, hdr_end).find("Content-Length:");
                size_t need = 0;
                if (clpos != std::string::npos) {
                    need = (size_t) strtoull(data.c_str() + clpos + 15, nullptr, 10);
                }
                if (data.size() >= hdr_end + 4 + need) break;
            }
        }
        Reply rep;
        if (hdr_end == std::string::npos) {
            rep = make_error(400, "incomplete HTTP request");
        } else {
            const std::string head = data.substr(0, hdr_end);
            const size_t le = head.find("\r\n");
            const std::string line = head.substr(0, le == std::string::npos ? head.size() : le);
            const size_t sp1 = line.find(' ');
            const size_t sp2 = sp1 == std::string::npos ? std::string::npos : line.find(' ', sp1 + 1);
            const std::string method = sp1 == std::string::npos ? "" : line.substr(0, sp1);
            std::string path = sp2 == std::string::npos ? "" : line.substr(sp1 + 1, sp2 - sp1 - 1);
            if (method == "OPTIONS") {
                rep.status = 204;
            } else {
                const size_t body_start = hdr_end + 4;
                const std::string body = data.size() > body_start ? data.substr(body_start) : std::string();
                const size_t q = path.find('?');
                if (q != std::string::npos) path = path.substr(0, q);
                // Hand every non-OPTIONS request to a worker thread: the accept
                // loop never blocks on inference. Text requests are serialized
                // inside handle_request; other routes run concurrently.
                Conn* conn = new Conn{&S, c, method, path, body};
                HANDLE th = CreateThread(nullptr, 0, conn_thread, conn, 0, nullptr);
                if (th) {
                    CloseHandle(th);
                    continue;  // the thread owns c now
                }
                delete conn;
                rep = handle_request(S, c, method, path, body);
            }
        }
        if (!rep.streamed) send_reply(c, rep);
        closesocket(c);
    }
#else
    (void) o;
    NYALA_LOG("error: serve is only implemented for Windows in this build");
    return 1;
#endif
    return 0;
}

}  // namespace nyala
