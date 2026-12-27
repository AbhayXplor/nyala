// serve.cpp - minimal HTTP server with OpenAI-style endpoints for nyala.
// Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions.
// One request is handled at a time. Completions support "stream": true via SSE.
#include "nyala.h"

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
    bool prefix_cache = true;
    int spec = 0;  // greedy n-gram speculation: max draft tokens (0 = off)
    int spec_min_match = 3;
    // Single-entry prefix cache: exact token sequence whose KV rows are valid.
    bool kv_valid = false;
    std::vector<int> kv_tokens;
    ImageManager img;  // managed sd-server subprocess (lazy start)
};

struct Reply {
    int status = 200;
    std::string body;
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

static Reply handle_request(ServeState& S, SOCKET fd, const std::string& method, const std::string& path, const std::string& body) {
    if (method == "GET" && path == "/health") return {200, "{\"status\":\"ok\"}"};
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
        r.body = "{\"version\":\"" + json_escape(version()) + "\",\"text_model\":\"" + json_escape(S.model_id) + "\",\"device\":\"" + json_escape(ggml_backend_dev_name(S.env.dev)) +
                 "\",\"context\":" + std::to_string(S.eng.n_ctx) + ",\"models_dir\":\"" + json_escape(S.img.models_dir) + "\",\"image\":{\"running\":" + (running ? "true" : "false") +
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
    // One Engine and one KV cache: text requests run one at a time. Health,
    // model listing, system info and image routes do not take this lock.
    struct EngineLock {
        CRITICAL_SECTION& cs;
        explicit EngineLock(CRITICAL_SECTION& c) : cs(c) { EnterCriticalSection(&cs); }
        ~EngineLock() { LeaveCriticalSection(&cs); }
    };
    EngineLock eng_lock(g_engine_cs);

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
        if (!send_all(fd, hdr)) return {204, "", true};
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
        } else {
            chunk("", finish.c_str());
        }
        send_all(fd, "data: [DONE]\n\n");
        return {200, "", true};
    }

    if (!run_generate(S, prompt_tokens, max_tokens, samp, nullptr, text, n_gen, cached_tokens, finish, err)) {
        return make_error(500, err);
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
    out += "Content-Type: application/json\r\n";
    out += "Content-Length: " + std::to_string(r.body.size()) + "\r\n";
    out += "Access-Control-Allow-Origin: *\r\n";
    out += "Connection: close\r\n\r\n";
    out += r.body;
    send_all(fd, out);
}

int serve_run(const ServeOptions& o) {
    ServeState S;
    std::string err;
    if (!env_init(S.env, o.ggml_dir, o.device, o.threads, err)) {
        NYALA_LOG("error: %s", err.c_str());
        return 1;
    }
    S.model.n_gpu_layers = o.n_gpu_layers;
    S.model.n_cpu_moe = o.n_cpu_moe;
    if (!model_load(S.model, S.env, o.model, err)) {
        NYALA_LOG("error: %s", err.c_str());
        env_free(S.env);
        return 1;
    }
    if (!S.tok.load(o.model, err)) {
        NYALA_LOG("error: %s", err.c_str());
        model_free(S.model);
        env_free(S.env);
        return 1;
    }
    S.eng.n_batch = o.batch > 0 ? o.batch : 256;
    S.eng.flash_attn = o.flash_attn;
    S.eng.op_offload = o.op_offload;
    S.eng.kv_type_k = o.kv_type_k;
    S.eng.kv_type_v = o.kv_type_v;
    S.eng.kv_rot = o.kv_rot;
    S.prefix_cache = o.prefix_cache;
    S.spec = o.spec;
    S.spec_min_match = o.spec_min_match;
    S.img.models_dir = o.models_dir;
    S.img.sd_dir = o.sd_dir;
    S.img.idle_ttl = o.image_idle_ttl;
    S.img.attn = o.image_attn;
    const int ctx = o.ctx > 0 ? o.ctx : model_auto_ctx(S.model, S.env, o.kv_type_k, o.kv_type_v);
    if (!S.eng.init(S.model, S.env, ctx, err) || !S.eng.autotune(err)) {
        NYALA_LOG("error: %s", err.c_str());
        S.tok.free();
        model_free(S.model);
        env_free(S.env);
        return 1;
    }
    {
        std::string id = o.model;
        for (char& c : id)
            if (c == '\\') c = '/';
        const size_t sl = id.find_last_of('/');
        S.model_id = sl == std::string::npos ? id : id.substr(sl + 1);
    }

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        NYALA_LOG("error: WSAStartup failed");
        return 1;
    }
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
    NYALA_LOG("[serve] %s on http://%s:%d  (model=%s, device=%s, ctx=%d, fa=%d)", model_summary(S.model).c_str(), o.host.c_str(), o.port, S.model_id.c_str(),
               ggml_backend_dev_name(S.env.dev), S.eng.n_ctx, (int) S.eng.flash_attn);
    NYALA_LOG("[serve] endpoints: GET /health, /v1/models, /v1/system, /v1/jobs/{id}; POST /v1/completions, /v1/chat/completions (SSE when stream=true), /v1/images/generations, /v1/images/edits; prefix_cache=%d, spec=%d", (int) S.prefix_cache, S.spec);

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
