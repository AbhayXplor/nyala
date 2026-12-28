// auto.cpp - automatic engine selection, persistent experience store and
// engine probes. Part of nyala (MIT).
//
// The experience store (models/.cache/nyala_experience.json) records what was
// measured for a hardware + model + plan + workload + engine-version key, so
// later runs reuse a working decision instead of benchmarking again, and
// remember failures (unsupported architecture, failed kernels) across runs.
#include "nyala.h"

#include <algorithm>
#include <cctype>
#include <ctime>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#endif

namespace nyala {
namespace {

// ---------------------------------------------------------------------------
// Tiny JSON (experience store and llama-server responses)
// ---------------------------------------------------------------------------
struct SVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double n = 0.0;
    std::string s;
    std::vector<SVal> arr;
    std::vector<std::pair<std::string, SVal>> obj;

    const SVal* get(const char* key) const {
        if (type != OBJ) return nullptr;
        for (const auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    SVal* get_mut(const char* key) {
        if (type != OBJ) return nullptr;
        for (auto& kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

struct SParser {
    const std::string& s;
    size_t i = 0;
    explicit SParser(const std::string& src) : s(src) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool parse_string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                const char e = s[i++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        if (i + 4 > s.size()) return false;
                        const unsigned cp = (unsigned) strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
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
    bool parse(SVal& v) {
        ws();
        if (i >= s.size()) return false;
        const char c = s[i];
        if (c == '{') {
            ++i;
            v.type = SVal::OBJ;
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
                SVal child;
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
            v.type = SVal::ARR;
            ws();
            if (i < s.size() && s[i] == ']') {
                ++i;
                return true;
            }
            while (true) {
                SVal child;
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
            v.type = SVal::STR;
            return parse_string(v.s);
        }
        if (s.compare(i, 4, "true") == 0) {
            i += 4;
            v.type = SVal::BOOL;
            v.b = true;
            return true;
        }
        if (s.compare(i, 5, "false") == 0) {
            i += 5;
            v.type = SVal::BOOL;
            return true;
        }
        if (s.compare(i, 4, "null") == 0) {
            i += 4;
            v.type = SVal::NUL;
            return true;
        }
        char* end = nullptr;
        const double num = strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        i = (size_t) (end - s.c_str());
        v.type = SVal::NUM;
        v.n = num;
        return true;
    }
};

static std::string jesc(const std::string& in) {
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

static void jdump(const SVal& v, std::string& out) {
    switch (v.type) {
        case SVal::NUL: out += "null"; break;
        case SVal::BOOL: out += v.b ? "true" : "false"; break;
        case SVal::NUM: {
            char b[64];
            if (v.n == (double) (long long) v.n && v.n > -1e15 && v.n < 1e15) snprintf(b, sizeof(b), "%lld", (long long) v.n);
            else snprintf(b, sizeof(b), "%.10g", v.n);
            out += b;
            break;
        }
        case SVal::STR: out += '"'; out += jesc(v.s); out += '"'; break;
        case SVal::ARR:
            out += '[';
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ',';
                jdump(v.arr[i], out);
            }
            out += ']';
            break;
        case SVal::OBJ:
            out += '{';
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ',';
                out += '"';
                out += jesc(v.obj[i].first);
                out += "\":";
                jdump(v.obj[i].second, out);
            }
            out += '}';
            break;
    }
}

static SVal jstr(const std::string& s) {
    SVal v;
    v.type = SVal::STR;
    v.s = s;
    return v;
}
static SVal jnum(double n) {
    SVal v;
    v.type = SVal::NUM;
    v.n = n;
    return v;
}
static SVal jbool(bool b) {
    SVal v;
    v.type = SVal::BOOL;
    v.b = b;
    return v;
}
static void obj_set(SVal& o, const std::string& k, const SVal& v) {
    if (o.type != SVal::OBJ) {
        o = SVal();
        o.type = SVal::OBJ;
    }
    for (auto& kv : o.obj) {
        if (kv.first == k) {
            kv.second = v;
            return;
        }
    }
    o.obj.emplace_back(k, v);
}
static std::string sv_str(const SVal& o, const char* k, const std::string& def = "") {
    const SVal* v = o.get(k);
    return v && v->type == SVal::STR ? v->s : def;
}
static double sv_num(const SVal& o, const char* k, double def = 0.0) {
    const SVal* v = o.get(k);
    return v && v->type == SVal::NUM ? v->n : def;
}
static bool sv_bool(const SVal& o, const char* k, bool def = false) {
    const SVal* v = o.get(k);
    return v && v->type == SVal::BOOL ? v->b : def;
}

// ---------------------------------------------------------------------------
// Files and fingerprints
// ---------------------------------------------------------------------------
static std::string slashes(std::string p) {
    for (char& c : p)
        if (c == '\\') c = '/';
    return p;
}
static std::string lowered(std::string s) {
    for (char& c : s) c = (char) tolower((unsigned char) c);
    return s;
}
static bool file_stat(const std::string& path, unsigned long long& size, unsigned long long& mtime) {
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &d)) return false;
    if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return false;
    size = ((unsigned long long) d.nFileSizeHigh << 32) | d.nFileSizeLow;
    ULARGE_INTEGER t;
    t.LowPart = d.ftLastWriteTime.dwLowDateTime;
    t.HighPart = d.ftLastWriteTime.dwHighDateTime;
    mtime = t.QuadPart;
    return true;
#else
    (void) path;
    (void) size;
    (void) mtime;
    return false;
#endif
}

static bool local_file_exists(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (f) {
        fclose(f);
        return true;
    }
    return false;
}

static const int kExpVersion = 1;
static const double kExpMaxAgeSec = 30.0 * 24.0 * 3600.0;

static bool read_store(const std::string& models_dir, SVal& root) {
    FILE* f = fopen(experience_path_of(models_dir).c_str(), "rb");
    if (!f) return false;
    std::string txt;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) txt.append(buf, n);
    fclose(f);
    SParser p(txt);
    if (!p.parse(root) || root.type != SVal::OBJ) {
        root = SVal();
        return false;
    }
    return true;
}

static bool write_store(const std::string& models_dir, const SVal& root) {
    const std::string path = experience_path_of(models_dir);
    std::string txt;
    jdump(root, txt);
    txt += "\n";
    const std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const size_t wr = fwrite(txt.data(), 1, txt.size(), f);
    fclose(f);
    if (wr != txt.size()) return false;
    return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}

static SVal score_json(const EngineScore& e) {
    SVal o;
    o.type = SVal::OBJ;
    obj_set(o, "ok", jbool(e.ok));
    obj_set(o, "prefill_tps", jnum(e.prefill_tps));
    obj_set(o, "decode_tps", jnum(e.decode_tps));
    obj_set(o, "score", jnum(e.score));
    obj_set(o, "error", jstr(e.error));
    obj_set(o, "updated", jnum(e.updated));
    return o;
}
static void score_from_json(const SVal* v, EngineScore& e) {
    if (!v || v->type != SVal::OBJ) return;
    e.ok = sv_bool(*v, "ok", false);
    e.prefill_tps = sv_num(*v, "prefill_tps", 0.0);
    e.decode_tps = sv_num(*v, "decode_tps", 0.0);
    e.score = sv_num(*v, "score", 0.0);
    e.error = sv_str(*v, "error");
    e.updated = sv_num(*v, "updated", 0.0);
}

static std::string score_json_str(const EngineScore& e) {
    char t[160];
    snprintf(t, sizeof(t), "{\"ok\":%s,\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"score\":%.2f,\"error\":\"", e.ok ? "true" : "false", e.prefill_tps, e.decode_tps,
             e.score);
    return std::string(t) + jesc(e.error) + "\"}";
}

// ---------------------------------------------------------------------------
// Local HTTP client (llama-server probe)
// ---------------------------------------------------------------------------
#ifdef _WIN32
static void ensure_wsa() {
    static const bool done = []() {
        WSADATA w;
        WSAStartup(MAKEWORD(2, 2), &w);
        return true;
    }();
    (void) done;
}

static SOCKET connect_local(int port, int timeout_s) {
    ensure_wsa();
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
#endif

struct HttpResult {
    int status = 0;
    std::string body;
    std::string err;
};

static std::string chunked_decode(const std::string& in) {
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

static HttpResult http_client(int port, const std::string& method, const std::string& path, const std::string& body, int timeout_s) {
    HttpResult r;
#ifdef _WIN32
    SOCKET s = connect_local(port, timeout_s);
    if (s == INVALID_SOCKET) {
        r.err = "cannot connect to 127.0.0.1:" + std::to_string(port);
        return r;
    }
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n";
    req += body;
    size_t off = 0;
    while (off < req.size()) {
        const int n = send(s, req.data() + off, (int) std::min<size_t>(req.size() - off, 1 << 20), 0);
        if (n <= 0) {
            closesocket(s);
            r.err = "send failed";
            return r;
        }
        off += (size_t) n;
    }
    std::string data;
    char buf[65536];
    for (;;) {
        const int n = recv(s, buf, sizeof(buf), 0);
        if (n <= 0) break;
        data.append(buf, (size_t) n);
    }
    closesocket(s);
    const size_t he = data.find("\r\n\r\n");
    if (he == std::string::npos) {
        r.err = "bad HTTP response";
        return r;
    }
    const std::string head = data.substr(0, he);
    const size_t sp = head.find(' ');
    r.status = sp == std::string::npos ? 0 : atoi(head.c_str() + sp + 1);
    std::string hlow = head;
    for (char& c : hlow) c = (char) tolower((unsigned char) c);
    std::string payload = data.substr(he + 4);
    if (hlow.find("transfer-encoding: chunked") != std::string::npos) payload = chunked_decode(payload);
    r.body = std::move(payload);
    return r;
#else
    (void) port;
    (void) method;
    (void) path;
    (void) body;
    (void) timeout_s;
    r.err = "not supported on this platform";
    return r;
#endif
}

#ifdef _WIN32
static int pick_free_port() {
    ensure_wsa();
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

static std::string read_tail(const std::string& path, size_t max_bytes = 400) {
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
#endif

static std::string probe_prompt_text() {
    static const char* kUnit =
        "Local inference keeps private data on the machine where it was created. A model that fits in memory can answer questions, write code, and summarize "
        "documents without a network connection. ";
    std::string t;
    for (int i = 0; i < 2; ++i) t += kUnit;
    return t;
}

static std::string quote_arg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Workload scoring and key helpers
// ---------------------------------------------------------------------------
std::string selection_workload(const std::string& requested) {
    if (requested == "long" || requested == "even" || requested == "chat") return requested;
    return "chat";
}

bool selection_workload_valid(const std::string& requested) {
    return requested.empty() || requested == "auto" || requested == "chat" || requested == "long" || requested == "even";
}

double selection_score(double prefill_tps, double decode_tps, const std::string& workload) {
    const std::string w = selection_workload(workload);
    double wp = 0.3, wt = 0.7;  // interactive chat: mostly decode
    if (w == "long") {
        wp = 0.8;
        wt = 0.2;  // long prompts: mostly prefill
    } else if (w == "even") {
        wp = 0.5;
        wt = 0.5;
    }
    if (prefill_tps <= 0.0 || decode_tps <= 0.0) return 0.0;
    const double denom = wp / prefill_tps + wt / decode_tps;
    return denom > 0.0 ? 1.0 / denom : 0.0;
}

// Switching away from the in-process built-in engine costs a subprocess start
// and extra memory, so llama.cpp must win by a clear margin (measurement noise
// on the short probe is a few percent).
double engine_switch_margin() { return 0.10; }

std::string model_fingerprint(const std::string& model_path) {
    unsigned long long sz = 0, mt = 0;
    file_stat(model_path, sz, mt);
    return lowered(slashes(model_path)) + "|" + std::to_string(sz) + "|" + std::to_string(mt);
}

std::string nyala_fingerprint() {
#ifdef _WIN32
    char buf[1024];
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof(buf));
    if (n > 0) {
        const std::string p(buf, n);
        unsigned long long sz = 0, mt = 0;
        if (file_stat(p, sz, mt)) {
            char b[512];
            snprintf(b, sizeof(b), "nyala-%s-%llu-%llu", version(), sz, mt);
            return b;
        }
    }
#endif
    return std::string("nyala-") + version();
}

std::string find_llama_server_path(const std::string& ggml_dir, const std::string& explicit_path) {
    if (!explicit_path.empty()) return local_file_exists(explicit_path) ? explicit_path : "";
    const char* env = getenv("NYALA_LLAMA_SERVER");
    if (env && *env) return local_file_exists(env) ? std::string(env) : "";
    std::string gd = slashes(ggml_dir);
    while (!gd.empty() && gd.back() == '/') gd.pop_back();
    if (gd.empty()) return "";
    const std::string cands[] = {gd + "/../llama/llama-server.exe", gd + "/llama-server.exe", gd + "/../llama/llama-server"};
    for (const auto& c : cands)
        if (local_file_exists(c)) return c;
    return "";
}

std::string llama_server_fingerprint(const std::string& exe) {
    if (exe.empty()) return "llama-absent";
    unsigned long long sz = 0, mt = 0;
    if (!file_stat(exe, sz, mt)) return "llama-absent";
    char b[512];
    snprintf(b, sizeof(b), "llama-%llu-%llu", sz, mt);
    return lowered(slashes(exe)) + "|" + b;
}

std::string path_basename(const std::string& path) {
    std::string p = slashes(path);
    const size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string plan_fingerprint(const AutoPlan& p, int batch, int threads) {
    char b[512];
    snprintf(b, sizeof(b), "%s|%s|%d|%d|%d|%d|%s|%s|%d|%d|%d", p.mode.c_str(), p.device.c_str(), (int) p.gpu, p.n_gpu_layers, p.n_cpu_moe, p.ctx, p.kv_k.c_str(),
             p.kv_v.c_str(), (int) p.fallback, batch, threads);
    return b;
}

std::string hw_fingerprint(const std::string& ggml_dir, const std::string& device, int threads) {
    GgmlEnv env;
    std::string err;
    std::string out;
    if (env_init(env, ggml_dir, device, threads, err) && env.dev) {
        size_t free_m = 0, total_m = 0;
        ggml_backend_dev_memory(env.dev, &free_m, &total_m);
        char b[256];
        snprintf(b, sizeof(b), "%s/%lluMiB/%dc", ggml_backend_dev_name(env.dev), (unsigned long long) (total_m >> 20), threads);
        out = b;
    }
    env_free(env);
    if (out.empty()) {
        char b[96];
        snprintf(b, sizeof(b), "cpu/%dc", threads);
        out = b;
    }
    return out;
}

TextSelectKey make_text_select_key(const std::string& models_dir, const std::string& model_path, const std::string& hw, const AutoPlan& plan, int batch,
                                   int threads, const std::string& workload, const std::string& ggml_dir, const std::string& llama_explicit) {
    TextSelectKey k;
    k.models_dir = models_dir;
    k.model_path = model_path;
    k.hw = hw;
    k.plan = plan_fingerprint(plan, batch, threads);
    k.workload = selection_workload(workload);
    const std::string exe = find_llama_server_path(ggml_dir, llama_explicit);
    k.version = nyala_fingerprint() + "|" + llama_server_fingerprint(exe);
    k.key = "text|v" + std::to_string(kExpVersion) + "|" + k.hw + "|" + model_fingerprint(model_path) + "|" + k.plan + "|" + k.workload + "|" + k.version;
    return k;
}

std::string experience_path_of(const std::string& models_dir) {
#ifdef _WIN32
    std::string root = slashes(models_dir);
    while (!root.empty() && root.back() == '/') root.pop_back();
    if (root.empty()) root = ".";
    CreateDirectoryA(root.c_str(), nullptr);
    const std::string cache = root + "/.cache";
    CreateDirectoryA(cache.c_str(), nullptr);
    return cache + "/nyala_experience.json";
#else
    return models_dir + "/.cache/nyala_experience.json";
#endif
}

// ---------------------------------------------------------------------------
// Text experience store
// ---------------------------------------------------------------------------
bool experience_text_load(const TextSelectKey& k, TextSelection& out) {
    SVal root;
    if (!read_store(k.models_dir, root)) return false;
    const SVal* arr = root.get("text");
    if (!arr || arr->type != SVal::ARR) return false;
    for (const auto& e : arr->arr) {
        if (e.type != SVal::OBJ) continue;
        if (sv_str(e, "key") != k.key) continue;
        const double updated = sv_num(e, "updated", 0.0);
        if (updated > 0.0 && (double) time(nullptr) - updated > kExpMaxAgeSec) return false;
        TextSelection s;
        s.engine = sv_str(e, "engine", "nyala");
        s.basis = sv_str(e, "basis", "default");
        s.source = "cache";
        s.reason = sv_str(e, "reason");
        s.workload = sv_str(e, "workload", k.workload);
        score_from_json(e.get("nyala"), s.nyala);
        score_from_json(e.get("llama"), s.llama);
        s.failed_nyala = sv_bool(e, "failed_nyala", false);
        s.failed_llama = sv_bool(e, "failed_llama", false);
        s.fail_nyala = (int) sv_num(e, "fail_nyala", 0.0);
        s.fail_llama = (int) sv_num(e, "fail_llama", 0.0);
        s.updated = updated;
        out = s;
        return true;
    }
    return false;
}

bool experience_text_save(const TextSelectKey& k, const TextSelection& sel) {
    SVal root;
    if (!read_store(k.models_dir, root) || root.type != SVal::OBJ) {
        root = SVal();
        root.type = SVal::OBJ;
    }
    obj_set(root, "version", jnum(kExpVersion));
    SVal* arr = root.get_mut("text");
    if (!arr || arr->type != SVal::ARR) {
        obj_set(root, "text", SVal());
        arr = root.get_mut("text");
        arr->type = SVal::ARR;
    }
    const double now = (double) time(nullptr);
    const double upd = sel.updated > 0.0 ? sel.updated : now;
    SVal e;
    e.type = SVal::OBJ;
    obj_set(e, "key", jstr(k.key));
    obj_set(e, "model", jstr(k.model_path));
    obj_set(e, "hw", jstr(k.hw));
    obj_set(e, "plan", jstr(k.plan));
    obj_set(e, "workload", jstr(sel.workload.empty() ? k.workload : sel.workload));
    obj_set(e, "engine", jstr(sel.engine));
    obj_set(e, "basis", jstr(sel.basis.empty() ? std::string("default") : sel.basis));
    obj_set(e, "reason", jstr(sel.reason));
    obj_set(e, "updated", jnum(upd));
    EngineScore ny = sel.nyala;
    EngineScore ll = sel.llama;
    if (ny.updated <= 0.0 && ny.ok) ny.updated = upd;
    if (ll.updated <= 0.0 && ll.ok) ll.updated = upd;
    obj_set(e, "nyala", score_json(ny));
    obj_set(e, "llama", score_json(ll));
    obj_set(e, "failed_nyala", jbool(sel.failed_nyala));
    obj_set(e, "failed_llama", jbool(sel.failed_llama));
    obj_set(e, "fail_nyala", jnum(sel.fail_nyala));
    obj_set(e, "fail_llama", jnum(sel.fail_llama));
    bool replaced = false;
    for (auto& x : arr->arr) {
        if (x.type == SVal::OBJ && sv_str(x, "key") == k.key) {
            x = e;
            replaced = true;
            break;
        }
    }
    if (!replaced) arr->arr.push_back(e);
    if (arr->arr.size() > 64) {
        std::stable_sort(arr->arr.begin(), arr->arr.end(), [](const SVal& a, const SVal& b) { return sv_num(a, "updated", 0.0) < sv_num(b, "updated", 0.0); });
        arr->arr.erase(arr->arr.begin(), arr->arr.begin() + (long) (arr->arr.size() - 64));
    }
    return write_store(k.models_dir, root);
}

std::string text_selection_json(const TextSelection& s) {
    std::string out = "{\"engine\":\"" + jesc(s.engine) + "\",\"source\":\"" + jesc(s.source) + "\",\"basis\":\"" + jesc(s.basis) + "\",\"workload\":\"" +
                      jesc(s.workload) + "\",\"reason\":\"" + jesc(s.reason) + "\"";
    char b[64];
    snprintf(b, sizeof(b), ",\"updated\":%lld", (long long) s.updated);
    out += b;
    out += ",\"nyala\":" + score_json_str(s.nyala) + ",\"llama\":" + score_json_str(s.llama);
    out += std::string(",\"failed_nyala\":") + (s.failed_nyala ? "true" : "false") + ",\"failed_llama\":" + (s.failed_llama ? "true" : "false");
    out += ",\"fail_nyala\":" + std::to_string(s.fail_nyala) + ",\"fail_llama\":" + std::to_string(s.fail_llama) + "}";
    return out;
}

// ---------------------------------------------------------------------------
// Engine probes
// ---------------------------------------------------------------------------
std::string llama_server_command(const LlamaLaunch& l) {
    std::string cmd = quote_arg(l.exe) + " -m " + quote_arg(l.model) + " --host 127.0.0.1 --port " + std::to_string(l.port) + " -c " + std::to_string(l.ctx) +
                      " -t " + std::to_string(l.threads) + " -ngl " + std::to_string(l.ngl);
    if (l.ncmoe > 0) cmd += " -ncmoe " + std::to_string(l.ncmoe);
    if (!l.kv_k.empty()) cmd += " -ctk " + l.kv_k;
    if (!l.kv_v.empty()) cmd += " -ctv " + l.kv_v;
    cmd += std::string(" -fa ") + (l.flash_attn ? "on" : "off");
    cmd += " -b " + std::to_string(l.batch) + " -np 1 --no-webui -a " + quote_arg(l.model_id);
    return cmd;
}

TextProbeResult probe_nyala_loaded(Engine& E, Tokenizer& tok, int gen_tokens) {
    TextProbeResult r;
    std::vector<int> ids = tok.encode(probe_prompt_text(), true, true);
    if (ids.empty()) {
        r.error = "probe prompt produced no tokens";
        return r;
    }
    int max_prompt = std::min(128, E.n_ctx - gen_tokens - 8);
    if (max_prompt < 8) {
        max_prompt = std::min((int) ids.size(), std::max(4, E.n_ctx / 2));
        gen_tokens = std::max(1, std::min(gen_tokens, E.n_ctx - max_prompt - 3));
    }
    if (max_prompt <= 0) {
        r.error = "context too small for the engine probe";
        return r;
    }
    if ((int) ids.size() > max_prompt) ids.resize((size_t) max_prompt);
    if (gen_tokens > 16) gen_tokens = 16;
    std::string err;
    std::vector<float> logits;
    E.reset();
    E.n_past = 0;
    if (ids.size() >= 2) {
        if (!E.eval({ids[0], ids[1]}, logits, err)) {
            r.error = "warm-up: " + err;
            E.reset();
            E.n_past = 0;
            return r;
        }
    }
    // Full-prompt warm-up (builds the prefill graph and warms the clocks), then
    // time a fresh full prefill on the same token sequence.
    for (int pass = 0; pass < 2; ++pass) {
        E.reset();
        E.n_past = 0;
        const double tp = now_ms();
        for (int i = 0; i < (int) ids.size(); i += E.n_batch) {
            const int n = std::min(E.n_batch, (int) ids.size() - i);
            std::vector<int> chunk(ids.begin() + i, ids.begin() + i + n);
            if (!E.eval(chunk, logits, err)) {
                r.error = "prefill: " + err;
                E.reset();
                E.n_past = 0;
                return r;
            }
        }
        if (pass == 1) r.ms = now_ms() - tp;  // timed prefill (stored temporarily)
    }
    const double pp_ms = r.ms;
    if (logits.empty()) {
        r.error = "prefill returned no logits";
        E.reset();
        E.n_past = 0;
        return r;
    }
    int next = argmax_logits(logits.data(), (int) logits.size());
    // One untimed decode step builds/captures the decode graph (same as bench).
    int greedy_tok = -1;
    if (E.n_past + gen_tokens + 1 < E.n_ctx) {
        if (!E.eval({next}, logits, err, true, &greedy_tok)) {
            r.error = "decode warm-up: " + err;
            E.reset();
            E.n_past = 0;
            return r;
        }
        if (greedy_tok >= 0) next = greedy_tok;
    }
    int steps = 0;
    const double td0 = now_ms();
    for (int k = 0; k < gen_tokens; ++k) {
        if (E.n_past + 1 >= E.n_ctx) break;
        greedy_tok = -1;
        if (!E.eval({next}, logits, err, true, &greedy_tok)) {
            r.error = "decode: " + err;
            break;
        }
        next = greedy_tok >= 0 ? greedy_tok : 0;
        steps++;
    }
    const double dec_ms = now_ms() - td0;
    E.reset();
    E.n_past = 0;
    r.prompt_tokens = (int) ids.size();
    r.gen_tokens = steps;
    r.ms = pp_ms + dec_ms;
    if (!r.error.empty() || steps <= 0 || pp_ms <= 0.0 || dec_ms <= 0.0) {
        if (r.error.empty()) r.error = "probe produced no tokens";
        return r;
    }
    r.prefill_tps = r.prompt_tokens * 1000.0 / pp_ms;
    r.decode_tps = steps * 1000.0 / dec_ms;
    r.ok = true;
    return r;
}

TextProbeResult probe_nyala_text(const TextProbeOptions& o, int gen_tokens) {
    TextProbeResult r;
    GgmlEnv env;
    std::string err;
    if (!env_init(env, o.ggml_dir, o.device, o.threads, err)) {
        r.error = err;
        return r;
    }
    Model m;
    m.n_gpu_layers = o.n_gpu_layers;
    m.n_cpu_moe = o.n_cpu_moe;
    if (!model_load(m, env, o.model, err)) {
        r.error = err;
        env_free(env);
        return r;
    }
    Tokenizer tok;
    if (!tok.load(o.model, err)) {
        r.error = err;
        model_free(m);
        env_free(env);
        return r;
    }
    Engine eng;
    eng.n_batch = o.batch > 0 ? o.batch : 256;
    eng.flash_attn = o.flash_attn;
    eng.op_offload = o.op_offload;
    eng.kv_type_k = o.kv_type_k;
    eng.kv_type_v = o.kv_type_v;
    eng.kv_rot = o.kv_rot;
    const int ctx = o.ctx > 0 ? o.ctx : model_auto_ctx(m, env, o.kv_type_k, o.kv_type_v);
    if (!eng.init(m, env, ctx, err) || !eng.autotune(err)) {
        r.error = err;
        eng.free();
        tok.free();
        model_free(m);
        env_free(env);
        return r;
    }
    TextProbeResult p = probe_nyala_loaded(eng, tok, gen_tokens);
    p.load_ok = true;
    eng.free();
    tok.free();
    model_free(m);
    env_free(env);
    return p;
}

TextProbeResult probe_llama_server(int port, int gen_tokens) {
    TextProbeResult r;
    HttpResult w = http_client(port, "POST", "/v1/completions", "{\"prompt\":\"Hello\",\"max_tokens\":1,\"temperature\":0}", 30);
    if (w.status != 200) {
        r.error = "warm-up request failed (HTTP " + std::to_string(w.status) + ")" + (w.err.empty() ? "" : ": " + w.err);
        return r;
    }
    std::string body = "{\"prompt\":\"" + jesc(probe_prompt_text()) + "\",\"max_tokens\":" + std::to_string(gen_tokens) +
                       ",\"temperature\":0,\"cache_prompt\":false}";
    const double t0 = now_ms();
    HttpResult h = http_client(port, "POST", "/v1/completions", body, 90);
    const double wall = now_ms() - t0;
    if (h.status != 200) {
        r.error = "completion request failed (HTTP " + std::to_string(h.status) + ")" + (h.err.empty() ? "" : ": " + h.err);
        return r;
    }
    SVal j;
    SParser jp(h.body);
    if (!jp.parse(j) || j.type != SVal::OBJ) {
        r.error = "invalid JSON from llama-server";
        return r;
    }
    const SVal* t = j.get("timings");
    double pp = 0.0, tg = 0.0;
    int pn = 0, gn = 0;
    if (t && t->type == SVal::OBJ) {
        pp = sv_num(*t, "prompt_per_second", 0.0);
        tg = sv_num(*t, "predicted_per_second", 0.0);
        pn = (int) sv_num(*t, "prompt_n", 0.0);
        gn = (int) sv_num(*t, "predicted_n", 0.0);
    }
    if (pp <= 0.0 || tg <= 0.0) {
        r.error = "llama-server response has no timings";
        return r;
    }
    r.prefill_tps = pp;
    r.decode_tps = tg;
    r.prompt_tokens = pn;
    r.gen_tokens = gn;
    r.ms = wall;
    r.ok = true;
    return r;
}

TextProbeResult probe_llama_text(const LlamaLaunch& base, int gen_tokens) {
    TextProbeResult r;
#ifdef _WIN32
    LlamaLaunch l = base;
    if (l.port <= 0) l.port = pick_free_port();
    if (l.port <= 0) {
        r.error = "cannot find a free local port for llama-server";
        return r;
    }
    const std::string cmd = llama_server_command(l);
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE logf = CreateFileA(l.log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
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
    const BOOL ok = CreateProcessA(l.exe.c_str(), cmdbuf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (logf != INVALID_HANDLE_VALUE) CloseHandle(logf);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        r.error = "cannot start llama-server.exe (error " + std::to_string(GetLastError()) + ")";
        return r;
    }
    CloseHandle(pi.hThread);
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li))) AssignProcessToJobObject(job, pi.hProcess);
    }
    auto stop = [&]() {
        TerminateProcess(pi.hProcess, 0);
        WaitForSingleObject(pi.hProcess, 3000);
        CloseHandle(pi.hProcess);
        if (job) {
            CloseHandle(job);
            job = nullptr;
        }
    };
    bool ready = false;
    bool exited = false;
    const double t0 = now_ms();
    while (now_ms() - t0 < 120000.0) {
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            exited = true;
            break;
        }
        HttpResult h = http_client(l.port, "GET", "/health", "", 2);
        if (h.status == 200) {
            ready = true;
            break;
        }
        Sleep(100);
    }
    if (!ready) {
        const std::string log = read_tail(l.log_path);
        stop();
        r.error = exited ? "llama-server exited during startup" : "llama-server did not become ready in 120 s";
        if (!log.empty()) r.error += ": " + log;
        return r;
    }
    TextProbeResult p = probe_llama_server(l.port, gen_tokens);
    p.load_ok = true;
    stop();
    return p;
#else
    (void) base;
    (void) gen_tokens;
    r.error = "not supported on this platform";
    return r;
#endif
}

}  // namespace nyala
