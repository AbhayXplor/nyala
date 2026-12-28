// image.cpp - image generation and editing through stable-diffusion.cpp server.
//
// stable-diffusion.cpp (MIT, https://github.com/leejet/stable-diffusion.cpp) is
// reused as a managed local subprocess (sd-server.exe). Nyala owns the model
// store, recipes, unified HTTP endpoints (/v1/images/*, /v1/jobs/*), job
// polling and CLI (nyala pull / models / image). No sd.cpp code is linked.
#include "nyala.h"

#include <algorithm>
#include <cctype>
#include <ctime>
#include <map>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#include <shlwapi.h>
#endif

namespace nyala {

// ---------------------------------------------------------------------------
// Built-in image recipes (Apache-2.0 weights; attribution in docs/ATTRIBUTION.md)
// ---------------------------------------------------------------------------
struct RecipeFile {
    const char* rel;    // path under models/sd (also the sd.cpp file id)
    const char* url;
    unsigned long long bytes;
};
struct Recipe {
    const char* id;            // also the sd.cpp recipe id
    const char* name;
    int steps;
    float cfg;
    const char* sample_method;
    const char* scheduler;
    int width;
    int height;
    std::vector<RecipeFile> files;
};

static const std::vector<Recipe>& recipes() {
    static const std::vector<Recipe> r = {
        {"flux2-klein-4b",
         "FLUX.2 klein 4B",
         4,
         1.0f,
         "euler",
         "",
         1024,
         1024,
         {
             {"diffusion_models/flux-2-klein-4b-Q4_0.gguf", "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_0.gguf", 2460378560ull},
             {"text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120ull},
             {"vae/flux2-vae.safetensors", "https://huggingface.co/Comfy-Org/flux2-klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors", 336211292ull},
         }},
        {"z-image-turbo",
         "Z-Image Turbo",
         9,
         1.0f,
         "euler",
         "",
         1024,
         1024,
         {
             {"diffusion_models/z_image_turbo-Q4_K.gguf", "https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K.gguf", 3864250304ull},
             {"text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 2497281120ull},
             {"vae/ae.safetensors", "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors", 335304388ull},
         }},
    };
    return r;
}

static const Recipe* find_recipe(const std::string& id) {
    for (const auto& r : recipes())
        if (id == r.id) return &r;
    return nullptr;
}

static std::string slashify(std::string p) {
    for (char& c : p)
        if (c == '\\') c = '/';
    return p;
}

static std::string sd_root(const std::string& models_dir) { return slashify(models_dir) + "/sd"; }

static bool file_size(const std::string& path, unsigned long long& size) {
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &d)) return false;
    if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) return false;
    size = ((unsigned long long) d.nFileSizeHigh << 32) | d.nFileSizeLow;
    return true;
}

static bool recipe_available(const Recipe& r, const std::string& models_dir, int* present = nullptr, int* total = nullptr) {
    int p = 0;
    for (const auto& f : r.files) {
        unsigned long long sz = 0;
        const std::string path = sd_root(models_dir) + "/" + f.rel;
        if (file_size(path, sz) && (f.bytes == 0 || sz == f.bytes)) p++;
    }
    if (present) *present = p;
    if (total) *total = (int) r.files.size();
    return p == (int) r.files.size();
}

static std::string jq_escape(const std::string& in) {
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

std::string image_recipes_json(const std::string& models_dir) {
    std::string out = "[";
    bool first = true;
    for (const auto& r : recipes()) {
        if (!recipe_available(r, models_dir)) continue;
        if (!first) out += ",";
        first = false;
        char buf[512];
        snprintf(buf, sizeof(buf),
                 "{\"id\":\"%s\",\"object\":\"model\",\"owned_by\":\"nyala\",\"modalities\":[\"text\",\"image\"],\"kind\":\"image\",\"name\":\"%s\","
                 "\"default_steps\":%d,\"default_size\":\"%dx%d\"}",
                 r.id, jq_escape(r.name).c_str(), r.steps, r.width, r.height);
        out += buf;
    }
    out += "]";
    return out;
}

bool image_recipe_known(const std::string& id) { return find_recipe(id) != nullptr; }

// ---------------------------------------------------------------------------
// Base64
// ---------------------------------------------------------------------------
std::string base64_encode(const std::string& data) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((data.size() + 2) / 3 * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        const unsigned v = ((unsigned char) data[i] << 16) | ((unsigned char) data[i + 1] << 8) | (unsigned char) data[i + 2];
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += tbl[v & 63];
        i += 3;
    }
    if (i + 1 == data.size()) {
        const unsigned v = (unsigned char) data[i] << 16;
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == data.size()) {
        const unsigned v = ((unsigned char) data[i] << 16) | ((unsigned char) data[i + 1] << 8);
        out += tbl[(v >> 18) & 63];
        out += tbl[(v >> 12) & 63];
        out += tbl[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

static int b64_val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool base64_decode(const std::string& text, std::string& out) {
    out.clear();
    out.reserve(text.size() / 4 * 3);
    int vals[4];
    int n = 0;
    for (char c : text) {
        if (c == '=' || isspace((unsigned char) c)) continue;
        const int v = b64_val(c);
        if (v < 0) return false;
        vals[n++] = v;
        if (n == 4) {
            out += (char) ((vals[0] << 2) | (vals[1] >> 4));
            out += (char) (((vals[1] & 15) << 4) | (vals[2] >> 2));
            out += (char) (((vals[2] & 3) << 6) | vals[3]);
            n = 0;
        }
    }
    if (n == 2) {
        out += (char) ((vals[0] << 2) | (vals[1] >> 4));
    } else if (n == 3) {
        out += (char) ((vals[0] << 2) | (vals[1] >> 4));
        out += (char) (((vals[1] & 15) << 4) | (vals[2] >> 2));
        } else if (n == 1) {
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Execution options: sd-server --linear-type and step-cache modes.
// ---------------------------------------------------------------------------
struct OptSpec {
    const char* name;
    const char* linear;        // "" or "i8"
    const char* cache_mode;    // "" or sd-server cache mode
    const char* cache_option;  // sd-server cache option string
};

static std::vector<OptSpec> all_image_opt_specs() {
    return {
        {"linear_i8", "i8", "", ""},
        {"spectrum", "", "spectrum", "warmup=2"},
        {"dbcache", "", "dbcache", "threshold=0.15,warmup=2"},
        {"dbcache_fast", "", "dbcache", "threshold=0.5,warmup=1"},
        {"linear_i8+spectrum", "i8", "spectrum", "warmup=2"},
        {"linear_i8+dbcache", "i8", "dbcache", "threshold=0.15,warmup=2"},
        {"linear_i8+dbcache_fast", "i8", "dbcache", "threshold=0.5,warmup=1"},
    };
}

std::string image_opt_specs_help() {
    std::string out;
    for (const auto& sp : all_image_opt_specs()) {
        if (!out.empty()) out += ", ";
        out += sp.name;
    }
    return out;
}

static bool opt_is_baseline(const ImageOptScore& s) { return s.linear.empty() && s.cache_mode.empty(); }

static const ImageOptScore* pick_image_opt(const std::vector<ImageOptScore>& opts, const std::vector<std::string>& failed, double gate) {
    const ImageOptScore* best = nullptr;
    for (const auto& sc : opts) {
        if (!sc.ok) continue;
        if (std::find(failed.begin(), failed.end(), sc.name) != failed.end()) continue;
        if (!opt_is_baseline(sc) && sc.diff > gate) continue;
        if (!best || sc.ms < best->ms) best = &sc;
    }
    return best;
}

#ifdef _WIN32
// Built-in PNG decode through Windows WIC (no vendored decoder). Used only by
// tune to measure the pixel difference of an execution option vs the baseline.
struct RgbImage {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
};

static bool decode_image_rgba(const std::string& bytes, RgbImage& out, std::string& err) {
    static const bool com_init = []() {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        return true;
    }();
    (void) com_init;
    if (bytes.empty()) {
        err = "empty image data";
        return false;
    }
    IWICImagingFactory* fac = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac));
    if (FAILED(hr) || !fac) {
        err = "WIC factory unavailable";
        return false;
    }
    IWICBitmapDecoder* dec = nullptr;
    IStream* stm = SHCreateMemStream((const BYTE*) bytes.data(), (UINT) bytes.size());
    hr = stm ? fac->CreateDecoderFromStream(stm, nullptr, WICDecodeMetadataCacheOnDemand, &dec) : E_FAIL;
    if (FAILED(hr) || !dec) {
        err = "cannot decode PNG";
        if (stm) stm->Release();
        fac->Release();
        return false;
    }
    IWICBitmapFrameDecode* fr = nullptr;
    hr = dec->GetFrame(0, &fr);
    UINT w = 0, h = 0;
    if (SUCCEEDED(hr) && fr) hr = fr->GetSize(&w, &h);
    IWICFormatConverter* conv = nullptr;
    if (SUCCEEDED(hr)) hr = fac->CreateFormatConverter(&conv);
    if (SUCCEEDED(hr) && conv)
        hr = conv->Initialize(fr, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    RgbImage img;
    if (SUCCEEDED(hr) && w > 0 && h > 0) {
        img.w = (int) w;
        img.h = (int) h;
        img.rgba.resize((size_t) w * h * 4);
        hr = conv->CopyPixels(nullptr, w * 4, (UINT) img.rgba.size(), img.rgba.data());
    } else {
        hr = E_FAIL;
    }
    if (conv) conv->Release();
    if (fr) fr->Release();
    dec->Release();
    stm->Release();
    fac->Release();
    if (FAILED(hr)) {
        err = "PNG decode failed";
        return false;
    }
    out = std::move(img);
    return true;
}

// Mean absolute RGB difference (0..255). Returns -1 when sizes differ.
static double mean_abs_diff_rgb(const RgbImage& a, const RgbImage& b) {
    if (a.w <= 0 || a.h <= 0 || a.w != b.w || a.h != b.h) return -1.0;
    const size_t n = (size_t) a.w * (size_t) a.h;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* pa = &a.rgba[i * 4];
        const uint8_t* pb = &b.rgba[i * 4];
        sum += std::abs((int) pa[0] - (int) pb[0]) + std::abs((int) pa[1] - (int) pb[1]) + std::abs((int) pa[2] - (int) pb[2]);
    }
    return sum / (double) (n * 3);
}
#endif



// ---------------------------------------------------------------------------
// Small HTTP/1.1 client (localhost only; one request per connection)
// ---------------------------------------------------------------------------
struct HttpResp {
    int status = 0;
    std::string body;
    std::string err;
};

static std::string http_base(const ImageManager& m) {
    const char* url = getenv("NYALA_SD_URL");
    if (url && *url) return url;
    return "http://127.0.0.1:" + std::to_string(m.port);
}

static std::string decode_chunked(const std::string& in) {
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

static HttpResp http_call(const std::string& base, const std::string& method, const std::string& path, const std::string& body, const std::string& ctype,
                          int timeout_s = 60) {
    HttpResp r;
    std::string b = base;
    if (b.rfind("http://", 0) == 0) b = b.substr(7);
    std::string host = "127.0.0.1";
    int port = 80;
    const size_t colon = b.rfind(':');
    if (colon != std::string::npos) {
        host = b.substr(0, colon);
        port = atoi(b.c_str() + colon + 1);
    } else {
        host = b;
    }
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* ai = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &ai) != 0 || !ai) {
        r.err = "cannot resolve " + host;
        return r;
    }
    SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (s == INVALID_SOCKET) {
        freeaddrinfo(ai);
        r.err = "socket() failed";
        return r;
    }
    DWORD tv = (DWORD) timeout_s * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char*) &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char*) &tv, sizeof(tv));
    if (connect(s, ai->ai_addr, (int) ai->ai_addrlen) != 0) {
        freeaddrinfo(ai);
        closesocket(s);
        r.err = "cannot connect to " + base;
        return r;
    }
    freeaddrinfo(ai);
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) + "\r\n";
    if (!body.empty() || method == "POST") {
        if (!ctype.empty()) req += "Content-Type: " + ctype + "\r\n";
        req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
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
    if (hlow.find("transfer-encoding: chunked") != std::string::npos) payload = decode_chunked(payload);
    r.body = std::move(payload);
    return r;
}

// Minimal JSON string field lookup (sd.cpp server responses have a fixed shape).
static bool jget_str(const std::string& s, size_t from, const char* key, std::string& out, size_t& val_end) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = s.find(pat, from);
    while (p != std::string::npos) {
        size_t i = p + pat.size();
        while (i < s.size() && isspace((unsigned char) s[i])) i++;
        if (i < s.size() && s[i] == ':') {
            i++;
            while (i < s.size() && isspace((unsigned char) s[i])) i++;
            if (i < s.size() && s[i] == '"') {
                i++;
                std::string v;
                while (i < s.size()) {
                    const char c = s[i++];
                    if (c == '"') {
                        out = v;
                        val_end = i;
                        return true;
                    }
                    if (c == '\\' && i < s.size()) {
                        const char e = s[i++];
                        if (e == 'n') v += '\n';
                        else if (e == 't') v += '\t';
                        else if (e == 'r') v += '\r';
                        else if (e == 'u' && i + 4 <= s.size()) {
                            i += 4;
                            v += '?';
                        } else v += e;
                    } else {
                        v += c;
                    }
                }
                return false;
            }
            return false;
        }
        p = s.find(pat, p + 1);
    }
    return false;
}

static long long jget_num(const std::string& s, const char* key, long long def) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = s.find(pat);
    if (p == std::string::npos) return def;
    size_t i = p + pat.size();
    while (i < s.size() && (isspace((unsigned char) s[i]) || s[i] == ':')) i++;
    if (i >= s.size() || (!isdigit((unsigned char) s[i]) && s[i] != '-')) return def;
    return strtoll(s.c_str() + i, nullptr, 10);
}

static void parse_job(const std::string& raw, ImageJob& job) {
    job.raw = raw;
    job.images_b64.clear();
    job.error.clear();
    job.status.clear();
    std::string v;
    size_t e = 0;
    if (jget_str(raw, 0, "id", v, e)) job.id = v;
    if (jget_str(raw, 0, "status", v, e)) job.status = v;
    if (jget_str(raw, 0, "output_format", v, e)) job.output_format = v;
    else job.output_format = "png";
    size_t pos = 0;
    while (true) {
        const size_t np = raw.find("\"b64_json\"", pos);
        if (np == std::string::npos) break;
        if (!jget_str(raw, np, "b64_json", v, e)) break;
        job.images_b64.push_back(v);
        pos = e;
    }
    const size_t ep = raw.find("\"error\"");
    if (ep != std::string::npos && raw.compare(ep, 13, "\"error\":null") != 0) {
        if (jget_str(raw, ep, "message", v, e)) job.error = v;
        else if (jget_str(raw, ep, "code", v, e)) job.error = v;
    }
    const long long started = jget_num(raw, "started", -1);
    const long long completed = jget_num(raw, "completed", -1);
    const long long created = jget_num(raw, "created", -1);
    if (started > 0 && completed > 0) {
        job.elapsed_ms = (double) (completed - started);
        job.queue_ms = created > 0 ? (double) (started - created) : 0.0;
    }
}

// ---------------------------------------------------------------------------
// Automatic attention kernel / tiling selection (experience store, issue #60)
// ---------------------------------------------------------------------------
static bool is_auto_attn(const std::string& a) { return a.empty() || a == "auto"; }

std::vector<std::string> runtime_image_attn_order() { return {"sage2++", "flash", "sage", "sage2", "auto"}; }

std::vector<std::string> default_image_attn_candidates() {
    // Probed by `nyala tune --tune-image`. sage3 is included on purpose: on
    // older GPUs it fails and the failure is remembered so auto never retries it.
    return {"sage2++", "flash", "sage", "sage2", "sol", "spark", "sage3", "auto"};
}

static CRITICAL_SECTION& img_sel_cs() {
    static CRITICAL_SECTION cs;
    static const bool init = []() {
        InitializeCriticalSection(&cs);
        return true;
    }();
    (void) init;
    return cs;
}

ImageSelection image_selection_get(ImageManager& m) {
    EnterCriticalSection(&img_sel_cs());
    ImageSelection s = m.selection;
    LeaveCriticalSection(&img_sel_cs());
    return s;
}

static void set_image_selection(ImageManager& m, const ImageSelection& s) {
    EnterCriticalSection(&img_sel_cs());
    m.selection = s;
    LeaveCriticalSection(&img_sel_cs());
}

static std::string image_hw(ImageManager& m) {
    if (m.hw.empty()) {
        const int th = m.threads > 0 ? m.threads : 6;
        m.hw = hw_fingerprint(m.ggml_dir, m.device, th);
    }
    return m.hw;
}

static bool attn_failed(const std::vector<std::string>& failed, const std::string& kernel) {
    for (const auto& f : failed)
        if (f == kernel) return true;
    return false;
}

static void resolve_image_opt(ImageManager& m, const std::string& recipe, ImageSelection& s);

static void image_note_failed_attn(ImageManager& m, const std::string& recipe, const std::string& kernel, const std::string& why) {
    if (is_auto_attn(kernel) || kernel.empty()) return;
    if (!attn_failed(m.exp.failed_attn, kernel)) m.exp.failed_attn.push_back(kernel);
    ImageSelection s = image_selection_get(m);
    if (!attn_failed(s.failed_attn, kernel)) s.failed_attn.push_back(kernel);
    s.active = "auto";
    s.source = "fallback";
    s.reason = "attention kernel '" + kernel + "' failed; using backend default (" + why.substr(0, 120) + ")";
    set_image_selection(m, s);
    m.selection = s;
    if (!m.exp_key.empty()) {
        m.exp.found = true;
        m.exp.recipe = recipe;
        m.exp.hw = m.hw;
        experience_image_save(m.models_dir, m.exp_key, recipe, m.hw, m.exp);
    }
}

static void image_note_tiling_learned(ImageManager& m, const std::string& recipe, long long px) {
    if (px <= 0) return;
    const double threshold = (double) (px - 1);
    if (!m.exp.tiling_learned || threshold < m.exp.tiling_over_px) {
        m.exp.tiling_over_px = threshold;
        m.exp.tiling_learned = true;
        NYALA_LOG("[image] learned VAE tiling threshold for %s: images above %lld px auto-tile (failed without tiling at %lld px)", recipe.c_str(), px - 1, px);
    }
    ImageSelection s = image_selection_get(m);
    s.tiling_over_px = m.exp.tiling_over_px;
    s.tiling_learned = true;
    set_image_selection(m, s);
    m.selection = s;
    if (!m.exp_key.empty()) {
        m.exp.found = true;
        m.exp.recipe = recipe;
        m.exp.hw = m.hw;
        experience_image_save(m.models_dir, m.exp_key, recipe, m.hw, m.exp);
    }
}

static void image_note_low_vram_learned(ImageManager& m, const std::string& recipe, const std::string& why) {
    if (m.exp.low_vram) return;
    m.exp.low_vram = true;
    m.low_vram_learned = true;
    NYALA_LOG("[image] learned CPU offload for %s on this hardware: %s", recipe.c_str(), why.substr(0, 140).c_str());
    ImageSelection s = image_selection_get(m);
    s.offload = "cpu";
    s.offload_reason = "learned after image memory error";
    set_image_selection(m, s);
    m.selection = s;
    if (!m.exp_key.empty()) {
        m.exp.found = true;
        m.exp.recipe = recipe;
        m.exp.hw = m.hw;
        m.exp_key = make_image_select_key(m.models_dir, recipe, m.hw, m.sd_dir);
        experience_image_save(m.models_dir, m.exp_key, recipe, m.hw, m.exp);
    }
}

// Resolve the attention kernel and tiling threshold for this recipe + hardware
// from the experience store, the tune result, or the default fallback order.
static void resolve_image_selection(ImageManager& m, const std::string& recipe) {
    if (m.attn.empty()) m.attn = "auto";
    if (m.tune_mode) {
        ImageSelection s;
        s.requested = m.attn;
        s.active = is_auto_attn(m.attn) ? "auto" : m.attn;
        s.source = "user";
        s.reason = "tune candidate";
        set_image_selection(m, s);
        m.attn_resolved = s.active;
        m.attn_source = s.source;
        m.attn_reason = s.reason;
        return;
    }
    const std::string hw = image_hw(m);
    if (!m.exp_loaded || m.exp_recipe != recipe) {
        m.exp_key = make_image_select_key(m.models_dir, recipe, hw, m.sd_dir);
        m.exp_loaded = experience_image_load(m.models_dir, m.exp_key, m.exp);
        m.exp_recipe = recipe;
        m.exp_key = make_image_select_key(m.models_dir, recipe, hw, m.sd_dir);
    }
    m.low_vram_learned = m.exp.low_vram;
    ImageSelection s;
    s.requested = m.attn;
    s.tuned = m.exp.tuned;
    s.failed_attn = m.exp.failed_attn;
    s.tiling_over_px = m.exp.tiling_learned ? m.exp.tiling_over_px : 0.0;
    s.tiling_learned = m.exp.tiling_learned;
    if (m.low_vram != "off" && (m.low_vram_learned || m.offload_active)) {
        s.offload = "cpu";
        s.offload_reason = m.low_vram_learned ? "learned for this recipe on this hardware" : "retrying after image memory error";
    }
    std::string active, source, why;
    if (!is_auto_attn(m.attn)) {
        if (m.attn_fallback) {
            active = "auto";
            source = "fallback";
            why = "kernel '" + m.attn + "' failed earlier; using backend default";
        } else {
            active = m.attn;
            source = "user";
            why = "explicit --image-attn " + m.attn;
        }
    } else if (m.attn_fallback) {
        active = "auto";
        source = "fallback";
        why = "attention kernel failed; using backend default";
    } else {
        if (!m.exp.attn.empty() && !attn_failed(m.exp.failed_attn, m.exp.attn)) {
            active = m.exp.attn;
            source = m.exp.tuned ? "tuned" : "learned";
            why = m.exp.tuned ? "tuned best kernel" : "learned kernel";
            if (!m.exp.reason.empty()) why += ": " + m.exp.reason;
        } else if (m.exp.tuned) {
            double best_ms = 0.0;
            for (const auto& sc : m.exp.scores) {
                if (!sc.ok || attn_failed(m.exp.failed_attn, sc.attn)) continue;
                if (active.empty() || sc.ms < best_ms) {
                    active = sc.attn;
                    best_ms = sc.ms;
                }
            }
            if (!active.empty()) {
                source = "tuned";
                why = "tuned fallback: fastest working kernel not marked failed";
            }
        }
        if (active.empty()) {
            for (const auto& k : runtime_image_attn_order()) {
                if (k == "auto" || attn_failed(m.exp.failed_attn, k)) continue;
                active = k;
                source = "default";
                why = "default kernel " + k;
                if (!m.exp.failed_attn.empty()) why += " (skipping failed: " + m.exp.failed_attn[0] + (m.exp.failed_attn.size() > 1 ? ", ..." : "") + ")";
                break;
            }
            if (active.empty()) {
                active = "auto";
                source = "default";
                why = "preferred kernels are marked failed on this hardware; using backend default";
            }
        }
    }
    s.active = active;
    s.source = source;
    s.reason = why;
    resolve_image_opt(m, recipe, s);
    set_image_selection(m, s);
    m.selection = s;
    m.attn_resolved = active;
    if (m.attn_source != source || m.attn_reason != why) {
        m.attn_source = source;
        m.attn_reason = why;
        NYALA_LOG("[image] attention: %s (source=%s): %s", active.c_str(), source.c_str(), why.c_str());
    }
}

// Choose a quality-gated execution option (linear type and/or step cache) from
// the tuned measurements, or apply explicit user overrides. Also restarts a
// running local sd-server when the startup --linear-type flag changes.
static void resolve_image_opt(ImageManager& m, const std::string& recipe, ImageSelection& s) {
    (void) recipe;
    s.opt_level = m.image_opt.empty() ? "auto" : m.image_opt;
    std::string name = "baseline", source = "baseline", linear, cmode, copt, why;
    double diff = 0.0, ms = 0.0;
    const bool has_user = !m.linear_override.empty() || !m.cache_mode_override.empty() || !m.cache_option_override.empty();
    const char* ext = getenv("NYALA_SD_URL");
    const bool external = ext && *ext;
    const std::string level = s.opt_level;
    if (m.opt_fallback) {
        source = "fallback";
        why = "optimized execution option failed earlier; using raw baseline";
    } else if (has_user) {
        linear = m.linear_override == "raw" ? "" : m.linear_override;
        cmode = m.cache_mode_override;
        copt = m.cache_option_override;
        name = "user";
        source = "user";
        why = "explicit --image-linear/--image-cache-mode";
    } else {
        const double gate = level == "speed" ? 25.0 : 12.0;
        const bool allow = m.exp.opt_tuned && !m.exp.opts.empty() && level != "quality" && level != "raw" && level != "off";
        if (allow) {
            const ImageOptScore* best = pick_image_opt(m.exp.opts, m.exp.opt_failed, gate);
            if (best && !opt_is_baseline(*best)) {
                name = best->name;
                linear = best->linear;
                cmode = best->cache_mode;
                copt = best->cache_option;
                diff = best->diff;
                ms = best->ms;
                source = "tuned";
                char wb[160];
                snprintf(wb, sizeof(wb), "tuned fastest option within quality gate %.0f/255 (mean pixel diff %.1f)", gate, diff);
                why = wb;
            } else if (level == "quality") {
                why = "quality level uses the raw baseline";
            } else if (!m.exp.opt_tuned) {
                why = "no tuned execution options; raw baseline";
            } else {
                why = "raw baseline is fastest option inside the quality gate";
            }
        } else if (level == "quality" || level == "raw" || level == "off") {
            why = "quality level uses the raw baseline";
        } else {
            why = "no tuned execution options; raw baseline";
        }
    }
    m.opt_name = name;
    m.opt_source = source;
    m.opt_linear = linear;
    m.opt_cache_mode = cmode;
    m.opt_cache_option = copt;
    m.opt_diff = diff;
    m.opt_ms = ms;
    s.opt_name = name;
    s.opt_source = source;
    s.linear = linear.empty() ? "raw" : linear;
    s.cache_mode = cmode;
    s.cache_option = copt;
    s.opt_diff = diff;
    s.opt_ms = ms;
    s.opt_failed = m.exp.opt_failed;
    const std::string sig = name + "|" + linear + "|" + cmode + "|" + copt + "|" + source;
    if (m.opt_logged != sig) {
        m.opt_logged = sig;
        std::string line = "[image] execution: " + name + " (source=" + source + "): linear=" + (linear.empty() ? "raw" : linear) + " cache=" +
                           (cmode.empty() ? "off" : cmode + (copt.empty() ? "" : "(" + copt + ")")) + ", quality diff=";
        char nb[160];
        snprintf(nb, sizeof(nb), "%.1f/255, %s, %s", diff, ms > 0 ? (std::to_string((long long) (ms + 0.5)) + " ms").c_str() : "not timed", why.c_str());
        line += nb;
        NYALA_LOG("%s", line.c_str());
    }
    if (!external && linear != m.linear_active) {
        if (m.port > 0 || m.proc) {
            NYALA_LOG("[image] restarting sd-server to apply --linear-type %s", linear.empty() ? "raw" : linear.c_str());
            image_server_stop(m);
        }
        m.linear_active = linear;
    }
}

// ---------------------------------------------------------------------------
// Managed sd-server subprocess
// ---------------------------------------------------------------------------
static std::string tail_file(const std::string& path, size_t max_bytes = 800) {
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
        if (c == '\r') c = ' ';
    for (char& c : s)
        if (c == '\n') c = ' ';
    return s;
}

static int pick_free_port() {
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

static std::string quote_arg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

static HANDLE g_sd_job = nullptr;

void image_server_stop(ImageManager& m) {
    if (m.proc) {
        HANDLE h = (HANDLE) m.proc;
        TerminateProcess(h, 0);
        WaitForSingleObject(h, 3000);
        CloseHandle(h);
        m.proc = nullptr;
    }
    if (g_sd_job) {
        CloseHandle(g_sd_job);
        g_sd_job = nullptr;
    }
    m.port = 0;
}

static CRITICAL_SECTION& sd_start_lock() {
    static CRITICAL_SECTION cs;
    static const bool init = []() {
        InitializeCriticalSection(&cs);
        return true;
    }();
    (void) init;
    return cs;
}

bool image_server_ensure(ImageManager& m, std::string& err) {
    static bool wsa_ready = []() {
        WSADATA w;
        WSAStartup(MAKEWORD(2, 2), &w);
        return true;
    }();
    (void) wsa_ready;
    const char* ext = getenv("NYALA_SD_URL");
    if (ext && *ext) {
        m.external = true;
        m.port = 1;
        return true;
    }
    if (m.port > 0) return true;
    // Serialize lazy startup: image requests run on worker threads.
    EnterCriticalSection(&sd_start_lock());
    struct StartUnlock {
        ~StartUnlock() { LeaveCriticalSection(&sd_start_lock()); }
    } start_unlock;
    if (m.port > 0) return true;

    std::string exe = slashify(m.sd_dir);
    if (exe.size() < 4 || exe.substr(exe.size() - 4) != ".exe") exe += "/sd-server.exe";
    unsigned long long exe_sz = 0;
    if (!file_size(exe, exe_sz)) {
        err = "sd-server.exe not found at " + exe + " (see docs/IMAGE.md for setup)";
        return false;
    }
    const std::string root = sd_root(m.models_dir);
    const std::string outdir = root + "/outputs";
    CreateDirectoryA(root.c_str(), nullptr);
    CreateDirectoryA(outdir.c_str(), nullptr);
    m.log_path = root + "/sd-server.log";

    const int port = pick_free_port();
    if (port <= 0) {
        err = "cannot find a free local port for the image server";
        return false;
    }
    std::string cmd = quote_arg(exe) + " --model-dir " + quote_arg(root) + " --listen-ip 127.0.0.1 --listen-port " + std::to_string(port) + " --output-dir " +
                      quote_arg(outdir) + " --max-pending-jobs 8";
    if (m.idle_ttl > 0) cmd += " --weight-residency-ttl " + std::to_string(m.idle_ttl);
    if (!is_auto_attn(m.attn_resolved)) cmd += " --attn-type " + quote_arg(m.attn_resolved);
    if (!m.linear_active.empty() && m.linear_active != "raw" && m.linear_active != "auto") cmd += " --linear-type " + quote_arg(m.linear_active);
    if (!m.max_vram.empty()) cmd += " --max-vram " + quote_arg(m.max_vram);
    // Low-VRAM CPU offload: place weights in RAM and keep the text encoder and
    // VAE on CPU. Enabled by --image-low-vram on, learned from an earlier
    // memory failure, or automatic when recipe weights plus overhead exceed
    // the GPU's total VRAM (for example 5.3 GiB of flux2-klein weights on a
    // 4 GiB or 6 GiB card).
    bool want_offload = false;
    std::string offload_why;
    if (m.low_vram != "off") {
        if (m.offload_active) {
            want_offload = true;
            offload_why = m.low_vram_learned ? "learned for this recipe on this hardware" : "retrying after image memory error";
        } else if (m.low_vram_learned) {
            want_offload = true;
            offload_why = "learned for this recipe on this hardware";
        } else if (m.low_vram == "on") {
            want_offload = true;
            offload_why = "enabled by --image-low-vram on";
        } else if (m.low_vram == "auto" && m.device != "cpu" && m.active_weights_bytes > 0) {
            ggml_backend_dev_t gd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
            if (!gd) gd = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
            if (gd) {
                size_t free_b = 0, total_b = 0;
                ggml_backend_dev_memory(gd, &free_b, &total_b);
                const unsigned long long need = m.active_weights_bytes + (1024ULL << 20);
                if (total_b > 0 && need > (unsigned long long) total_b) {
                    char wb[224];
                    snprintf(wb, sizeof(wb), "recipe weights %llu MiB + 1024 MiB overhead exceed %llu MiB total VRAM", m.active_weights_bytes >> 20,
                             (unsigned long long) (total_b >> 20));
                    want_offload = true;
                    offload_why = wb;
                }
            }
        }
    }
    if (want_offload) {
        cmd += " --offload-to-cpu --backend clip=cpu,vae=cpu";
        m.offload_active = true;
        NYALA_LOG("[image] low VRAM offload: %s; weights stay in RAM, text encoder and VAE run on CPU", offload_why.c_str());
        ImageSelection s = image_selection_get(m);
        s.offload = "cpu";
        s.offload_reason = offload_why;
        set_image_selection(m, s);
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE logf = CreateFileA(m.log_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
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
    const BOOL ok = CreateProcessA(exe.c_str(), cmdbuf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    if (logf != INVALID_HANDLE_VALUE) CloseHandle(logf);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        err = "cannot start sd-server.exe (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    // Kill the child if nyala exits without a clean stop.
    g_sd_job = CreateJobObjectA(nullptr, nullptr);
    if (g_sd_job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{};
        li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (SetInformationJobObject(g_sd_job, JobObjectExtendedLimitInformation, &li, sizeof(li))) AssignProcessToJobObject(g_sd_job, pi.hProcess);
    }
    m.proc = pi.hProcess;
    m.port = port;

    const double t0 = now_ms();
    while (now_ms() - t0 < 90000.0) {
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            const std::string tail = tail_file(m.log_path);
            image_server_stop(m);
            err = "sd-server exited during startup: " + tail;
            return false;
        }
        HttpResp r = http_call(http_base(m), "GET", "/sdcpp/v1/capabilities", "", "", 5);
        if (r.status == 200) return true;
        Sleep(40);
    }
    const std::string tail = tail_file(m.log_path);
    image_server_stop(m);
    err = "sd-server did not become ready in 90 s: " + tail;
    return false;
}

// ---------------------------------------------------------------------------
// Requests and jobs
// ---------------------------------------------------------------------------
static std::string recipe_for_request(const std::string& id, const std::string& models_dir, const Recipe*& out, std::string& err) {
    if (id.empty()) {
        for (const auto& r : recipes()) {
            if (recipe_available(r, models_dir)) {
                out = &r;
                return "";
            }
        }
        err = "no image model is installed; run: nyala pull flux2-klein-4b";
        return err;
    }
    const Recipe* r = find_recipe(id);
    if (!r) {
        std::string avail;
        for (const auto& x : recipes()) {
            if (!avail.empty()) avail += ", ";
            avail += x.id;
        }
        err = "unknown image model '" + id + "' (available recipes: " + avail + ")";
        return err;
    }
    if (!recipe_available(*r, models_dir)) {
        err = "image model '" + id + "' is not downloaded; run: nyala pull " + id;
        return err;
    }
    out = r;
    return "";
}

static std::string build_payload(const Recipe& r, const ImageRequest& req, bool vae_tiling, const std::string& cache_mode, const std::string& cache_option) {
    const int width = req.width > 0 ? req.width : r.width;
    const int height = req.height > 0 ? req.height : r.height;
    const int steps = req.steps > 0 ? req.steps : r.steps;
    const float cfg = req.cfg_scale >= 0.0f ? req.cfg_scale : r.cfg;
    const int batch = std::max(1, std::min(req.batch, 8));
    char num[128];
    std::string j = "{\"prompt\":\"" + jq_escape(req.prompt) + "\",\"negative_prompt\":\"" + jq_escape(req.negative_prompt) + "\"";
    snprintf(num, sizeof(num), ",\"width\":%d,\"height\":%d,\"seed\":%d,\"batch_count\":%d,\"strength\":%.3f", width, height, req.seed, batch, req.strength > 0 ? req.strength : 0.75);
    j += num;
    j += ",\"model\":{\"recipe\":\"" + std::string(r.id) + "\",\"models\":{";
    bool first = true;
    for (const auto& f : r.files) {
        const std::string rel = f.rel;
        const char* slot = nullptr;
        if (rel.rfind("diffusion_models/", 0) == 0) slot = "diffusion_model";
        else if (rel.rfind("text_encoders/", 0) == 0) slot = "llm";
        else if (rel.rfind("vae/", 0) == 0) slot = "vae";
        if (!slot) continue;
        if (!first) j += ",";
        first = false;
        j += "\"" + std::string(slot) + "\":\"" + jq_escape(rel) + "\"";
    }
    j += "}}";
    j += ",\"sample_params\":{\"sample_steps\":" + std::to_string(steps) + ",\"guidance\":{\"txt_cfg\":" + std::to_string(cfg);
    if (req.distilled_guidance >= 0.0f) {
        char dbuf[64];
        snprintf(dbuf, sizeof(dbuf), ",\"distilled_guidance\":%.3f", req.distilled_guidance);
        j += dbuf;
    }
    j += "}";
    const std::string sampler = !req.sampler.empty() ? req.sampler : (r.sample_method ? r.sample_method : "");
    const std::string sched = !req.scheduler.empty() ? req.scheduler : (r.scheduler ? r.scheduler : "");
    if (!sampler.empty()) j += ",\"sample_method\":\"" + jq_escape(sampler) + "\"";
    if (!sched.empty()) j += ",\"scheduler\":\"" + jq_escape(sched) + "\"";
    if (req.flow_shift >= 0.0f) {
        char fbuf[64];
        snprintf(fbuf, sizeof(fbuf), ",\"flow_shift\":%.3f", req.flow_shift);
        j += fbuf;
    }
    j += "}";
    if (req.clip_skip > 0) j += ",\"clip_skip\":" + std::to_string(req.clip_skip);
    if (!req.init_image.empty()) j += ",\"init_image\":\"" + jq_escape(req.init_image) + "\"";
    if (!req.mask_image.empty()) j += ",\"mask_image\":\"" + jq_escape(req.mask_image) + "\"";
    if (!req.ref_images.empty()) {
        j += ",\"ref_images\":[";
        for (size_t i = 0; i < req.ref_images.size(); ++i) {
            if (i) j += ",";
            j += "\"" + jq_escape(req.ref_images[i]) + "\"";
        }
        j += "]";
    }
    if (vae_tiling) j += ",\"vae_tiling_params\":{\"enabled\":true}";
    if (!cache_mode.empty()) j += ",\"cache_mode\":\"" + jq_escape(cache_mode) + "\"";
    if (!cache_option.empty()) j += ",\"cache_option\":\"" + jq_escape(cache_option) + "\"";
    j += ",\"output_format\":\"" + jq_escape(req.output_format.empty() ? "png" : req.output_format) + "\",\"preview\":\"none\"}";
    return j;
}

static bool opt_is_active(const ImageManager& m) {
    if (m.opt_fallback) return false;
    if (m.opt_name.empty() || m.opt_name == "baseline") return false;
    return !m.opt_linear.empty() || !m.opt_cache_mode.empty();
}

static void image_note_opt_failed(ImageManager& m, const std::string& recipe, const std::string& why) {
    const std::string failed_name = m.opt_name;
    if (m.opt_source == "tuned" && !failed_name.empty() && failed_name != "baseline") {
        if (std::find(m.exp.opt_failed.begin(), m.exp.opt_failed.end(), failed_name) == m.exp.opt_failed.end()) m.exp.opt_failed.push_back(failed_name);
        if (!m.exp_key.empty()) {
            m.exp.found = true;
            m.exp.recipe = recipe;
            m.exp.hw = m.hw;
            experience_image_save(m.models_dir, m.exp_key, recipe, m.hw, m.exp);
        }
    }
    m.opt_fallback = true;
    m.opt_name = "baseline";
    m.opt_source = "fallback";
    m.opt_linear.clear();
    m.opt_cache_mode.clear();
    m.opt_cache_option.clear();
    m.opt_diff = 0.0;
    m.opt_ms = 0.0;
    const char* ext = getenv("NYALA_SD_URL");
    const bool external = ext && *ext;
    if (!external) {
        if (!m.linear_active.empty()) image_server_stop(m);
        m.linear_active.clear();
    }
    ImageSelection s = image_selection_get(m);
    s.opt_source = "fallback";
    s.opt_name = "baseline";
    s.linear = "raw";
    s.cache_mode.clear();
    s.cache_option.clear();
    s.opt_diff = 0.0;
    s.opt_ms = 0.0;
    s.opt_failed = m.exp.opt_failed;
    s.reason += (s.reason.empty() ? "" : "; ") + std::string("execution option '") + failed_name + "' failed; using raw baseline (" + why.substr(0, 120) + ")";
    set_image_selection(m, s);
    m.selection = s;
    m.opt_logged = "baseline|||fallback";
    NYALA_LOG("[image] execution: baseline (source=fallback): linear=raw cache=off, quality diff=0.0/255, option '%s' disabled for this hardware", failed_name.c_str());
}

static void classify_image_error(const std::string& msg, bool& attn, bool& mem) {
    std::string l;
    l.reserve(msg.size());
    for (char c : msg) l.push_back((char)tolower((unsigned char)c));
    attn = l.find("sageattention") != std::string::npos || l.find("unavailable") != std::string::npos ||
           l.find("attn") != std::string::npos || l.find("attention") != std::string::npos ||
           l.find("cannot load component") != std::string::npos;
    mem = l.find("out of memory") != std::string::npos || l.find("alloc") != std::string::npos ||
          l.find("oom") != std::string::npos || l.find("memory") != std::string::npos;
}

bool image_generate(ImageManager& m, const ImageRequest& req, ImageJob& job, std::string& err) {
    job = ImageJob();
    const Recipe* r = nullptr;
    if (!recipe_for_request(req.recipe, m.models_dir, r, err).empty()) return false;
    job.recipe = r->id;
    m.active_weights_bytes = 0;
    for (const auto& f : r->files) m.active_weights_bytes += f.bytes;
    resolve_image_selection(m, r->id);
    const int rw = req.width > 0 ? req.width : r->width;
    const int rh = req.height > 0 ? req.height : r->height;
    const long long px = (long long) rw * (long long) rh;
    const double over_px = m.exp.tiling_learned && m.exp.tiling_over_px > 0.0 ? m.exp.tiling_over_px : 2500000.0;
    // Very large images need tiled VAE decode to fit 8 GB class GPUs. The
    // threshold starts at 2.5 MP and is lowered when a tiling retry was needed.
    bool tile = req.vae_tiling > 0 || (req.vae_tiling < 0 && (double) px > over_px);
    long long learn_px = 0;
    bool learn_offload = false;
    std::string learn_offload_why;
    bool tile_logged = false;
    bool opt_retry_done = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (!image_server_ensure(m, err)) {
            if (!m.tune_mode && opt_is_active(m) && !opt_retry_done) {
                opt_retry_done = true;
                NYALA_LOG("warn: image execution option '%s' could not start, retrying with raw baseline: %s", m.opt_name.c_str(), err.c_str());
                image_note_opt_failed(m, r->id, err);
                err.clear();
                continue;
            }
            return false;
        }
        if (tile && !tile_logged) {
            tile_logged = true;
            NYALA_LOG("[image] VAE tiling on for %dx%d (%s)", rw, rh, req.vae_tiling > 0 ? "requested" : "auto");
        }
        const std::string payload = build_payload(*r, req, tile, m.opt_cache_mode, m.opt_cache_option);
        const double t0 = now_ms();
        bool attn_err = false, mem_err = false, lost = false;
        HttpResp resp = http_call(http_base(m), "POST", "/sdcpp/v1/img_gen", payload, "application/json", 120);
        if (resp.status != 200 && resp.status != 202) {
            std::string msg;
            size_t e = 0;
            if (jget_str(resp.body, 0, "message", msg, e) || jget_str(resp.body, 0, "error", msg, e)) err = "image server rejected the request (HTTP " + std::to_string(resp.status) + "): " + msg;
            else err = "image server rejected the request (HTTP " + std::to_string(resp.status) + "): " + resp.body.substr(0, 300);
            if (!resp.err.empty()) err = "image server: " + resp.err;
            classify_image_error(err, attn_err, mem_err);
        } else {
            job.id = "";
            size_t e = 0;
            jget_str(resp.body, 0, "id", job.id, e);
            if (job.id.empty()) {
                err = "image server returned no job id: " + resp.body.substr(0, 200);
                return false;
            }
            job.status = "queued";
            if (req.async) {
                job.submit_ms = now_ms() - t0;
                return true;
            }
            // Poll until the job reaches a terminal state.
            const double t_poll = now_ms();
            while (true) {
                HttpResp jr = http_call(http_base(m), "GET", "/sdcpp/v1/jobs/" + job.id, "", "", 60);
                if (jr.status == 200) {
                    parse_job(jr.body, job);
                    if (job.status == "completed" || job.status == "failed" || job.status == "cancelled") break;
                } else if (jr.status == 404 || jr.status == 410 || jr.status == 0) {
                    lost = true;
                    break;
                }
                const double waited = now_ms() - t_poll;
                if (waited > 30.0 * 60.0 * 1000.0) { err = "image job timed out"; return false; }
                // Fine polling at first for low warm latency; back off for long jobs.
                Sleep(waited < 3000.0 ? 20 : 100);
            }
            if (job.elapsed_ms <= 0.0) job.elapsed_ms = now_ms() - t0;
            if (lost) {
                err = "image job disappeared (image server stopped)";
            } else if (job.status != "completed") {
                err = job.error.empty() ? ("image job " + job.status) : job.error;
                classify_image_error(err, attn_err, mem_err);
            } else if (job.images_b64.empty()) {
                err = "image job completed without images";
                return false;
            } else {
                if (learn_px > 0) image_note_tiling_learned(m, r->id, learn_px);
                if (learn_offload) image_note_low_vram_learned(m, r->id, learn_offload_why);
                return true;
            }
        }
        if (m.tune_mode) return false;
        const std::string kernel = m.attn_resolved;
        const bool kernel_on = !is_auto_attn(kernel);
        if (attn_err && kernel_on) {
            NYALA_LOG("warn: attention kernel '%s' failed, retrying with backend default: %s", kernel.c_str(), err.c_str());
            image_note_failed_attn(m, r->id, kernel, err);
            m.attn_fallback = true;
            m.attn_resolved = "auto";
            image_server_stop(m);
            err.clear();
            continue;
        }
        if ((mem_err || lost) && !tile) {
            NYALA_LOG("warn: retrying image with VAE tiling after: %s", err.c_str());
            if (req.vae_tiling < 0) learn_px = px;
            tile = true;
            tile_logged = false;
            if (lost) image_server_stop(m);
            err.clear();
            continue;
        }
        if ((mem_err || lost) && !m.offload_active && m.low_vram != "off") {
            NYALA_LOG("warn: retrying image with CPU weight offload after: %s", err.c_str());
            m.offload_active = true;
            if (m.low_vram == "auto") {
                learn_offload = true;
                learn_offload_why = err;
            }
            image_server_stop(m);
            err.clear();
            continue;
        }
        if (opt_is_active(m) && !opt_retry_done) {
            opt_retry_done = true;
            NYALA_LOG("warn: image execution option '%s' failed, retrying with raw baseline: %s", m.opt_name.c_str(), err.c_str());
            image_note_opt_failed(m, r->id, err);
            err.clear();
            continue;
        }
        return false;
    }
    return false;
}

bool image_job_get(ImageManager& m, const std::string& id, ImageJob& job, std::string& err) {
    job = ImageJob();
    if (!image_server_ensure(m, err)) return false;
    HttpResp r = http_call(http_base(m), "GET", "/sdcpp/v1/jobs/" + id, "", "", 30);
    if (r.status != 200) {
        err = "job not found (HTTP " + std::to_string(r.status) + ")";
        return false;
    }
    parse_job(r.body, job);
    job.id = id;
    return true;
}

bool image_job_cancel(ImageManager& m, const std::string& id, std::string& err) {
    if (!image_server_ensure(m, err)) return false;
    HttpResp r = http_call(http_base(m), "POST", "/sdcpp/v1/jobs/" + id + "/cancel", "{}", "application/json", 30);
    if (r.status != 200) {
        err = "cannot cancel job (HTTP " + std::to_string(r.status) + "): " + r.body.substr(0, 200);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// CLI: nyala image / pull / models
// ---------------------------------------------------------------------------
int cmd_image(const ImageCliOptions& o) {
    if (o.prompt.empty()) {
        NYALA_LOG("error: image needs -p PROMPT");
        return 2;
    }
    ImageManager m;
    m.models_dir = o.models_dir;
    m.sd_dir = o.sd_dir;
    m.attn = o.attn;
    m.ggml_dir = o.ggml_dir;
    m.device = o.device;
    m.threads = o.threads;
    m.image_opt = o.image_opt;
    m.linear_override = o.linear;
    m.cache_mode_override = o.cache_mode;
    m.cache_option_override = o.cache_option;
    m.low_vram = o.low_vram;
    m.max_vram = o.max_vram;
    ImageRequest req;
    req.recipe = o.recipe;
    req.prompt = o.prompt;
    req.negative_prompt = o.negative;
    req.width = o.width;
    req.height = o.height;
    req.steps = o.steps;
    req.cfg_scale = o.cfg_scale;
    req.seed = o.seed;
    req.strength = o.strength;
    req.vae_tiling = o.vae_tiling;
    auto read_b64 = [&](const std::string& path, std::string& out) -> bool {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        std::string d;
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) d.append(buf, n);
        fclose(f);
        out = "data:image/png;base64," + base64_encode(d);
        return true;
    };
    std::string img_b64, mask_b64;
    if (!o.init_image.empty()) {
        if (!read_b64(o.init_image, img_b64)) {
            NYALA_LOG("error: cannot read input image: %s", o.init_image.c_str());
            return 1;
        }
        if (!o.mask_image.empty()) {
            if (!read_b64(o.mask_image, mask_b64)) {
                NYALA_LOG("error: cannot read mask image: %s", o.mask_image.c_str());
                return 1;
            }
            req.init_image = img_b64;
            req.mask_image = mask_b64;
            if (req.strength <= 0.0f) req.strength = 0.75f;
        } else {
            req.ref_images.push_back(img_b64);
        }
    }
    ImageJob job;
    std::string err;
    const double t0 = now_ms();
    if (!image_generate(m, req, job, err)) {
        NYALA_LOG("error: %s", err.c_str());
        image_server_stop(m);
        return 1;
    }
    std::string name = job.output_format.empty() ? "png" : job.output_format;
    std::string outpath = o.output;
    if (outpath.empty()) outpath = "image-" + std::to_string((long long) time(nullptr)) + "." + name;
    std::string raw;
    // Accept plain base64 or a data URL in b64_json.
    const std::string& b64 = job.images_b64[0];
    const size_t comma = b64.find("base64,");
    if (!base64_decode(comma == std::string::npos ? b64 : b64.substr(comma + 7), raw)) {
        NYALA_LOG("error: cannot decode image data");
        image_server_stop(m);
        return 1;
    }
    FILE* f = fopen(outpath.c_str(), "wb");
    if (!f || fwrite(raw.data(), 1, raw.size(), f) != raw.size()) {
        if (f) fclose(f);
        NYALA_LOG("error: cannot write %s", outpath.c_str());
        image_server_stop(m);
        return 1;
    }
    fclose(f);
    const Recipe* rr = find_recipe(job.recipe);
    const int w = req.width > 0 ? req.width : (rr ? rr->width : 0);
    const int h = req.height > 0 ? req.height : (rr ? rr->height : 0);
    const int st = req.steps > 0 ? req.steps : (rr ? rr->steps : 0);
    NYALA_LOG("[image] %s | %dx%d | %d steps | seed=%d | %d image(s) | %.2f s wall (%.2f s generate) -> %s", job.recipe.c_str(), w, h, st, req.seed,
              (int) job.images_b64.size(), (now_ms() - t0) / 1000.0, job.elapsed_ms / 1000.0, outpath.c_str());
    image_server_stop(m);
    return 0;
}

// Benchmark attention kernels for one image recipe (256x256, 1 step) and save
// the fastest working kernel plus the failed list in the experience store.
int cmd_tune_image(const ImageTuneOptions& o) {
    const Recipe* r = nullptr;
    std::string err;
    if (!recipe_for_request(o.recipe, o.models_dir, r, err).empty()) {
        NYALA_LOG("error: %s", err.c_str());
        return 1;
    }
    const char* ext = getenv("NYALA_SD_URL");
    if (ext && *ext) {
        NYALA_LOG("error: tune --tune-image needs a local sd-server.exe (NYALA_SD_URL is set)");
        return 1;
    }
    if (find_sd_server_path(o.sd_dir).empty()) {
        NYALA_LOG("error: sd-server.exe not found at %s (see docs/IMAGE.md)", o.sd_dir.c_str());
        return 1;
    }
    if (o.tune_opts) {
        for (const auto& want : o.opt_specs) {
            bool known = false;
            for (const auto& sp : all_image_opt_specs())
                if (want == sp.name) {
                    known = true;
                    break;
                }
            if (!known) {
                NYALA_LOG("error: unknown --tune-opt option '%s' (known: %s)", want.c_str(), image_opt_specs_help().c_str());
                return 2;
            }
        }
    }
    std::vector<std::string> cands = o.candidates.empty() ? default_image_attn_candidates() : o.candidates;
    const int th = o.threads > 0 ? o.threads : 6;
    const std::string hw = hw_fingerprint(o.ggml_dir, o.device, th);
    const std::string key = make_image_select_key(o.models_dir, r->id, hw, o.sd_dir);
    ImageExperience exp;
    if (!experience_image_load(o.models_dir, key, exp)) exp = ImageExperience();
    const double keep_tiling_px = exp.tiling_over_px;
    const bool keep_tiling = exp.tiling_learned;
    std::vector<std::string> failed = exp.failed_attn;
    std::vector<ImageAttnScore> scores;
    NYALA_LOG("[tune] image: %s (%s), %zu attention kernels, 256x256 1 step", r->id, hw.c_str(), cands.size());
    for (const auto& cand : cands) {
        ImageAttnScore sc;
        sc.attn = cand;
        ImageManager m;
        m.models_dir = o.models_dir;
        m.sd_dir = o.sd_dir;
        m.ggml_dir = o.ggml_dir;
        m.device = o.device;
        m.threads = th;
        m.attn = cand;
        m.attn_resolved = is_auto_attn(cand) ? "auto" : cand;
        m.tune_mode = true;
        ImageRequest warm;
        warm.recipe = r->id;
        warm.prompt = "a red fox";
        warm.width = 128;
        warm.height = 128;
        warm.steps = 1;
        warm.seed = 1;
        warm.vae_tiling = 0;
        ImageJob wjob;
        std::string werr;
        if (!image_generate(m, warm, wjob, werr)) {
            sc.ok = false;
            sc.error = werr.substr(0, 200);
            image_server_stop(m);
        } else {
            ImageRequest t;
            t.recipe = r->id;
            t.prompt = "a red fox walking through fresh snow at sunrise";
            t.width = 256;
            t.height = 256;
            t.steps = 1;
            t.seed = 1;
            t.vae_tiling = 0;
            // Two timed runs (second seed) after the warm-up: hides graph
            // build/first-step noise; keep the faster run's server-side job time.
            double best_run = 0.0;
            bool tok_all = true;
            bool got_image = false;
            std::string terr;
            for (int run = 0; run < 2; ++run) {
                t.seed = 1 + run;
                ImageJob tjob;
                const double t0 = now_ms();
                const bool tok = image_generate(m, t, tjob, terr);
                if (!tok) {
                    tok_all = false;
                    break;
                }
                got_image = got_image || !tjob.images_b64.empty();
                const double ms = tjob.elapsed_ms > 0.0 ? tjob.elapsed_ms : (now_ms() - t0);
                if (run == 0 || ms < best_run) best_run = ms;
            }
            sc.ms = best_run;
            sc.ok = tok_all && got_image;
            if (!sc.ok) sc.error = (terr.empty() ? std::string("no image returned") : terr).substr(0, 200);
            image_server_stop(m);
        }
        if (!sc.ok && !is_auto_attn(cand) && !attn_failed(failed, cand)) failed.push_back(cand);
        scores.push_back(sc);
        if (sc.ok) NYALA_LOG("[tune] image %-8s %lld ms", cand.c_str(), (long long) (sc.ms + 0.5));
        else NYALA_LOG("[tune] image %-8s failed: %s", cand.c_str(), sc.error.c_str());
    }
    std::string best;
    double best_ms = 0.0;
    for (const auto& sc : scores) {
        if (!sc.ok) continue;
        if (best.empty() || sc.ms < best_ms) {
            best = sc.attn;
            best_ms = sc.ms;
        }
    }
    exp.tiling_over_px = keep_tiling_px;
    exp.tiling_learned = keep_tiling;
    exp.failed_attn = failed;
    exp.tuned = true;
    exp.scores = scores;
    if (!best.empty()) {
        exp.attn = best;
        exp.failed_attn.erase(std::remove(exp.failed_attn.begin(), exp.failed_attn.end(), best), exp.failed_attn.end());
        char rb[640];
        snprintf(rb, sizeof(rb), "tune: %s best at %.0f ms (256x256, 1 step, %zu kernels; failed: %s)", best.c_str(), best_ms, scores.size(),
                 exp.failed_attn.empty() ? "none" : exp.failed_attn[0].c_str());
        exp.reason = rb;
    } else {
        exp.attn.clear();
        exp.reason = "tune: no attention kernel succeeded";
    }
    // Execution-option tuning: compare sd-server --linear-type and step-cache
    // settings with the raw baseline at 512x512 4 steps. Both timed runs keep
    // the faster one; run 0 is decoded with WIC and compared to the baseline
    // image (mean absolute RGB difference, 0..255).
    if (o.tune_opts && !best.empty()) {
        std::vector<OptSpec> specs;
        if (o.opt_specs.empty()) {
            specs = all_image_opt_specs();
        } else {
            for (const auto& want : o.opt_specs)
                for (const auto& sp : all_image_opt_specs())
                    if (want == sp.name) {
                        specs.push_back(sp);
                        break;
                    }
        }
        const int OW = 512, OH = 512, OSTEPS = 4, OSEED = 7;
        const char* OP = "a red fox walking through fresh snow at sunrise";
        std::vector<ImageOptScore> oscores;
#ifdef _WIN32
        RgbImage base_img;
        bool have_base = false;
        auto run_group = [&](const std::string& linear, const std::vector<const OptSpec*>& group, bool add_base) {
            ImageManager m;
            m.models_dir = o.models_dir;
            m.sd_dir = o.sd_dir;
            m.ggml_dir = o.ggml_dir;
            m.device = o.device;
            m.threads = th;
            m.attn = best;
            m.attn_resolved = is_auto_attn(best) ? "auto" : best;
            m.tune_mode = true;
            m.linear_active = linear;
            m.opt_linear = linear;
            ImageRequest warm;
            warm.recipe = r->id;
            warm.prompt = "a red fox";
            warm.width = 128;
            warm.height = 128;
            warm.steps = 1;
            warm.seed = 1;
            warm.vae_tiling = 0;
            ImageJob wj;
            std::string werr;
            const bool warm_ok = image_generate(m, warm, wj, werr);
            std::vector<ImageOptScore> local;
            if (add_base) {
                ImageOptScore b;
                b.name = "baseline";
                local.push_back(b);
            }
            for (const OptSpec* sp : group) {
                ImageOptScore sc;
                sc.name = sp->name;
                sc.linear = sp->linear;
                sc.cache_mode = sp->cache_mode;
                sc.cache_option = sp->cache_option;
                local.push_back(sc);
            }
            for (auto& sc : local) {
                if (!warm_ok) {
                    sc.ok = false;
                    sc.error = ("warmup failed: " + werr).substr(0, 200);
                    continue;
                }
                m.opt_name = sc.name;
                m.opt_linear = linear;
                m.linear_active = linear;
                m.opt_cache_mode = sc.cache_mode;
                m.opt_cache_option = sc.cache_option;
                double best_run = 0.0;
                bool all_ok = true, got = false;
                std::string terr;
                RgbImage img;
                for (int run = 0; run < 2; ++run) {
                    ImageRequest t;
                    t.recipe = r->id;
                    t.prompt = OP;
                    t.width = OW;
                    t.height = OH;
                    t.steps = OSTEPS;
                    t.seed = OSEED + run;
                    t.vae_tiling = 0;
                    ImageJob tj;
                    const double t0 = now_ms();
                    if (!image_generate(m, t, tj, terr)) {
                        all_ok = false;
                        break;
                    }
                    if (tj.images_b64.empty()) {
                        all_ok = false;
                        terr = "no image returned";
                        break;
                    }
                    const double ms = tj.elapsed_ms > 0.0 ? tj.elapsed_ms : (now_ms() - t0);
                    if (run == 0 || ms < best_run) best_run = ms;
                    if (run == 0) {
                        const std::string& b64 = tj.images_b64[0];
                        const size_t comma = b64.find("base64,");
                        std::string raw, derr;
                        if (!base64_decode(comma == std::string::npos ? b64 : b64.substr(comma + 7), raw) || !decode_image_rgba(raw, img, derr)) {
                            all_ok = false;
                            terr = derr.empty() ? "cannot decode output PNG" : derr;
                            break;
                        }
                        got = true;
                    }
                }
                if (!all_ok || !got) {
                    sc.ok = false;
                    sc.error = (terr.empty() ? std::string("option failed") : terr).substr(0, 200);
                } else if (sc.name == "baseline" && !have_base) {
                    base_img = img;
                    have_base = true;
                    sc.ms = best_run;
                    sc.diff = 0.0;
                    sc.ok = true;
                } else if (!have_base) {
                    sc.ok = false;
                    sc.error = "baseline image unavailable";
                } else {
                    const double d = mean_abs_diff_rgb(img, base_img);
                    if (d < 0.0) {
                        sc.ok = false;
                        sc.error = "image size mismatch";
                    } else {
                        sc.ms = best_run;
                        sc.diff = d;
                        sc.ok = true;
                    }
                }
                if (sc.ok) NYALA_LOG("[tune] image opt %-22s %lld ms, diff %.2f/255", sc.name.c_str(), (long long) (sc.ms + 0.5), sc.diff);
                else NYALA_LOG("[tune] image opt %-22s failed: %s", sc.name.c_str(), sc.error.c_str());
            }
            image_server_stop(m);
            for (auto& sc : local) oscores.push_back(sc);
        };
        std::vector<const OptSpec*> raw_group, i8_group;
        for (const auto& sp : specs) {
            if (std::string(sp.linear) == "i8") i8_group.push_back(&sp);
            else raw_group.push_back(&sp);
        }
        run_group("", raw_group, true);
        if (!i8_group.empty()) run_group("i8", i8_group, false);
        if (!oscores.empty()) {
            exp.opt_tuned = true;
            exp.opts = oscores;
            exp.opt_failed.clear();
            for (const auto& sc : oscores)
                if (!sc.ok && sc.name != "baseline") exp.opt_failed.push_back(sc.name);
        }
#endif
    }
    bool saved = false;
    if (!best.empty()) saved = experience_image_save(o.models_dir, key, r->id, hw, exp);
    if (o.json) {
        std::string j = "{\"recipe\":\"" + std::string(jq_escape(r->id)) + "\",\"cache\":\"" + jq_escape(experience_path_of(o.models_dir)) + "\",\"hardware\":\"" + jq_escape(hw) +
                        "\",\"best\":\"" + jq_escape(best) + "\",\"ms\":";
        char nb[64];
        snprintf(nb, sizeof(nb), "%.2f", best_ms);
        j += nb;
        j += ",\"saved\":" + std::string(saved ? "true" : "false") + ",\"failed_attn\":[";
        for (size_t i = 0; i < exp.failed_attn.size(); ++i) {
            if (i) j += ",";
            j += "\"" + jq_escape(exp.failed_attn[i]) + "\"";
        }
        j += "],\"candidates\":[";
        for (size_t i = 0; i < scores.size(); ++i) {
            if (i) j += ",";
            char msb[64];
            snprintf(msb, sizeof(msb), "%.2f", scores[i].ms);
            j += "{\"attn\":\"" + jq_escape(scores[i].attn) + "\",\"ok\":" + (scores[i].ok ? "true" : "false") + ",\"ms\":" + msb + ",\"error\":\"" + jq_escape(scores[i].error) + "\"}";
        }
        j += "],\"opt_tuned\":" + std::string(exp.opt_tuned ? "true" : "false") + ",\"options\":[";
        for (size_t i = 0; i < exp.opts.size(); ++i) {
            if (i) j += ",";
            char msb[64], db[64];
            snprintf(msb, sizeof(msb), "%.2f", exp.opts[i].ms);
            snprintf(db, sizeof(db), "%.2f", exp.opts[i].diff);
            j += "{\"name\":\"" + jq_escape(exp.opts[i].name) + "\",\"linear\":\"" + jq_escape(exp.opts[i].linear) + "\",\"cache_mode\":\"" + jq_escape(exp.opts[i].cache_mode) +
                 "\",\"cache_option\":\"" + jq_escape(exp.opts[i].cache_option) + "\",\"ok\":" + (exp.opts[i].ok ? "true" : "false") + ",\"ms\":" + msb + ",\"diff\":" + db + ",\"error\":\"" +
                 jq_escape(exp.opts[i].error) + "\"}";
        }
        j += "],\"opt_failed\":[";
        for (size_t i = 0; i < exp.opt_failed.size(); ++i) {
            if (i) j += ",";
            j += "\"" + jq_escape(exp.opt_failed[i]) + "\"";
        }
        const ImageOptScore* ab = pick_image_opt(exp.opts, exp.opt_failed, 12.0);
        const std::string auto_opt = (ab && !opt_is_baseline(*ab)) ? ab->name : "baseline";
        j += "],\"auto_opt\":\"" + jq_escape(auto_opt) + "\"}";
        printf("%s\n", j.c_str());
    } else {
        printf("Nyala tune image (recipe=%s, 256x256 1 step)\n", r->id);
        for (const auto& sc : scores) {
            if (sc.ok) printf("  %-8s %lld ms\n", sc.attn.c_str(), (long long) (sc.ms + 0.5));
            else printf("  %-8s failed: %s\n", sc.attn.c_str(), sc.error.c_str());
        }
        if (!best.empty()) printf("  choice   %s\n", best.c_str());
        else printf("  choice   none\n");
        if (!exp.failed_attn.empty()) {
            printf("  failed  ");
            for (size_t i = 0; i < exp.failed_attn.size(); ++i) printf("%s%s", i ? ", " : "", exp.failed_attn[i].c_str());
            printf("\n");
        }
        if (exp.opt_tuned) {
            printf("  options (512x512 4 steps vs raw baseline)\n");
            for (const auto& sc : exp.opts) {
                if (sc.ok) printf("    %-22s %5lld ms  diff %5.2f/255  linear=%s cache=%s%s\n", sc.name.c_str(), (long long) (sc.ms + 0.5), sc.diff, sc.linear.empty() ? "raw" : sc.linear.c_str(),
                                 sc.cache_mode.empty() ? "off" : sc.cache_mode.c_str(), sc.cache_option.empty() ? "" : ("(" + sc.cache_option + ")").c_str());
                else printf("    %-22s failed: %s\n", sc.name.c_str(), sc.error.c_str());
            }
            const ImageOptScore* ab = pick_image_opt(exp.opts, exp.opt_failed, 12.0);
            printf("  auto opt %s\n", (ab && !opt_is_baseline(*ab)) ? ab->name.c_str() : "baseline");
        }
        if (saved) printf("  saved    %s\n", experience_path_of(o.models_dir).c_str());
    }
    return best.empty() ? 1 : 0;
}

// Download one file with curl (resumable via .part). Returns true on success.
static bool curl_download(const std::string& url, const std::string& dest) {
    const std::string part = dest + ".part";
    std::string cmd = "curl.exe -L --fail --retry 3 --retry-delay 2 -C - -o " + quote_arg(part) + " " + quote_arg(url);
    NYALA_LOG("[pull] GET %s -> %s", url.c_str(), dest.c_str());
    const int rc = system(cmd.c_str());
    if (rc != 0) {
        NYALA_LOG("[pull] curl failed (exit %d); partial file kept at %s", rc, part.c_str());
        return false;
    }
    DeleteFileA(dest.c_str());
    if (!MoveFileA(part.c_str(), dest.c_str())) {
        NYALA_LOG("[pull] cannot rename %s to %s (error %lu)", part.c_str(), dest.c_str(), (unsigned long) GetLastError());
        return false;
    }
    return true;
}

static void mkdirs(const std::string& path) {
    std::string cur;
    for (size_t i = 0; i < path.size(); ++i) {
        cur += path[i];
        if (path[i] == '/' || i + 1 == path.size()) CreateDirectoryA(cur.c_str(), nullptr);
    }
}

static std::string dirname_of(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? "." : p.substr(0, s);
}

static std::string basename_of(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

static std::string lower(std::string s) {
    for (char& c : s) c = (char) tolower((unsigned char) c);
    return s;
}

static bool download_verified(const std::string& url, const std::string& dest, unsigned long long expected) {
    unsigned long long sz = 0;
    if (file_size(dest, sz) && (expected == 0 ? sz > 0 : sz == expected)) {
        NYALA_LOG("[pull] have %s (%.2f GiB)", dest.c_str(), sz / 1073741824.0);
        return true;
    }
    mkdirs(dirname_of(dest));
    if (file_size(dest, sz)) DeleteFileA(dest.c_str());
    return curl_download(url, dest);
}

// Direct URL or hf://user/repo[:QUANT][/file.gguf] download.
static int pull_generic(const std::string& target, const std::string& models_dir, bool dry_run = false) {
    if (target.rfind("http://", 0) == 0 || target.rfind("https://", 0) == 0) {
        std::string name = basename_of(target);
        const size_t q = name.find('?');
        if (q != std::string::npos) name = name.substr(0, q);
        if (name.empty()) {
            NYALA_LOG("error: cannot derive a file name from URL");
            return 1;
        }
        const std::string dest = slashify(models_dir) + "/" + name;
        if (dry_run) {
            NYALA_LOG("[pull] dry run: would download %s -> %s", target.c_str(), dest.c_str());
            return 0;
        }
        if (!download_verified(target, dest, 0)) return 1;
        NYALA_LOG("[pull] done: %s", dest.c_str());
        return 0;
    }
    if (target.rfind("hf://", 0) != 0) {
        NYALA_LOG("error: unknown pull target '%s' (use a recipe id, hf://user/repo:QUANT or a URL)", target.c_str());
        return 1;
    }
    std::string rest = target.substr(5);
    while (!rest.empty() && rest[0] == '/') rest.erase(0, 1);
    const size_t s1 = rest.find('/');
    if (s1 == std::string::npos) {
        NYALA_LOG("error: hf target needs hf://user/repo");
        return 1;
    }
    const size_t s2 = rest.find('/', s1 + 1);
    std::string repo = s2 == std::string::npos ? rest : rest.substr(0, s2);
    std::string extra = s2 == std::string::npos ? "" : rest.substr(s2 + 1);
    std::string quant = "Q4_K_M";
    const size_t colon = repo.find(':');
    if (colon != std::string::npos) {
        quant = repo.substr(colon + 1);
        repo = repo.substr(0, colon);
    }
    const std::string base = "https://huggingface.co/" + repo + "/resolve/main/";
    const std::string dir = slashify(models_dir) + "/" + basename_of(repo);
    if (!extra.empty()) {
        const std::string dest = dir + "/" + basename_of(extra);
        if (dry_run) {
            NYALA_LOG("[pull] dry run: would download %s -> %s", (base + extra).c_str(), dest.c_str());
            return 0;
        }
        if (!download_verified(base + extra, dest, 0)) return 1;
        NYALA_LOG("[pull] done: %s", dest.c_str());
        return 0;
    }
    // List the repository tree and choose files that match the quant.
    const std::string cache = slashify(models_dir) + "/.cache";
    mkdirs(cache);
    const std::string tree = cache + "/tree.json";
    const std::string api = "https://huggingface.co/api/models/" + repo + "/tree/main?recursive=true";
    const std::string cmd = "curl.exe -sSL --fail --retry 2 -o " + quote_arg(tree) + " " + quote_arg(api);
    NYALA_LOG("[pull] list %s", api.c_str());
    if (system(cmd.c_str()) != 0) {
        NYALA_LOG("error: cannot list %s (check the repository name)", repo.c_str());
        return 1;
    }
    FILE* f = fopen(tree.c_str(), "rb");
    if (!f) {
        NYALA_LOG("error: cannot read %s", tree.c_str());
        return 1;
    }
    std::string body;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) body.append(buf, n);
    fclose(f);
    std::vector<std::string> paths;
    std::vector<std::string> all_ggufs;
    size_t pos = 0;
    std::string v;
    size_t e = 0;
    const std::string ql = lower(quant);
    auto is_sep = [](char c) { return c == '-' || c == '_' || c == '.' || c == '/' || c == '\\'; };
    auto quant_token_match = [&](const std::string& path) {
        const std::string lp = lower(path);
        if (ql.empty()) return false;
        size_t at = 0;
        while (true) {
            const size_t p = lp.find(ql, at);
            if (p == std::string::npos) return false;
            const bool before = p == 0 || is_sep(lp[p - 1]);
            const size_t after_i = p + ql.size();
            const bool after = after_i >= lp.size() || is_sep(lp[after_i]);
            if (before && after) return true;
            at = p + 1;
        }
    };
    while (true) {
        const size_t np = body.find("\"path\"", pos);
        if (np == std::string::npos) break;
        if (jget_str(body, np, "path", v, e)) {
            if (v.size() > 5 && lower(v.substr(v.size() - 5)) == ".gguf") {
                all_ggufs.push_back(v);
                if (quant_token_match(v)) paths.push_back(v);
            }
            pos = e;
        } else {
            pos = np + 6;
        }
    }
    if (paths.empty()) {
        NYALA_LOG("error: no .gguf file matching quant '%s' in %s (use hf://%s:QUANT or hf://%s/path/file.gguf)", quant.c_str(), repo.c_str(), repo.c_str(), repo.c_str());
        if (!all_ggufs.empty()) {
            std::sort(all_ggufs.begin(), all_ggufs.end());
            std::string avail;
            for (size_t i = 0; i < all_ggufs.size() && i < 10; ++i) avail += (i ? ", " : "") + basename_of(all_ggufs[i]);
            if (all_ggufs.size() > 10) avail += ", ...";
            NYALA_LOG("[pull] .gguf files in %s: %s", repo.c_str(), avail.c_str());
        }
        return 1;
    }
    std::sort(paths.begin(), paths.end());
    if (dry_run) {
        for (const auto& p : paths) NYALA_LOG("[pull] dry run: would download %s -> %s", (base + p).c_str(), (dir + "/" + p).c_str());
        NYALA_LOG("[pull] dry run: %d file(s) match quant '%s' in %s", (int) paths.size(), quant.c_str(), repo.c_str());
        return 0;
    }
    for (const auto& p : paths) {
        if (!download_verified(base + p, dir + "/" + p, 0)) return 1;
    }
    NYALA_LOG("[pull] done: %d file(s) in %s", (int) paths.size(), dir.c_str());
    NYALA_LOG("[pull] run: nyala generate -m \"%s/%s\" -p \"...\"", dir.c_str(), paths[0].c_str());
    return 0;
}

// Short names for common text models: `nyala pull qwen3-4b` etc.
struct TextCatalogEntry {
    const char* id;
    const char* target;
    const char* size;
    const char* note;
};
static const std::vector<TextCatalogEntry>& text_catalog() {
    static const std::vector<TextCatalogEntry> c = {
        {"qwen3-0.6b", "hf://unsloth/Qwen3-0.6B-GGUF:Q4_K_M", "~0.4 GB", "fast small chat model (built-in engine)"},
        {"gemma3-1b", "hf://unsloth/gemma-3-1b-it-GGUF:Q4_K_M", "~0.8 GB", "small Gemma model (built-in engine)"},
        {"qwen3-4b", "hf://unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M", "~2.5 GB", "balanced quality and speed (built-in engine)"},
        {"qwen3-30b-a3b", "hf://unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M", "~17 GB", "MoE model; the auto planner splits experts on 8 GB cards"},
        {"gpt-oss-20b", "hf://ggml-org/gpt-oss-20b-GGUF:MXFP4", "~12 GB", "MoE model; hybrid expert split on 8 GB cards"},
        {"lfm2-350m", "hf://LiquidAI/LFM2-350M-GGUF:Q4_K_M", "~0.2 GB", "tiny model; runs via the llama.cpp fallback engine"},
    };
    return c;
}

int cmd_pull(const std::string& target, const std::string& models_dir, bool dry_run) {
    if (target.empty()) {
        NYALA_LOG("error: pull needs a target: a text model name, image recipe, hf://user/repo:QUANT, or a URL");
        NYALA_LOG("text models:");
        for (const auto& c : text_catalog()) NYALA_LOG("  %-14s %-8s %s", c.id, c.size, c.note);
        NYALA_LOG("image recipes: flux2-klein-4b (Apache-2.0, ~5 GiB), z-image-turbo (Apache-2.0)");
        return 2;
    }
    if (const Recipe* r = find_recipe(target)) {
        for (const auto& f : r->files) {
            const std::string dest = sd_root(models_dir) + "/" + f.rel;
            if (dry_run) {
                NYALA_LOG("[pull] dry run: would download %s -> %s", f.url, dest.c_str());
                continue;
            }
            if (!download_verified(f.url, dest, f.bytes)) return 1;
        }
        if (dry_run) {
            NYALA_LOG("[pull] dry run: %d image file(s) for recipe '%s'", (int) r->files.size(), r->id);
            return 0;
        }
        NYALA_LOG("[pull] done: image model '%s' ready; start: nyala serve -m <text-model> then open the web UI", r->id);
        return 0;
    }
    for (const auto& c : text_catalog()) {
        if (target == c.id) {
            NYALA_LOG("[pull] %s (%s): %s", c.id, c.size, c.note);
            return pull_generic(c.target, models_dir, dry_run);
        }
    }
    return pull_generic(target, models_dir, dry_run);
}

static void list_gguf(const std::string& dir, int depth, std::vector<std::pair<std::string, unsigned long long>>& out) {
    WIN32_FIND_DATAA fd;
    const std::string pat = dir + "/*";
    HANDLE h = FindFirstFileA(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const std::string name = fd.cFileName;
        if (name == "." || name == "..") continue;
        const std::string full = dir + "/" + name;
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (depth < 3 && name != ".cache" && name != "outputs") list_gguf(full, depth + 1, out);
        } else if (name.size() > 5 && lower(name.substr(name.size() - 5)) == ".gguf") {
            const unsigned long long sz = ((unsigned long long) fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            out.emplace_back(full, sz);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

std::string models_json(const std::string& models_dir) {
    const std::string root = slashify(models_dir);
    std::vector<std::pair<std::string, unsigned long long>> files;
    list_gguf(root, 0, files);
    std::sort(files.begin(), files.end());
    std::string out = "{\"models\":[";
    for (size_t i = 0; i < files.size(); ++i) {
        if (i) out += ",";
        out += "{\"path\":\"" + jq_escape(files[i].first) + "\",\"bytes\":" + std::to_string(files[i].second) + "}";
    }
    out += "],\"image_recipes\":[";
    bool first = true;
    for (const auto& r : recipes()) {
        int p = 0, t = 0;
        const bool ok = recipe_available(r, models_dir, &p, &t);
        if (!first) out += ",";
        first = false;
        out += "{\"id\":\"" + std::string(r.id) + "\",\"ready\":" + (ok ? "true" : "false") + ",\"files\":\"" + std::to_string(p) + "/" + std::to_string(t) + "\"}";
    }
    out += "],\"catalog\":[";
    bool first_c = true;
    for (const auto& c : text_catalog()) {
        if (!first_c) out += ",";
        first_c = false;
        out += "{\"id\":\"" + jq_escape(c.id) + "\",\"target\":\"" + jq_escape(c.target) + "\",\"size\":\"" + jq_escape(c.size) + "\",\"note\":\"" + jq_escape(c.note) + "\"}";
    }
    out += "]}";
    return out;
}

int cmd_models(const std::string& models_dir, bool json) {
    const std::string root = slashify(models_dir);
    if (json) {
        printf("%s\n", models_json(models_dir).c_str());
        return 0;
    }
    std::vector<std::pair<std::string, unsigned long long>> files;
    list_gguf(root, 0, files);
    std::sort(files.begin(), files.end());
    printf("models in %s:\n", root.c_str());
    if (files.empty()) printf("  (none)\n");
    for (const auto& f : files) printf("  %6.2f GiB  %s\n", f.second / 1073741824.0, f.first.c_str());
    printf("image models:\n");
    for (const auto& r : recipes()) {
        int p = 0, t = 0;
        const bool ok = recipe_available(r, models_dir, &p, &t);
        const std::string note = ok ? "ready" : ("missing - run: nyala pull " + std::string(r.id));
        printf("  %-16s %s (%d/%d files)  %s\n", r.id, r.name, p, t, note.c_str());
    }
    return 0;
}

}  // namespace nyala
