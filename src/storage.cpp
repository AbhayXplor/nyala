// Shared storage helpers: `nyala import` and `nyala dedupe`.
//
// import brings a local GGUF into models_dir with a hard link when the source
// is on the same NTFS volume (zero extra disk space) and copies otherwise.
// dedupe finds identical files (same size and content hash) in the model store
// and the managed runtime folders and replaces duplicates with hard links.
// Nothing is modified without --apply.
#include "nyala.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace nyala {
namespace {

std::string slashify_path(std::string p) {
    for (char& c : p)
        if (c == '\\') c = '/';
    while (p.size() > 1 && p.back() == '/') p.pop_back();
    return p;
}

std::string lower_path(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = (char) (c - 'A' + 'a');
    return s;
}

std::string base_name(const std::string& p) {
    const size_t i = p.find_last_of("/\\");
    return i == std::string::npos ? p : p.substr(i + 1);
}

std::string parent_dir(const std::string& p) {
    const std::string s = slashify_path(p);
    const size_t i = s.find_last_of('/');
    return i == std::string::npos ? std::string() : s.substr(0, i);
}

std::string join_path(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    return slashify_path(a) + "/" + b;
}

std::string full_path(const std::string& p) {
    char buf[2048];
    const DWORD n = GetFullPathNameA(p.c_str(), (DWORD) sizeof(buf), buf, nullptr);
    if (n == 0 || n >= sizeof(buf)) return slashify_path(p);
    return slashify_path(std::string(buf, n));
}

bool file_exists(const std::string& p) {
    const DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool dir_exists(const std::string& p) {
    const DWORD a = GetFileAttributesA(p.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

unsigned long long file_size_of(const std::string& p) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!GetFileAttributesExA(p.c_str(), GetFileExInfoStandard, &d)) return 0;
    return ((unsigned long long) d.nFileSizeHigh << 32) | d.nFileSizeLow;
}

bool make_dirs(const std::string& path) {
    const std::string s = slashify_path(path);
    if (s.empty() || dir_exists(s)) return true;
    std::string cur;
    for (size_t i = 0; i < s.size(); ++i) {
        cur.push_back(s[i]);
        if (s[i] == '/' || i + 1 == s.size()) {
            if (cur == "/" || (cur.size() == 2 && cur[1] == ':')) continue;
            if (!dir_exists(cur)) CreateDirectoryA(cur.c_str(), nullptr);
        }
    }
    return dir_exists(s);
}

struct FileId {
    DWORD volume = 0;
    DWORD hi = 0;
    DWORD lo = 0;
    bool ok = false;
};

FileId file_id(const std::string& p) {
    FileId id;
    HANDLE h = CreateFileA(p.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (h == INVALID_HANDLE_VALUE) return id;
    BY_HANDLE_FILE_INFORMATION fi{};
    if (GetFileInformationByHandle(h, &fi)) {
        id.volume = fi.dwVolumeSerialNumber;
        id.hi = fi.nFileIndexHigh;
        id.lo = fi.nFileIndexLow;
        id.ok = true;
    }
    CloseHandle(h);
    return id;
}

bool same_file(const std::string& a, const std::string& b) {
    const FileId ia = file_id(a);
    const FileId ib = file_id(b);
    return ia.ok && ib.ok && ia.volume == ib.volume && ia.hi == ib.hi && ia.lo == ib.lo;
}

bool file_equal(const std::string& a, const std::string& b, std::string& err) {
    if (file_size_of(a) != file_size_of(b)) return false;
    FILE* fa = fopen(a.c_str(), "rb");
    FILE* fb = fopen(b.c_str(), "rb");
    if (!fa || !fb) {
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        err = "cannot open files for comparison";
        return false;
    }
    std::vector<unsigned char> ba(1 << 20), bb(1 << 20);
    bool eq = true;
    for (;;) {
        const size_t na = fread(ba.data(), 1, ba.size(), fa);
        const size_t nb = fread(bb.data(), 1, bb.size(), fb);
        if (na != nb || (na && memcmp(ba.data(), bb.data(), na) != 0)) {
            eq = false;
            break;
        }
        if (na == 0) break;
    }
    fclose(fa);
    fclose(fb);
    return eq;
}

bool content_hash(const std::string& p, unsigned long long& out, std::string& err) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) {
        err = "cannot open " + p;
        return false;
    }
    unsigned long long h = 1469598103934665603ULL;
    std::vector<unsigned char> buf(1 << 20);
    for (;;) {
        const size_t n = fread(buf.data(), 1, buf.size(), f);
        for (size_t i = 0; i < n; ++i) {
            h ^= buf[i];
            h *= 1099511628211ULL;
        }
        if (n < buf.size()) break;
    }
    const bool bad = ferror(f) != 0;
    fclose(f);
    if (bad) {
        err = "read error on " + p;
        return false;
    }
    out = h;
    return true;
}

std::string hex64(unsigned long long v) {
    char b[24];
    snprintf(b, sizeof(b), "%016llx", v);
    return b;
}

// Replace dest with a hard link to src using a temporary name so a failure
// never deletes the original dest file.
bool replace_with_hardlink(const std::string& dest, const std::string& src, std::string& err) {
    const std::string tmp = dest + ".nyala_dedupe_tmp";
    DeleteFileA(tmp.c_str());
    if (!MoveFileExA(dest.c_str(), tmp.c_str(), 0)) {
        err = "rename failed (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    if (!CreateHardLinkA(dest.c_str(), src.c_str(), nullptr)) {
        const DWORD e = GetLastError();
        MoveFileExA(tmp.c_str(), dest.c_str(), 0);
        err = "CreateHardLink failed (error " + std::to_string(e) + ")";
        return false;
    }
    DeleteFileA(tmp.c_str());
    return true;
}

bool has_ext(const std::string& path, const std::vector<std::string>& exts) {
    const std::string l = lower_path(path);
    for (const auto& e : exts)
        if (l.size() >= e.size() && l.compare(l.size() - e.size(), e.size(), e) == 0) return true;
    return false;
}

void scan_files(const std::string& dir_in, int depth, const std::vector<std::string>& exts, unsigned long long min_bytes,
                std::vector<std::string>& out) {
    if (depth > 6) return;
    const std::string dir = full_path(dir_in);
    if (!dir_exists(dir)) return;
    WIN32_FIND_DATAA fd;
    const std::string pat = dir + "/*";
    HANDLE h = FindFirstFileA(pat.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    do {
        const std::string name = fd.cFileName;
        if (name == "." || name == "..") continue;
        const std::string full = join_path(dir, name);
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            const std::string l = lower_path(name);
            if (l == ".cache" || l == ".git" || l == "outputs") continue;
            scan_files(full, depth + 1, exts, min_bytes, out);
        } else {
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) continue;
            const unsigned long long sz = ((unsigned long long) fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
            if (sz >= min_bytes && has_ext(full, exts)) out.push_back(full);
        }
    } while (FindNextFileA(h, &fd));
    FindClose(h);
}

std::string jq_escape_str(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c);
        }
    }
    return out;
}

}  // namespace

int cmd_import(const std::string& source_in, const std::string& name_opt, const std::string& models_dir, bool json) {
    const std::string source = slashify_path(source_in);
    const std::string root = slashify_path(models_dir);
    auto fail = [&](const std::string& msg) {
        if (json) printf("{\"ok\":false,\"error\":\"%s\"}\n", jq_escape_str(msg).c_str());
        else NYALA_LOG("error: %s", msg.c_str());
        return 1;
    };
    if (source.empty()) return fail("usage: nyala import PATH.gguf [--name NAME]");
    if (!file_exists(source)) return fail("source file not found: " + source);
    if (!has_ext(source, {".gguf"})) return fail("import supports local .gguf files (for images use nyala pull)");
    const unsigned long long bytes = file_size_of(source);
    const std::string base = base_name(source);
    const std::string lroot = lower_path(root);
    const std::string lsrc = lower_path(source);
    if (lsrc.size() > lroot.size() + 1 && lsrc.compare(0, lroot.size(), lroot) == 0 && lsrc[lroot.size()] == '/') {
        const std::string msg = "already inside models directory: " + source;
        if (json) printf("{\"ok\":true,\"source\":\"%s\",\"dest\":\"%s\",\"bytes\":%llu,\"method\":\"already\",\"saved_bytes\":0,\"message\":\"%s\"}\n", jq_escape_str(source).c_str(),
                         jq_escape_str(source).c_str(), bytes, jq_escape_str(msg).c_str());
        else printf("[import] %s\n", msg.c_str());
        return 0;
    }
    std::string name = name_opt;
    if (name.empty()) {
        name = base;
        if (name.size() >= 5 && lower_path(name.substr(name.size() - 5)) == ".gguf") name = name.substr(0, name.size() - 5);
    }
    if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find(':') != std::string::npos) {
        return fail("invalid --name (use a plain folder name without / \\ : or ..)");
    }
    const std::string dest_dir = join_path(root, name);
    const std::string dest = join_path(dest_dir, base);
    if (!make_dirs(dest_dir)) return fail("cannot create destination directory: " + dest_dir);
    std::string method, note;
    unsigned long long saved = 0;
    if (file_exists(dest)) {
        if (same_file(source, dest)) {
            method = "already";
            note = "destination is already linked to the source";
        } else {
            std::string eqerr;
            if (file_equal(source, dest, eqerr)) {
                std::string lerr;
                if (replace_with_hardlink(dest, source, lerr)) {
                    method = "hardlink";
                    saved = bytes;
                    note = "replaced an identical copy with a hard link";
                } else {
                    method = "already";
                    note = "destination already exists with identical content";
                }
            } else {
                return fail("destination already exists with different content: " + dest);
            }
        }
    } else {
        if (CreateHardLinkA(dest.c_str(), source.c_str(), nullptr)) {
            method = "hardlink";
            saved = bytes;
            note = "hard link: same disk blocks, no extra space";
        } else {
            const DWORD lerr = GetLastError();
            const std::string tmp = dest + ".nyala_import_tmp";
            DeleteFileA(tmp.c_str());
            FILE* in = fopen(source.c_str(), "rb");
            FILE* out = fopen(tmp.c_str(), "wb");
            bool ok = in && out;
            if (ok) {
                std::vector<unsigned char> buf(1 << 20);
                for (;;) {
                    const size_t n = fread(buf.data(), 1, buf.size(), in);
                    if (n && fwrite(buf.data(), 1, n, out) != n) {
                        ok = false;
                        break;
                    }
                    if (n < buf.size()) break;
                }
                if (ferror(in)) ok = false;
            }
            if (in) fclose(in);
            if (out) fclose(out);
            if (!ok || !MoveFileExA(tmp.c_str(), dest.c_str(), 0)) {
                DeleteFileA(tmp.c_str());
                return fail("could not hard link or copy the file (hard-link error " + std::to_string(lerr) + ")");
            }
            method = "copy";
            saved = 0;
            note = "copied (hard link unavailable, for example across volumes: error " + std::to_string(lerr) + ")";
        }
    }
    if (json) {
        printf("{\"ok\":true,\"source\":\"%s\",\"dest\":\"%s\",\"bytes\":%llu,\"method\":\"%s\",\"saved_bytes\":%llu,\"message\":\"%s\"}\n", jq_escape_str(source).c_str(),
               jq_escape_str(dest).c_str(), bytes, method.c_str(), saved, jq_escape_str(note).c_str());
    } else {
        printf("[import] %s -> %s (%.2f GiB, %s, saved %.2f GiB)\n", source.c_str(), dest.c_str(), bytes / 1073741824.0, method.c_str(), saved / 1073741824.0);
        printf("         %s\n", note.c_str());
        printf("         serve with: nyala serve -m %s\n", dest.c_str());
    }
    return 0;
}

int cmd_dedupe(const std::string& models_dir, const std::string& ggml_dir, const std::string& sd_dir, bool scan_models, bool scan_runtime, bool apply,
               bool json) {
    if (!scan_models && !scan_runtime) scan_models = scan_runtime = true;
    std::vector<std::string> files;
    if (scan_models) {
        scan_files(full_path(models_dir), 0, {".gguf", ".safetensors", ".onnx", ".bin"}, 1ULL << 20, files);
    }
    if (scan_runtime) {
        const std::string g = full_path(ggml_dir);
        std::string root = g;
        const std::string gb = lower_path(base_name(g));
        if (gb == "ggml" || gb == "llama" || gb == "sd" || gb == "bin") root = parent_dir(g);
        scan_files(root, 0, {".dll", ".exe", ".lib"}, 256ULL << 10, files);
        const std::string s = full_path(sd_dir);
        const std::string lroot = lower_path(root), ls = lower_path(s);
        if (!ls.empty() && !(ls.size() > lroot.size() && ls.compare(0, lroot.size(), lroot) == 0)) {
            scan_files(s, 0, {".dll", ".exe"}, 256ULL << 10, files);
        }
    }
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());

    // Group by size first; only files whose size occurs more than once are hashed.
    unsigned long long scanned_bytes = 0;
    std::map<unsigned long long, std::vector<std::string>> by_size;
    for (const auto& f : files) {
        const unsigned long long sz = file_size_of(f);
        scanned_bytes += sz;
        by_size[sz].push_back(f);
    }
    struct Group {
        unsigned long long size = 0;
        unsigned long long hash = 0;
        std::vector<std::string> files;
    };
    std::vector<Group> groups;
    unsigned long long duplicate_bytes = 0;
    unsigned long long reclaimed = 0;
    int extra_copies = 0, already_linked = 0, linked = 0, skipped = 0, errors = 0;
    std::string first_hash_error;
    for (const auto& kv : by_size) {
        if (kv.first == 0 || kv.second.size() < 2) continue;
        std::map<unsigned long long, std::vector<std::string>> by_hash;
        for (const auto& f : kv.second) {
            unsigned long long h = 0;
            std::string herr;
            if (!content_hash(f, h, herr)) {
                if (first_hash_error.empty()) first_hash_error = herr;
                continue;
            }
            by_hash[h].push_back(f);
        }
        for (const auto& hk : by_hash) {
            if (hk.second.size() < 2) continue;
            Group g;
            g.size = kv.first;
            g.hash = hk.first;
            g.files = hk.second;
            const std::string& canonical = g.files[0];
            for (size_t i = 1; i < g.files.size(); ++i) {
                const std::string& dup = g.files[i];
                if (same_file(canonical, dup)) {
                    already_linked++;
                    continue;
                }
                extra_copies++;
                duplicate_bytes += g.size;
                if (!apply) continue;
                std::string eerr;
                if (!file_equal(canonical, dup, eerr)) {
                    skipped++;
                    if (first_hash_error.empty()) first_hash_error = "content changed during dedupe: " + dup;
                    continue;
                }
                if (replace_with_hardlink(dup, canonical, eerr)) {
                    linked++;
                    reclaimed += g.size;
                } else {
                    skipped++;
                    errors++;
                    if (first_hash_error.empty()) first_hash_error = dup + ": " + eerr;
                }
            }
            groups.push_back(g);
        }
    }
    if (json) {
        printf("{\"applied\":%s,\"models_scanned\":%s,\"runtime_scanned\":%s,\"scanned_files\":%zu,\"scanned_bytes\":%llu,\"duplicate_groups\":%zu,\"duplicate_files\":%d,"
               "\"already_linked\":%d,\"linked\":%d,\"skipped\":%d,\"errors\":%d,\"reclaimable_bytes\":%llu,\"reclaimed_bytes\":%llu,\"groups\":[",
               apply ? "true" : "false", scan_models ? "true" : "false", scan_runtime ? "true" : "false", files.size(), scanned_bytes, groups.size(), extra_copies,
               already_linked, linked, skipped, errors, duplicate_bytes, reclaimed);
        for (size_t i = 0; i < groups.size(); ++i) {
            if (i) printf(",");
            printf("{\"bytes\":%llu,\"hash\":\"%s\",\"files\":[", groups[i].size, hex64(groups[i].hash).c_str());
            for (size_t k = 0; k < groups[i].files.size(); ++k) printf("%s\"%s\"", k ? "," : "", jq_escape_str(groups[i].files[k]).c_str());
            printf("]}");
        }
        printf("]}\n");
    } else {
        printf("[dedupe] scanned %zu files (%s%s); %zu duplicate groups, %d extra copies, %.2f GiB %s\n", files.size(),
               scan_models ? "models" : "", scan_models && scan_runtime ? "+runtime" : (scan_runtime && !scan_models ? "runtime" : ""), groups.size(), extra_copies,
               (apply ? reclaimed : duplicate_bytes) / 1073741824.0, apply ? "reclaimed" : "reclaimable");
        for (const auto& g : groups) {
            printf("  %.2f MiB each: ", g.size / 1048576.0);
            for (size_t i = 0; i < g.files.size(); ++i) printf("%s%s", i ? " = " : "", g.files[i].c_str());
            printf("\n");
        }
        if (already_linked) printf("  %d copies already hard linked\n", already_linked);
        if (!apply && extra_copies > 0) printf("  dry run: re-run with --apply to replace extra copies with hard links\n");
        if (apply) printf("  linked %d copies, reclaimed %.2f GiB, skipped %d, errors %d\n", linked, reclaimed / 1073741824.0, skipped, errors);
    }
    if (!first_hash_error.empty() && !json) NYALA_LOG("[dedupe] note: %s", first_hash_error.c_str());
    return errors > 0 ? 1 : 0;
}

}  // namespace nyala
