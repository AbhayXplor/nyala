// ggml_env.cpp - backend discovery, loading and device selection.
#include "nyala.h"

#include <algorithm>
#include <cctype>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace nyala {

static std::string lower_copy(std::string s) {
    for (char& c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static bool file_exists(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

std::string default_ggml_dir(const char* argv0) {
    if (const char* e = getenv("NYALA_GGML_DIR")) {
        if (*e) return e;
    }
    std::string exe = argv0 ? argv0 : "";
    for (char& c : exe) {
        if (c == '\\') c = '/';
    }
    std::vector<std::string> cands;
    const size_t slash = exe.find_last_of('/');
    if (slash != std::string::npos) {
        const std::string dir = exe.substr(0, slash);
        cands.push_back(dir + "/../runtime/ggml");
        cands.push_back(dir + "/runtime/ggml");
    }
    cands.push_back("runtime/ggml");
    cands.push_back("../runtime/ggml");
    for (const auto& c : cands) {
        if (file_exists(c + "/ggml.dll") || file_exists(c + "/libggml.so") || file_exists(c + "/libggml.dylib")) {
            return c;
        }
    }
    return "runtime/ggml";
}

std::vector<DeviceInfo> env_list_devices() {
    std::vector<DeviceInfo> out;
    const size_t n = ggml_backend_dev_count();
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        DeviceInfo di;
        di.name = ggml_backend_dev_name(dev);
        di.desc = props.description ? props.description : "";
        di.type = (int) ggml_backend_dev_type(dev);
        di.free_mem = props.memory_free;
        di.total_mem = props.memory_total;
        di.async = props.caps.async;
        di.host_buffer = props.caps.host_buffer;
        di.mmap_support = props.caps.mmap_support;
        out.push_back(di);
    }
    return out;
}

static void set_threads_for(ggml_backend_dev_t dev, ggml_backend_t be, int n_threads) {
    if (!dev || !be) return;
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return;
    auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (fn) fn(be, n_threads);
}

// Create a persistent CPU thread pool and attach it to the CPU backend.
// ggml's default is a disposable pool per graph compute (thread create/join on
// every token). NYALA_CPU_POOL=0 disables this; NYALA_CPU_POLL=N sets the poll
// level (default comes from ggml_threadpool_params_default).
static void attach_cpu_threadpool(ggml_backend_dev_t dev, ggml_backend_t be, GgmlEnv& env, int n_threads) {
    if (const char* dis = getenv("NYALA_CPU_POOL")) {
        if (strcmp(dis, "0") == 0) return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) return;
    auto new_fn = (ggml_threadpool_t (*)(ggml_threadpool_params*)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    auto set_fn = (void (*)(ggml_backend_t, ggml_threadpool_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
    auto free_fn = (void (*)(ggml_threadpool_t)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
    if (!new_fn || !set_fn || !free_fn) return;
    ggml_threadpool_params p = ggml_threadpool_params_default(n_threads);
    if (const char* poll = getenv("NYALA_CPU_POLL")) p.poll = (uint32_t) atoi(poll);
    ggml_threadpool_t pool = new_fn(&p);
    if (!pool) return;
    set_fn(be, pool);
    if (getenv("NYALA_DEBUG")) fprintf(stderr, "[debug] cpu threadpool attached: %d threads, poll=%u\n", n_threads, p.poll);
    env.pool = pool;
    env.pool_free_fn = (void*) free_fn;
}

bool env_init(GgmlEnv& env, const std::string& dir, const std::string& device, int n_threads, std::string& err) {
    env.ggml_dir = dir;
    env.n_threads = n_threads > 0 ? n_threads : 8;

    // Make dependent DLLs (cudart, cublas, ...) resolvable for backend modules.
#ifdef _WIN32
    SetDllDirectoryA(dir.c_str());
    {
        const DWORD n = GetEnvironmentVariableA("PATH", nullptr, 0);
        std::string oldpath;
        if (n > 1) {
            oldpath.resize(n);
            GetEnvironmentVariableA("PATH", oldpath.data(), n);
            if (!oldpath.empty() && oldpath.back() == '\0') oldpath.pop_back();
        }
        const std::string newpath = dir + ";" + oldpath;
        SetEnvironmentVariableA("PATH", newpath.c_str());
    }
#endif

    ggml_backend_load_all_from_path(dir.c_str());
    if (ggml_backend_dev_count() == 0) {
        err = "no ggml backend devices found (bad ggml dir: " + dir + ")";
        return false;
    }

    // Enumerate devices.
    ggml_backend_dev_t cpu = nullptr;
    ggml_backend_dev_t gpu = nullptr;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_CPU && !cpu) cpu = d;
        if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && !gpu) gpu = d;
    }

    const std::string want = lower_copy(device.empty() ? "auto" : device);
    ggml_backend_dev_t chosen = nullptr;
    if (want == "auto") {
        chosen = gpu ? gpu : cpu;
    } else if (want == "cpu") {
        chosen = cpu;
    } else if (want == "cuda" || want == "gpu") {
        chosen = gpu;
    } else {
        for (size_t i = 0; i < n_dev; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (lower_copy(ggml_backend_dev_name(d)).find(want) != std::string::npos) {
                chosen = d;
                break;
            }
        }
    }
    if (!chosen) {
        err = "no backend device matches '" + device + "'";
        return false;
    }

    env.dev = chosen;
    env.gpu = ggml_backend_dev_type(chosen) != GGML_BACKEND_DEVICE_TYPE_CPU;
    env.cpu_dev = cpu;
    env.cpu_buft = cpu ? ggml_backend_dev_buffer_type(cpu) : nullptr;
    env.backend = ggml_backend_dev_init(chosen, nullptr);
    if (!env.backend) {
        err = std::string("failed to initialise backend device: ") + ggml_backend_dev_name(chosen);
        return false;
    }
    env.buft = ggml_backend_dev_buffer_type(chosen);
    if (!env.buft) {
        err = "backend device has no default buffer type";
        return false;
    }
    if (!env.gpu) {
        set_threads_for(chosen, env.backend, env.n_threads);
        attach_cpu_threadpool(chosen, env.backend, env, env.n_threads);
    }

    if (env.gpu && cpu) {
        env.cpu_backend = ggml_backend_dev_init(cpu, nullptr);
        if (env.cpu_backend) {
            set_threads_for(cpu, env.cpu_backend, env.n_threads);
            attach_cpu_threadpool(cpu, env.cpu_backend, env, env.n_threads);
        }
    }
    if (!env.gpu) env.cpu_backend = env.backend;
    return true;
}

void env_free(GgmlEnv& env) {
    if (env.cpu_backend && env.cpu_backend != env.backend) ggml_backend_free(env.cpu_backend);
    if (env.backend) ggml_backend_free(env.backend);
    env.cpu_backend = nullptr;
    env.backend = nullptr;
    env.dev = nullptr;
    env.buft = nullptr;
    if (env.pool && env.pool_free_fn) {
        auto free_fn = (void (*)(ggml_threadpool_t)) env.pool_free_fn;
        free_fn(env.pool);
    }
    env.pool = nullptr;
    env.pool_free_fn = nullptr;
}

}  // namespace nyala
