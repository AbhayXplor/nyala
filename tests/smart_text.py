#!/usr/bin/env python3
"""Smart text engine selection checks (issue #59).

1. `nyala tune -m MODEL --json` benchmarks built-in and llama.cpp, scores with
   workload weights, picks the winner and writes the experience store.
2. Workload weighting is applied: chat vs long score the same measurements
   differently (verified from the reported tok/s).
3. `serve` with a fresh store benchmarks once and records source=bench; the
   next start reuses the cached decision (source=cache) without benchmarking.
4. `--engine-bench off` records a heuristic without benchmarking; a later start
   with `--engine-bench on` upgrades it to a benchmark.
5. Cached llama.cpp selection starts llama.cpp directly; killing the child
   process makes the next non-streaming request restart it and succeed
   (source=recovered, fail_llama incremented).
6. Cached built-in incompatibility (LFM2 arch) is reused without reloading the
   built-in engine and still serves through llama.cpp.
Usage: python tests/smart_text.py
"""
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
QWEN = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"
LFM = ROOT / "models" / "LFM2-350M-GGUF" / "LFM2-350M-Q4_K_M.gguf"


def find_llama_server():
    if os.environ.get("NYALA_LLAMA_DIR"):
        p = pathlib.Path(os.environ["NYALA_LLAMA_DIR"]) / "llama-server.exe"
        if p.exists():
            return p
    p = ROOT / "runtime" / "llama" / "llama-server.exe"
    return p if p.exists() else None


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + e.get("PATH", "")
    return e


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def nyala(args, timeout=240):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "-t", "6"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(), timeout=timeout, stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


def request(base, method, path, body=None, timeout=90):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def start_serve(model, models_dir, extra, logname, ready_timeout=120):
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    logpath = ROOT / "logs" / logname
    log = open(logpath, "w")
    # Fixed batch keeps the plan/cache key stable while other GPU apps change
    # free memory (automatic batch is covered by tests/auto_batch.py).
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--device", "cuda", "-t", "6", "-c", "1024", "--batch", "256", "--models-dir", str(models_dir)] + extra + \
          ["serve", "-m", str(model), "--port", str(port)]
    proc = subprocess.Popen(cmd, env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    ok = False
    for _ in range(int(ready_timeout / 0.25)):
        if proc.poll() is not None:
            break
        try:
            st, _ = request(base, "GET", "/health", timeout=1)
            if st == 200:
                ok = True
                break
        except Exception:
            pass
        time.sleep(0.25)
    return proc, log, base, ok, logpath


def stop(proc, log):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except Exception:
        proc.kill()
    log.close()


fails = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        fails.append(name)


def main():
    exe = find_llama_server()
    if exe is None:
        print("SKIP: llama-server.exe not found (put it in runtime/llama or set NYALA_LLAMA_DIR)")
        return 0
    if not QWEN.exists() or not LFM.exists():
        print("SKIP: Qwen3-0.6B or LFM2-350M model not found")
        return 0
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="nyala_smart_"))
    print("llama-server:", exe, "| temp models dir:", tmp)
    try:
        # 1. Explicit tune (chat workload), JSON output, store written.
        common = ["--device", "cuda", "-c", "1024", "--models-dir", str(tmp)]
        rc, out, err = nyala(common + ["tune", "-m", str(QWEN), "--workload", "chat", "--json"])
        line = [l for l in out.splitlines() if l.startswith("{")]
        tj = json.loads(line[-1]) if line else {}
        ny, ll = tj.get("nyala", {}), tj.get("llama", {})
        check("tune runs both engines", rc == 0 and ny.get("ok") and ll.get("ok") and ny.get("prefill_tps", 0) > 0 and ny.get("decode_tps", 0) > 0
              and ll.get("prefill_tps", 0) > 0 and ll.get("decode_tps", 0) > 0 and tj.get("choice") in ("nyala", "llama"),
              f"rc={rc} choice={tj.get('choice')} nyala={ny.get('prefill_tps', 0):.0f}/{ny.get('decode_tps', 0):.1f} llama={ll.get('prefill_tps', 0):.0f}/{ll.get('decode_tps', 0):.1f}")
        cache = pathlib.Path(tj.get("cache", ""))
        store = json.loads(cache.read_text()) if cache.exists() else {}
        entry = (store.get("text") or [{}])[0] if (store.get("text") or []) else {}
        check("tune writes experience store", cache.exists() and entry.get("engine") == tj.get("choice") and entry.get("basis") == "bench"
              and entry.get("workload") == "chat" and entry.get("nyala", {}).get("ok") is True and entry.get("llama", {}).get("ok") is True,
              f"cache={cache.name} keys={sorted(entry.keys())[:8]}")

        # 2. Score formula and workload weighting.
        def expected(pp, tg, w):
            wp, wt = {"chat": (0.3, 0.7), "long": (0.8, 0.2), "even": (0.5, 0.5)}[w]
            return 1.0 / (wp / pp + wt / tg)
        if ny.get("ok") and ll.get("ok"):
            chat_scores_ok = abs(ny["score"] - expected(ny["prefill_tps"], ny["decode_tps"], "chat")) < 0.05 and \
                abs(ll["score"] - expected(ll["prefill_tps"], ll["decode_tps"], "chat")) < 0.05
            rc2, out2, err2 = nyala(common + ["tune", "-m", str(QWEN), "--workload", "long", "--json"])
            l2 = [l for l in out2.splitlines() if l.startswith("{")]
            tj2 = json.loads(l2[-1]) if l2 else {}
            n2, l2v = tj2.get("nyala", {}), tj2.get("llama", {})
            long_scores_ok = n2.get("ok") and l2v.get("ok") and abs(n2["score"] - expected(n2["prefill_tps"], n2["decode_tps"], "long")) < 0.05 and \
                abs(l2v["score"] - expected(l2v["prefill_tps"], l2v["decode_tps"], "long")) < 0.05 and \
                tj2.get("workload") == "long" and tj2.get("choice") in ("nyala", "llama")
            store2 = json.loads(cache.read_text()) if cache.exists() else {}
            workloads = sorted(set(e.get("workload") for e in (store2.get("text") or [])))
            check("workload weights applied", chat_scores_ok and long_scores_ok and workloads == ["chat", "long"],
                  f"chat_choice={tj.get('choice')} long_choice={tj2.get('choice')} entries={workloads}")
            ct, lt = ny.get("prompt_tokens", 0), n2.get("prompt_tokens", 0)
            probe_ok = 80 <= ct <= 140 and 360 <= lt <= 560 and abs(ct - ll.get("prompt_tokens", -1)) <= 8 and \
                abs(lt - l2v.get("prompt_tokens", -1)) <= 8 and lt >= 3 * ct and \
                ("probe %d tokens" % lt) in tj2.get("reason", "") and n2.get("gen_tokens", 0) >= 10 and l2v.get("gen_tokens", 0) >= 10
            check("workload-aware probe prompt length", probe_ok,
                  f"chat={ct}/{ll.get('prompt_tokens')} tokens long={lt}/{l2v.get('prompt_tokens')} tokens gen={n2.get('gen_tokens')}/{l2v.get('gen_tokens')}")
        else:
            check("workload weights applied", False, "tune did not measure both engines")

        # 3. Serve benchmark once, then reuse the cache. With the workload-aware
        # long probe (~477 tokens) the choice follows the measured scores with
        # the 25% switch margin, so accept either engine here.
        auto_dir = tmp / "auto"
        auto_dir.mkdir()
        proc, log, base, ok, logpath = start_serve(QWEN, auto_dir, ["--engine-bench", "auto", "--workload", "long"], "smart_auto1.log")
        backend1 = None
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sj = json.loads(body) if st == 200 else {}
            es = sj.get("engine_selection", {})
            backend1 = sj.get("text_backend")
            logtxt1 = logpath.read_text(errors="replace")
            ny_s, ll_s = es.get("nyala", {}).get("score", 0), es.get("llama", {}).get("score", 0)
            expected_engine = "llama" if (ny_s > 0 and ll_s > ny_s * 1.25) else "nyala"
            expected_backend = "llama.cpp" if expected_engine == "llama" else "nyala"
            oks = backend1 == expected_backend and es.get("engine") == expected_engine and es.get("source") == "bench" and es.get("basis") == "bench" \
                and es.get("workload") == "long" and es.get("nyala", {}).get("ok") and es.get("llama", {}).get("ok") and "[auto] engine probe" in logtxt1 \
                and "probe 477 tokens" in es.get("reason", "")
            check("serve benchmarks once and caches", ok and oks, f"backend={backend1} expected={expected_engine} scores={ny_s:.1f}/{ll_s:.1f} reason={es.get('reason', '')[:80]}")
        finally:
            stop(proc, log)
        proc, log, base, ok, logpath = start_serve(QWEN, auto_dir, ["--engine-bench", "auto", "--workload", "long"], "smart_auto2.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sj = json.loads(body) if st == 200 else {}
            es = sj.get("engine_selection", {})
            st2, chat = request(base, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0})
            logtxt2 = logpath.read_text(errors="replace")
            oks = ok and sj.get("text_backend") == backend1 and es.get("engine") == expected_engine and es.get("source") == "cache" \
                and es.get("basis") == "bench" and "[auto] engine probe" not in logtxt2 and ("[auto] engine " + expected_engine + " (cache") in logtxt2 and st2 == 200 and "choices" in chat
            check("serve reuses cached decision without benchmarking", oks, f"source={es.get('source')} probe={'probe' in logtxt2} chat={st2} engine={es.get('engine')}")
        finally:
            stop(proc, log)

        # 4. --engine-bench off => heuristic; later --engine-bench on upgrades to bench.
        heur_dir = tmp / "heuristic"
        heur_dir.mkdir()
        proc, log, base, ok, logpath = start_serve(QWEN, heur_dir, ["--engine-bench", "off"], "smart_heur1.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            es = json.loads(body).get("engine_selection", {}) if st == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            oks = ok and es.get("engine") == "nyala" and es.get("source") == "heuristic" and es.get("basis") == "heuristic" and "[auto] engine probe" not in logtxt
            check("--engine-bench off uses heuristic", oks, f"source={es.get('source')} basis={es.get('basis')}")
        finally:
            stop(proc, log)
        proc, log, base, ok, logpath = start_serve(QWEN, heur_dir, ["--engine-bench", "on"], "smart_heur2.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            es = json.loads(body).get("engine_selection", {}) if st == 200 else {}
            logtxt = logpath.read_text(errors="replace")
            check("heuristic upgrades to benchmark", ok and es.get("basis") == "bench" and es.get("source") == "bench" and "[auto] engine probe" in logtxt,
                  f"source={es.get('source')} basis={es.get('basis')}")
        finally:
            stop(proc, log)

        # 5. Cached llama.cpp choice + recovery after killing the child process.
        forced_dir = tmp / "llama_cache"
        forced_dir.mkdir()
        proc, log, base, ok, _ = start_serve(QWEN, forced_dir, ["--text-backend", "llama"], "smart_llama_forced.log")
        stop(proc, log)
        storep = forced_dir / ".cache" / "nyala_experience.json"
        sj = json.loads(storep.read_text()) if storep.exists() else {}
        if sj.get("text"):
            sj["text"][0]["engine"] = "llama"
            sj["text"][0]["basis"] = "bench"
            sj["text"][0]["failed_nyala"] = False
            sj["text"][0]["reason"] = "test: cached llama.cpp benchmark winner"
            storep.write_text(json.dumps(sj))
        proc, log, base, ok, logpath = start_serve(QWEN, forced_dir, ["--engine-bench", "auto"], "smart_llama_cache.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sysj = json.loads(body) if st == 200 else {}
            es = sysj.get("engine_selection", {})
            logtxt = logpath.read_text(errors="replace")
            cached_ok = ok and sysj.get("text_backend") == "llama.cpp" and es.get("engine") == "llama" and es.get("source") == "cache" \
                and "built-in engine unavailable" not in logtxt and "[auto] engine probe" not in logtxt
            st1, chat1 = request(base, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0})
            check("cached llama.cpp selection reused", cached_ok and st1 == 200 and "choices" in chat1,
                  f"backend={sysj.get('text_backend')} source={es.get('source')} reason={es.get('reason', '')[:70]}")
            # Kill the managed llama-server child, then send a non-streaming request:
            # the server must restart llama.cpp and answer HTTP 200.
            subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)
            time.sleep(1.0)
            st2, chat2 = request(base, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0}, timeout=120)
            st3, body3 = request(base, "GET", "/v1/system")
            es3 = json.loads(body3).get("engine_selection", {}) if st3 == 200 else {}
            logtxt2 = logpath.read_text(errors="replace")
            rec_ok = st2 == 200 and "choices" in chat2 and es3.get("source") == "recovered" and es3.get("fail_llama", 0) >= 1 and \
                sysj.get("text_backend") == "llama.cpp" and "[serve] recovered: llama.cpp restarted" in logtxt2
            check("llama.cpp restarts after crash and retries", rec_ok, f"status={st2} source={es3.get('source')} fail_llama={es3.get('fail_llama')}")
        finally:
            stop(proc, log)
            subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)

        # 6. Built-in incompatibility is remembered (LFM2 arch) and still falls back.
        lfm_dir = tmp / "lfm"
        lfm_dir.mkdir()
        proc, log, base, ok, logpath = start_serve(LFM, lfm_dir, ["--llama-server", str(exe)], "smart_lfm1.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sj = json.loads(body) if st == 200 else {}
            es = sj.get("engine_selection", {})
            logtxt = logpath.read_text(errors="replace")
            oks = ok and sj.get("text_backend") == "llama.cpp" and es.get("engine") == "llama" and es.get("basis") == "fallback" \
                and es.get("failed_nyala") is True and "unsupported architecture" in es.get("reason", "") and "[auto] engine llama.cpp (fallback)" in logtxt
            check("unsupported arch falls back and is recorded", oks, f"backend={sj.get('text_backend')} basis={es.get('basis')} failed_nyala={es.get('failed_nyala')}")
        finally:
            stop(proc, log)
        proc, log, base, ok, logpath = start_serve(LFM, lfm_dir, ["--llama-server", str(exe)], "smart_lfm2.log")
        try:
            st, body = request(base, "GET", "/v1/system") if ok else (0, "{}")
            sj = json.loads(body) if st == 200 else {}
            es = sj.get("engine_selection", {})
            logtxt = logpath.read_text(errors="replace")
            st2, chat = request(base, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 4, "temperature": 0})
            oks = ok and sj.get("text_backend") == "llama.cpp" and es.get("source") == "cache" and es.get("basis") == "fallback" and \
                "built-in engine unavailable (cached)" in logtxt and st2 == 200 and "choices" in chat
            check("cached incompatibility skips built-in load", oks, f"source={es.get('source')} cached_log={'unavailable (cached)' in logtxt} chat={st2}")
        finally:
            stop(proc, log)
            subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output=True)

        print("RESULT:", "PASS" if not fails else "FAIL")
        return 0 if not fails else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
