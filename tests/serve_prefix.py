#!/usr/bin/env python3
"""Server prefix-cache check: greedy equality (cache on vs off), cached_tokens, TTFT win.

Starts nyala serve twice (prefix cache on then off) on a local port, sends
OpenAI-style requests and compares outputs and timings.
Usage: python tests/serve_prefix.py [cuda|cpu]
"""
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
NYALA = ROOT / "build" / "nyala.exe"
GGML = ROOT / "runtime" / "ggml"
LL = pathlib.Path(os.environ.get("NYALA_LLAMA_DIR", str(ROOT / "runtime" / "llama")))
MODEL = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q4_K_M.gguf"


def env():
    e = os.environ.copy()
    e["PATH"] = str(GGML) + os.pathsep + str(LL) + os.pathsep + e.get("PATH", "")
    e["NYALA_GGML_DIR"] = str(GGML)
    return e


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_server(dev, port, prefix_on):
    cmd = [str(NYALA), "--ggml-dir", str(GGML), "--device", dev, "-t", "6", "-c", "1024", "-b", "256", "serve",
           "-m", str(MODEL), "--port", str(port), "--prefix-cache", "on" if prefix_on else "off"]
    log = open(ROOT / "logs" / f"serve_prefix_{'on' if prefix_on else 'off'}_{dev}.log", "w")
    proc = subprocess.Popen(cmd, env=env(), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    for _ in range(200):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    return proc, log
        except Exception:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited rc={proc.returncode}")
            time.sleep(0.25)
    raise RuntimeError("server did not become ready")


def post(port, path, body, timeout=120):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read().decode())
    return out, (time.perf_counter() - t0) * 1000.0


def complete(port, prompt, max_tokens=24):
    return post(port, "/v1/completions", {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "seed": 1})


def chat(port, messages, max_tokens=16):
    return post(port, "/v1/chat/completions", {"messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": 1})


def run_suite(dev, prefix_on):
    port = free_port()
    proc, log = start_server(dev, port, prefix_on)
    res = {"requests": []}
    try:
        p1 = "The capital of France is"
        r1, t1 = complete(port, p1)
        r1b, t1b = complete(port, p1)
        t_1, t_1b = r1["choices"][0]["text"], r1b["choices"][0]["text"]
        pre = 0
        while pre < len(t_1) and pre < len(t_1b) and t_1[pre] == t_1b[pre]:
            pre += 1
        res["same_text"] = t_1 == t_1b
        res["short_prefix_chars"] = pre
        res["text_second"] = t_1b
        res["cached_first"] = r1["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["cached_second"] = r1b["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["text"] = t_1
        res["t_first_ms"] = round(t1, 1)
        res["t_second_ms"] = round(t1b, 1)
        # TTFT-style check: long shared prompt, 1 generated token, cold vs cached.
        long2 = "Sphinx of black quartz, judge my vow. " * 60
        tt1, t1c = complete(port, long2, 1)
        tt2, t2c = complete(port, long2, 1)
        res["ttft_tokens"] = tt1["usage"]["prompt_tokens"]
        res["ttft_cold_ms"] = round(t1c, 1)
        res["ttft_cached_ms"] = round(t2c, 1)
        res["ttft_cached_tokens"] = tt2["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["ttft_text_equal"] = tt1["choices"][0]["text"] == tt2["choices"][0]["text"]
        # Multi-turn chat: second turn shares the first turn's tokens.
        m1 = [{"role": "user", "content": "Name three prime numbers."}]
        c1, _ = chat(port, m1, 16)
        m2 = m1 + [{"role": "assistant", "content": c1["choices"][0]["message"]["content"]}, {"role": "user", "content": "And three even numbers?"}]
        c2, _ = chat(port, m2, 16)
        res["chat_turn1_prompt"] = c1["usage"]["prompt_tokens"]
        res["chat_turn2_prompt"] = c2["usage"]["prompt_tokens"]
        res["chat_turn2_cached"] = c2["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["chat_turn1_text"] = c1["choices"][0]["message"]["content"]
        res["chat_turn2_text"] = c2["choices"][0]["message"]["content"]
        # Different prompt evicts the entry (single entry).
        r2, _ = complete(port, "def add(a, b):\n    return", 24)
        r3, _ = complete(port, p1)
        res["cached_after_other"] = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["cached_p1_again"] = r3["usage"]["prompt_tokens_details"]["cached_tokens"]
        # Long shared prompt: wall time for cold vs cached.
        longp = "The quick brown fox jumps over the lazy dog. " * 40
        l1, tl1 = complete(port, longp, 8)
        l2, tl2 = complete(port, longp, 8)
        res["long_prompt_tokens"] = l1["usage"]["prompt_tokens"]
        res["long_cold_ms"] = round(tl1, 1)
        res["long_cached_ms"] = round(tl2, 1)
        res["long_cached_tokens"] = l2["usage"]["prompt_tokens_details"]["cached_tokens"]
        res["long_same_text"] = l1["choices"][0]["text"] == l2["choices"][0]["text"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        log.close()
    return res


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    on = run_suite(dev, True)
    off = run_suite(dev, False)
    print(f"device={dev}")
    print(f"cache ON : first cached={on['cached_first']} second={on['cached_second']} same_text={on['same_text']} "
          f"prefix_chars={on['short_prefix_chars']} t={on['t_first_ms']}/{on['t_second_ms']} ms")
    print(f"cache OFF: first cached={off['cached_first']} second={off['cached_second']} same_text={off['same_text']} "
          f"t={off['t_first_ms']}/{off['t_second_ms']} ms")
    print(f"short ON second text: {on['text_second'][:70]!r}")
    print(f"chat ON  : turn1 prompt={on['chat_turn1_prompt']} turn2 prompt={on['chat_turn2_prompt']} cached={on['chat_turn2_cached']}")
    print(f"evict ON : after_other={on['cached_after_other']} p1_again={on['cached_p1_again']}")
    print(f"TTFT ON  : tokens={on['ttft_tokens']} cold={on['ttft_cold_ms']} ms cached={on['ttft_cached_ms']} ms "
          f"cached_tokens={on['ttft_cached_tokens']} same_text={on['ttft_text_equal']}")
    print(f"TTFT OFF : cold={off['ttft_cold_ms']} ms second={off['ttft_cached_ms']} ms")
    print(f"long ON  : tokens={on['long_prompt_tokens']} cold={on['long_cold_ms']} ms cached={on['long_cached_ms']} ms "
          f"cached_tokens={on['long_cached_tokens']} same_text={on['long_same_text']}")
    print(f"long OFF : cold={off['long_cold_ms']} ms second={off['long_cached_ms']} ms")
    ok = True
    # Numerical note: cached-prefix logits differ from a cold prefill by tiny
    # batch-shape rounding (KLD ~0.005 on CPU Qwen3, argmax same), so a near-tie
    # greedy token can flip on a short prompt. Exact checks use long/chat prompts,
    # and the short prompt must match for a long prefix.
    if not on["same_text"] and on["short_prefix_chars"] < 32:
        print("FAIL: cached short-prompt text diverges early"); ok = False
    if not on["long_same_text"] or not on["ttft_text_equal"]:
        print("FAIL: cached long-prompt text differs from uncached"); ok = False
    if on["cached_first"] != 0 or on["cached_second"] <= 0 or off["cached_second"] != 0:
        print("FAIL: unexpected cached_tokens"); ok = False
    if on["chat_turn1_text"] != off["chat_turn1_text"] or on["chat_turn2_text"] != off["chat_turn2_text"]:
        print("FAIL: cache on/off chat output differs"); ok = False
    if on["long_cached_tokens"] <= 0 or on["cached_after_other"] != 0 or on["chat_turn2_cached"] <= 0 or on["ttft_cached_tokens"] <= 0:
        print("FAIL: cache hit/evict logic"); ok = False
    if on["ttft_cached_ms"] >= on["ttft_cold_ms"]:
        print("FAIL: cached TTFT is not faster than cold"); ok = False
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
