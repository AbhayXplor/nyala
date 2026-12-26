#!/usr/bin/env python3
"""Minimal GGUF metadata/tensor dumper (no dependencies)."""
import struct, sys, json, collections

class Reader:
    def __init__(self, data): self.d = data; self.p = 0
    def u32(self): v = struct.unpack_from("<I", self.d, self.p)[0]; self.p += 4; return v
    def u64(self): v = struct.unpack_from("<Q", self.d, self.p)[0]; self.p += 8; return v
    def i64(self): v = struct.unpack_from("<q", self.d, self.p)[0]; self.p += 8; return v
    def i32(self): v = struct.unpack_from("<i", self.d, self.p)[0]; self.p += 4; return v
    def f32(self): v = struct.unpack_from("<f", self.d, self.p)[0]; self.p += 4; return v
    def f64(self): v = struct.unpack_from("<d", self.d, self.p)[0]; self.p += 8; return v
    def boolean(self): v = self.d[self.p] != 0; self.p += 1; return v
    def string(self):
        n = self.u64(); s = self.d[self.p:self.p+n].decode("utf-8", "replace"); self.p += n; return s
    def value(self, t):
        if t == 0: v = self.d[self.p]; self.p += 1; return v
        if t == 1: v = struct.unpack_from("<b", self.d, self.p)[0]; self.p += 1; return v
        if t == 2: v = struct.unpack_from("<H", self.d, self.p)[0]; self.p += 2; return v
        if t == 3: v = struct.unpack_from("<h", self.d, self.p)[0]; self.p += 2; return v
        if t == 4: return self.u32()
        if t == 5: return self.i32()
        if t == 6: return self.f32()
        if t == 7: return self.boolean()
        if t == 8: return self.string()
        if t == 9:
            et = self.u32(); n = self.u64()
            if n > 1_000_000: raise ValueError("array too large")
            return [self.value(et) for _ in range(n)]
        if t == 10: return self.u64()
        if t == 11: return self.i64()
        if t == 12: return self.f64()
        raise ValueError(f"bad type {t}")

def load(path, max_kv=10_000_000, max_tensors=1_000_000):
    with open(path, "rb") as f:
        data = f.read()
        # only header + metadata + tensor infos are needed; offsets are file-relative
    r = Reader(data)
    magic = data[:4]
    if magic != b"GGUF":
        raise ValueError(f"not GGUF: {magic!r}")
    r.p = 4
    version = r.u32(); n_tensors = r.u64(); n_kv = r.u64()
    kv = collections.OrderedDict()
    for _ in range(min(n_kv, max_kv)):
        k = r.string(); t = r.u32(); kv[k] = r.value(t)
    tensors = []
    for _ in range(min(n_tensors, max_tensors)):
        name = r.string(); nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        typ = r.u32(); off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": typ, "offset": off})
    return {"version": version, "n_tensors": n_tensors, "kv": kv, "tensors": tensors, "size": len(data)}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"
    for path in sys.argv[2:]:
        g = load(path)
        kv = g["kv"]
        print(f"== {path}  size={g['size']/1e9:.2f}GB  tensors={g['n_tensors']}")
        if mode == "summary":
            for k, v in kv.items():
                if isinstance(v, list) and len(v) > 8:
                    print(f"  {k} = [array len {len(v)}] first={v[:4]}")
                elif k == "tokenizer.ggml.tokens" or k == "tokenizer.ggml.merges":
                    print(f"  {k} = [len {len(v)}]")
                else:
                    print(f"  {k} = {v}")
            tc = collections.Counter(t["type"] for t in g["tensors"])
            print("  tensor types (count):", dict(tc))
            names = [t["name"] for t in g["tensors"]]
            print("  first tensors:", names[:12])
            print("  last tensors:", names[-8:])
        elif mode == "tensors":
            for t in g["tensors"]:
                print(f"  {t['name']} {t['dims']} type={t['type']} off={t['offset']}")
        elif mode == "kv":
            print(json.dumps({k: (v if not isinstance(v, list) else f"[len {len(v)}]") for k, v in kv.items()}, indent=1, default=str))
