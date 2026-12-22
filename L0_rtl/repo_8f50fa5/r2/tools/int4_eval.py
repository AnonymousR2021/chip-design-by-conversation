"""R2 INT4 accuracy experiment: compares the error of several weight quantization schemes with real pi0.5 weights (weights and single-layer outputs only, not the whole model).
  Schemes: INT8 per column (existing hardware) / INT4 per column (existing hardware) / INT4 grouped g=128, 64, 32 (needs new hardware)
  "per column" = one scale per output channel (= the granularity of our mult table); "grouped" = one scale per g weights along K (input).
  Metrics: weight SQNR and single-layer output SQNR (dB, higher is better), inputs are random activations (normal + a few outlier channels, emulating real activations).
  Usage: python3 int4_eval.py <model.safetensors path (or a directory with several shards)> [result csv]
  Needs only numpy (has its own safetensors reader, no other packages). Reads tensor by tensor via memory mapping, small memory footprint."""
import sys, os, re, time, math, json, glob
import numpy as np

class safe_open:
    """Minimal safetensors reader: 8-byte little-endian header length + JSON header + raw data; supports F32 / F16 / BF16."""
    def __init__(self, path, framework="numpy"):
        self.files = sorted(glob.glob(os.path.join(path, "*.safetensors"))) if os.path.isdir(path) else [path]
        self.index = {}
        for fn in self.files:
            with open(fn, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                hdr = json.loads(fh.read(n))
            for k, v in hdr.items():
                if k != "__metadata__": self.index[k] = (fn, 8 + n, v)
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def keys(self): return list(self.index.keys())
    def get_slice(self, k):
        shape = self.index[k][2]["shape"]
        class _S:
            def get_shape(_s): return shape
        return _S()
    def get_tensor(self, k):
        fn, base, v = self.index[k]
        b, e = v["data_offsets"]; dt = v["dtype"]
        raw = np.memmap(fn, dtype=np.uint8, mode="r", offset=base + b, shape=(e - b,))
        if dt == "F32": a = raw.view(np.float32)
        elif dt == "F16": a = raw.view(np.float16).astype(np.float32)
        elif dt == "BF16": a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else: raise ValueError(f"{k}: unsupported dtype {dt}")
        return np.array(a).reshape(v["shape"])

path = sys.argv[1]
out_csv = sys.argv[2] if len(sys.argv) > 2 else "int4_eval.csv"
rng = np.random.default_rng(0)

def comp(name):
    n = name.lower()
    if any(k in n for k in ("vision", "siglip", "img", "patch")): return "vision SigLIP"
    if any(k in n for k in ("expert", "action", "time_mlp", "state_proj")): return "action expert"
    return "backbone Gemma"

def kind(name):
    n = name.lower()
    for k, v in (("q_proj", "Q"), ("k_proj", "K"), ("v_proj", "V"), ("o_proj", "O"), ("out_proj", "O"), ("qkv", "QKV"),
                 ("gate", "MLP gate"), ("up_proj", "MLP up"), ("down_proj", "MLP down"), ("fc1", "MLP fc1"), ("fc2", "MLP fc2")):
        if k in n: return v
    return "other"

def quant(W, bits, group=None):
    """Symmetric quantization, W: [out, in]. group=None: one scale per output channel; otherwise one scale per group along the in direction."""
    q = (1 << (bits - 1)) - 1
    if group is None:
        s = np.abs(W).max(axis=1, keepdims=True) / q
        s[s == 0] = 1
        return np.clip(np.round(W / s), -q - 1, q) * s
    o, i = W.shape
    pad = (-i) % group
    Wp = np.pad(W, ((0, 0), (0, pad))).reshape(o, -1, group)
    s = np.abs(Wp).max(axis=2, keepdims=True) / q
    s[s == 0] = 1
    Wq = np.clip(np.round(Wp / s), -q - 1, q) * s
    return Wq.reshape(o, -1)[:, :i]

def sqnr(a, b):
    e = np.sum((a - b) ** 2)
    return 99.0 if e == 0 else 10 * math.log10(np.sum(a ** 2) / e)

MODES = [("INT8 per column", 8, None), ("INT4 per column", 4, None), ("INT4 g128", 4, 128), ("INT4 g64", 4, 64), ("INT4 g32", 4, 32)]
rows = []
t0 = time.time()
with safe_open(path, framework="numpy") as f:
    keys = [k for k in f.keys()]
    print(f"{len(keys)} tensors. First 15 names (to confirm the grouping rules):")
    for k in keys[:15]: print("   ", k)
    pref = {}
    for k in keys: pref[".".join(k.split(".")[:3])] = pref.get(".".join(k.split(".")[:3]), 0) + 1
    print("name prefix counts:", sorted(pref.items(), key=lambda x: -x[1])[:12])
    for k in keys:
        if not k.endswith("weight"): continue
        sh = f.get_slice(k).get_shape()
        if len(sh) != 2 or min(sh) < 64 or max(sh) > 100000: continue   # linear layers only (skip normalization / embedding tables)
        W = f.get_tensor(k).astype(np.float32)
        o, i = W.shape
        x = rng.standard_normal((i, 32)).astype(np.float32)
        out_ch = rng.choice(i, max(1, i // 100), replace=False); x[out_ch] *= 20     # about 1% outlier channels
        y = W @ x
        r = dict(name=k, comp=comp(k), kind=kind(k), out=o, inp=i)
        for nm, b, g in MODES:
            Wq = quant(W, b, g)
            r["w_" + nm] = sqnr(W, Wq); r["y_" + nm] = sqnr(y, Wq @ x)
        rows.append(r)
        if len(rows) % 50 == 0: print(f"  processed {len(rows)} linear layers, {time.time() - t0:.0f} s")

import csv
with open(out_csv, "w", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(f"\n{len(rows)} linear layers in total, results written to {out_csv}")
print("\nsingle-layer output SQNR (dB): median / worst layer per part  (rule of thumb: >= 30 dB essentially lossless, 20-30 dB depends on the task, < 20 dB risky)")
hdr = "part".ljust(12) + "".join(nm.rjust(18) for nm, _, _ in MODES)
print(hdr)
for c in ("vision SigLIP", "backbone Gemma", "action expert"):
    sel = [r for r in rows if r["comp"] == c]
    if not sel: continue
    line = f"{c} ({len(sel)})".ljust(12)
    for nm, _, _ in MODES:
        v = np.array([r["y_" + nm] for r in sel])
        line += f"{np.median(v):9.1f} / {v.min():5.1f}".rjust(18)
    print(line)
print("\nby layer type (all parts combined, median):")
for kd in sorted(set(r["kind"] for r in rows)):
    sel = [r for r in rows if r["kind"] == kd]
    print(f"  {kd:10s} ({len(sel):3d})" + "".join(f"{np.median([r['y_' + nm] for r in sel]):9.1f}" for nm, _, _ in MODES))
