#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Lossless compression of a model's weights (bf16 safetensors), measured tensor by tensor and summed.

    python3 weights/weights_lossless.py ../ai-ml/models/Qwen2.5-1.5B-Instruct               # attention: q/k/v/o weights + biases
    python3 weights/weights_lossless.py <model dir> --match mlp.  # any substring of the tensor names
    python3 weights/weights_lossless.py <model dir> --match ""    # every tensor

A bf16 value: sign s (1 bit), exponent e (8 bits), fraction m (7 bits). Methods (bytes, everything a decoder needs counted):
  zstd / xz              zstd -19, xz -9e on the tensor's bytes as stored
  split + zstd           exponent bytes and sign|fraction bytes as two streams (ZipNN-style), zstd -19 on each
  Huffman exp            a Huffman code for the exponent (table: 256 lengths) + sign and fraction as they are (8 bits);
                         a real prefix code, encoded and decoded bit for bit on a slice of every tensor
  Huffman 16             a Huffman code for the whole 16-bit value (table: 3 bytes a symbol used)
  adaptive(...)          an adaptive arithmetic coder (Krichevsky-Trofimov counts, no table sent): its exact code length,
                         which does not depend on the order of the values. Contexts:
     e                   exponent, then sign|fraction given the exponent
     e|row, e|col        the exponent given its row (output unit) or column (input unit), then sign|fraction given the exponent
     e|prev              the exponent given the previous exponent in the same row
     e|prev,row          the exponent given its row and the previous exponent (4 buckets around the median)
     v|row, v|col        the whole 16-bit value given its row or column"""
import json, os, struct, subprocess, sys, heapq
import numpy as np
from math import lgamma

def tensors(path, match):
    f = os.path.join(path, "model.safetensors") if os.path.isdir(path) else path
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; head = json.loads(fh.read(n)); base = 8 + n
    data = np.memmap(f, np.uint8, "r")
    for k, v in head.items():
        if k == "__metadata__" or match not in k: continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        a, b = v["data_offsets"]; yield k, np.frombuffer(data[base + a:base + b], "<u2").reshape(v["shape"])

def compress(buf, tool):
    cmd = {"zstd": ["zstd", "-19", "-T0", "-c", "-q"], "xz": ["xz", "-9e", "-T0", "-c", "-q"]}[tool]
    return len(subprocess.run(cmd, input=buf, capture_output=True, check=True).stdout)

def huffman_lengths(cnt):
    """Huffman code lengths for symbols with counts cnt (> 0)"""
    k = len(cnt)
    if k == 1: return np.ones(1, np.int64)
    h = [(int(c), i) for i, c in enumerate(cnt)]; heapq.heapify(h); nxt = k; parent = np.zeros(2 * k - 1, np.int64)
    while len(h) > 1:
        a, i = heapq.heappop(h); b, j = heapq.heappop(h); parent[i] = parent[j] = nxt; heapq.heappush(h, (a + b, nxt)); nxt += 1
    depth = np.zeros(2 * k - 1, np.int64)
    for node in range(2 * k - 3, -1, -1): depth[node] = depth[parent[node]] + 1
    return depth[:k]

def huffman_roundtrip(sym, L, nsym):
    """encode the symbols with canonical codes of lengths L, decode, compare; returns the bits"""
    order = sorted((i for i in range(nsym) if L[i] > 0), key=lambda i: (L[i], i)); code = {}; c = 0; prev = 0
    for i in order: c <<= int(L[i] - prev); prev = L[i]; code[i] = format(c, f"0{int(L[i])}b"); c += 1
    bits = "".join(code[s] for s in sym.tolist()); inv = {v: k for k, v in code.items()}; out = []; o = 0
    while o < len(bits):
        j = o + 1
        while bits[o:j] not in inv: j += 1
        out.append(inv[bits[o:j]]); o = j
    assert out == sym.tolist(); return len(bits)

def kt_bits(ctx, sym, K):
    """exact code length (bits) of an adaptive arithmetic coder with KT (add-1/2) counts per context over the symbols
    that context uses, plus which symbols those are (log2 C(K, k) + log2 K bits a context)"""
    from scipy.special import gammaln
    u, cnt = np.unique(ctx.astype(np.int64) * K + sym, return_counts=True); c = u // K
    starts = np.r_[0, np.flatnonzero(np.diff(c)) + 1]
    sums = np.add.reduceat(gammaln(cnt + 0.5) - gammaln(0.5), starts); N = np.add.reduceat(cnt, starts); k = np.diff(np.r_[starts, len(c)]).astype(float)
    data = (gammaln(N + k / 2) - gammaln(k / 2) - sums).sum() / np.log(2)
    table = ((gammaln(K + 1) - gammaln(k + 1) - gammaln(K - k + 1)) / np.log(2) + np.log2(K)).sum()
    return data + table

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; path = args[0]
    match = sys.argv[sys.argv.index("--match") + 1] if "--match" in sys.argv else "self_attn"
    keys = ["raw", "zstd", "xz", "split + zstd", "Huffman exp", "Huffman 16", "adaptive e", "adaptive e|row", "adaptive e|col", "adaptive e|prev", "adaptive e|prev,row", "adaptive v|row", "adaptive v|col"]
    T = {k: 0.0 for k in keys}; by_kind = {}; checked = 0; count = 0; H = {"exp": 0.0, "sm|e": 0.0}
    for name, W in tensors(path, match):
        u = W.reshape(-1); N = u.size; count += N; r = {}
        e = ((u >> 7) & 0xFF).astype(np.int64); sm = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.int64)
        r["raw"] = 2 * N; raw = u.tobytes(); r["zstd"] = compress(raw, "zstd"); r["xz"] = compress(raw, "xz")
        r["split + zstd"] = compress(e.astype(np.uint8).tobytes(), "zstd") + compress(sm.astype(np.uint8).tobytes(), "zstd")
        ec = np.bincount(e, minlength=256); used = np.flatnonzero(ec); Le = np.zeros(256, np.int64); Le[used] = huffman_lengths(ec[used])
        r["Huffman exp"] = ((Le[e].sum() + 8 * N) + 7) // 8 + 256
        if N >= 4096:                                                            # a real round trip on a slice
            s = e[:20000]; assert huffman_roundtrip(s, Le, 256) == Le[s].sum(); checked += 1
        vs, vc = np.unique(u, return_counts=True); Lv = huffman_lengths(vc); r["Huffman 16"] = ((Lv * vc).sum() + 7) // 8 + 3 * len(vs)
        p = ec[used] / N; H["exp"] += -(ec[used] * np.log2(p)).sum()
        rows = np.repeat(np.arange(W.shape[0]), W.size // W.shape[0]) if W.ndim == 2 else np.zeros(N, np.int64)
        cols = np.tile(np.arange(W.shape[1]), W.shape[0]) if W.ndim == 2 else np.zeros(N, np.int64)
        sm_e = kt_bits(e, sm, 256)
        r["adaptive e"] = (kt_bits(np.zeros(N, np.int64), e, 256) + sm_e) / 8
        r["adaptive e|row"] = (kt_bits(rows, e, 256) + sm_e) / 8; r["adaptive e|col"] = (kt_bits(cols, e, 256) + sm_e) / 8
        prev = np.r_[0, e[:-1]]
        if W.ndim == 2: prev[cols == 0] = 0                                       # the previous value in the same row
        r["adaptive e|prev"] = (kt_bits(prev, e, 256) + sm_e) / 8
        r["adaptive e|prev,row"] = (kt_bits(rows * 4 + np.clip(prev - np.median(e) + 2, 0, 3).astype(np.int64), e, 256) + sm_e) / 8
        r["adaptive v|row"] = kt_bits(rows, u.astype(np.int64), 65536) / 8; r["adaptive v|col"] = kt_bits(cols, u.astype(np.int64), 65536) / 8
        H["sm|e"] += sm_e
        kind = name.split(".")[-2] + "." + name.split(".")[-1]
        for k in keys: T[k] += r[k]; by_kind.setdefault(kind, {kk: 0.0 for kk in keys}); by_kind[kind][k] += r[k]
        print(f"{name:45s} {N:>9,}  " + "  ".join(f"{k} {r[k] / r['raw'] * 100:5.1f}%" for k in ("zstd", "split + zstd", "Huffman exp", "adaptive e|col", "adaptive v|col")), flush=True)
    print(f"\n{match or 'all'}: {count:,} values, {T['raw'] / 1e6:.1f} MB as bf16; Huffman round trips checked on {checked} tensors")
    print(f"exponent entropy {H['exp'] / count:.3f} bits a value (of 8), sign+fraction given the exponent {H['sm|e'] / count:.3f} (of 8)")
    print(f"{'method':18s} {'MB':>8s} {'% of bf16':>10s} {'bits a value':>13s}")
    for k in keys: print(f"{k:18s} {T[k] / 1e6:8.2f} {T[k] / T['raw'] * 100:9.2f}% {T[k] * 8 / count:13.3f}")
    print("\nby tensor kind (% of bf16):")
    for kind, d in sorted(by_kind.items()): print(f"   {kind:18s} " + "  ".join(f"{k} {d[k] / d['raw'] * 100:5.1f}%" for k in ("zstd", "Huffman exp", "adaptive e|row", "adaptive e|col", "adaptive v|col")))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"weights_lossless_{(match or 'all').strip('.').replace('.', '_')}.json")
    json.dump(dict(model=os.path.basename(os.path.normpath(path)), match=match, values=count, total=T, by_kind=by_kind, entropy=dict(exp=H["exp"] / count, sm_given_e=H["sm|e"] / count)), open(out, "w"), indent=1)
    print("->", out)

if __name__ == "__main__":
    main()
