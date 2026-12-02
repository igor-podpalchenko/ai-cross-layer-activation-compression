#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""The fixdelta code applied to a model's weights instead of its hidden states: every row of a weight matrix is coded
the way the wire codes a token.

fixdelta, one row of D values (D a multiple of 64):
    x_0 as float32 (4 bytes), the decimals d (1 byte), one width byte for each block of 64,
    then the codes: c_0 = 0, c_i = r_i - r_{i-1} with r_i = round(x_i * 10^d) (round half to even),
    each block of 64 in the narrowest signed integer that holds it (1, 2 or 4 bytes).
    A row whose code is not smaller than D float32 values goes raw (d = 0xFF, then D float32).
    Decoded: r_i = round(x_0 * 10^d) + c_1 + ... + c_i, x_i = r_i / 10^d (float32), x_0 exact.
The same layout with c_i = r_i ("fixed") or c_i = round((x_i - x_0) * 10^d) ("firstref").

The weights are bf16, so a decoded value is rounded back to bf16 (nearest, ties to even) and compared with the stored
one: "exact" is the share of weights that come back bit for bit. fixdelta itself is lossy (each value moves by at most
0.5 x 10^-d before that rounding). The lossless variant, fixdelta + escapes, adds to every row a 2-byte count and,
for every weight that does not come back exact, its index (2 bytes) and its bf16 value (2 bytes).

    python3 weights/fixdelta_weights.py ../ai-ml/models/Qwen2.5-1.5B-Instruct                  # attention (self_attn)
    python3 weights/fixdelta_weights.py <model dir> --match mlp.         # tensors whose name contains the text
    python3 weights/fixdelta_weights.py <model dir> --decimals 2,3,4     # default 1-6
Writes weights/fixdelta_<match>.json."""
import json, os, struct, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MODES = {"fixdelta": 1, "fixed": 0, "firstref": 2}

def tensors(path, match):
    """(name, uint16 array) for every bf16 tensor whose name contains match"""
    f = os.path.join(path, "model.safetensors") if os.path.isdir(path) else path
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]; head = json.loads(fh.read(n)); base = 8 + n
    data = np.memmap(f, np.uint8, "r")
    for k, v in head.items():
        if k == "__metadata__" or match not in k: continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        a, b = v["data_offsets"]; yield k, np.frombuffer(data[base + a:base + b], "<u2").reshape(v["shape"])

def bf16_to_f32(u): return (u.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(x):
    """float32 -> bf16 bits, round to nearest, ties to even (as torch does)"""
    u = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def code_rows(X, d, mode):
    """fixdelta / fixed / firstref of every row of X (R x D float32): bytes of each row, decoded rows"""
    R, D = X.shape; NB = D // 64; sc = 10.0 ** d; x64 = X.astype(np.float64)
    r = np.rint(x64 * sc).astype(np.int64)
    if mode == 2: code = np.rint((x64 - x64[:, :1]) * sc).astype(np.int64)
    elif mode == 1: code = np.diff(r, axis=1, prepend=r[:, :1])
    else: code = r.copy()
    code[:, 0] = 0
    m = np.abs(code).reshape(R, NB, 64).max(2)
    w = np.where(m <= 127, 1, np.where(m <= 32767, 2, np.where(m <= 2 ** 31 - 1, 4, 99)))
    size = 5 + NB + 64 * w.sum(1); raw = size >= 5 + 4 * D; size = np.where(raw, 5 + 4 * D, size)
    if mode == 1: Y = ((np.cumsum(code, axis=1) + np.rint(x64[:, :1] * sc).astype(np.int64)) / sc).astype(np.float32)
    elif mode == 2: Y = (x64[:, :1] + code / sc).astype(np.float32)
    else: Y = (code / sc).astype(np.float32)
    Y[:, 0] = X[:, 0]; Y[raw] = X[raw]
    return size, Y

def encode_row(x, d, mode):
    """the bytes of one row, as the wire codec writes them (used to check code_rows' sizes)"""
    D = len(x); NB = D // 64; sc = 10.0 ** d; x64 = x.astype(np.float64)
    if mode == 2: code = np.rint((x64 - x64[0]) * sc).astype(np.int64)
    else: r = np.rint(x64 * sc).astype(np.int64); code = np.diff(r, prepend=r[:1]) if mode == 1 else r.copy()
    code[0] = 0; cb = code.reshape(NB, 64); m = np.abs(cb).max(1); w = np.where(m <= 127, 1, np.where(m <= 32767, 2, 4))
    if 5 + NB + 64 * int(w.sum()) >= 5 + 4 * D: return struct.pack("<fB", float(x[0]), 0xFF) + x.astype(np.float32).tobytes()
    W = {1: np.int8, 2: np.int16, 4: np.int32}
    return struct.pack("<fB", float(x[0]), d) + w.astype(np.uint8).tobytes() + b"".join(cb[b].astype(W[int(w[b])]).tobytes() for b in range(NB))

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; path = args[0]
    match = sys.argv[sys.argv.index("--match") + 1] if "--match" in sys.argv else "self_attn"
    decs = [int(v) for v in sys.argv[sys.argv.index("--decimals") + 1].split(",")] if "--decimals" in sys.argv else [1, 2, 3, 4, 5, 6]
    tot = {}; count = 0; bf16_bytes = 0; checked = 0; sq = {}; ref = 0.0
    for name, U in tensors(path, match):
        U2 = U.reshape(1, -1) if U.ndim == 1 else U; R, D = U2.shape
        if D % 64: U2 = np.pad(U2, ((0, 0), (0, -D % 64))); D = U2.shape[1]          # biases of 256 / 1536 are already whole blocks
        X = bf16_to_f32(U2); count += U.size; bf16_bytes += 2 * U.size; ref += float((X.astype(np.float64) ** 2).sum())
        for mname, mode in MODES.items():
            for d in decs:
                size, Y = code_rows(X, d, mode)
                if not checked and mode == 1 and d == 3:                                 # the vectorised sizes against the row-by-row writer
                    assert all(len(encode_row(X[i], d, mode)) == size[i] for i in range(min(R, 64))); checked = 1
                miss = f32_to_bf16(Y) != U2; nmiss = miss.sum(1)
                k = (mname, d); t = tot.setdefault(k, dict(bytes=0, exact=0, max_err=0.0, escapes_bytes=0, raw_rows=0))
                t["bytes"] += int(size.sum()); t["exact"] += int((~miss).sum()); t["raw_rows"] += int((size == 5 + 4 * D).sum())
                t["escapes_bytes"] += int(size.sum() + 2 * R + 4 * nmiss.sum())
                err = np.abs(Y.astype(np.float64) - X); t["max_err"] = max(t["max_err"], float(err.max()))
                sq[k] = sq.get(k, 0.0) + float((err ** 2).sum())
        print(f"{name:45s} {str(tuple(U.shape)):14s} " + "  ".join(f"fixdelta d={d}: {tot[('fixdelta', d)]['exact'] / count * 100:5.1f}% exact" for d in (3, 5) if d in decs), flush=True)
    print(f"\n{match}: {count:,} weights, {bf16_bytes / 1e6:.1f} MB as bf16 ({2 * bf16_bytes / 1e6:.1f} MB as float32)")
    print(f"{'code':9s} {'d':>2s} {'MB':>8s} {'% of bf16':>10s} {'exact bf16':>11s} {'max error':>10s} {'rel. RMS':>9s}   lossless (+ escapes): MB, % of bf16")
    out = []
    for (mname, d), t in tot.items():
        rr = dict(code=mname, decimals=d, bytes=t["bytes"], pct_bf16=t["bytes"] / bf16_bytes * 100, exact=t["exact"] / count, max_err=t["max_err"],
                  rel_rms=(sq[(mname, d)] / ref) ** 0.5, raw_rows=t["raw_rows"], lossless_bytes=t["escapes_bytes"], lossless_pct_bf16=t["escapes_bytes"] / bf16_bytes * 100)
        out.append(rr)
        print(f"{mname:9s} {d:2d} {t['bytes'] / 1e6:8.1f} {rr['pct_bf16']:9.1f}% {rr['exact'] * 100:10.2f}% {t['max_err']:10.1e} {rr['rel_rms']:9.2e}   {t['escapes_bytes'] / 1e6:7.1f}  {rr['lossless_pct_bf16']:6.1f}%")
    best = min(out, key=lambda r: r["lossless_bytes"])
    print(f"\nbest lossless: {best['code']} at {best['decimals']} decimals + escapes, {best['lossless_bytes'] / 1e6:.1f} MB = {best['lossless_pct_bf16']:.1f}% of bf16")
    dst = os.path.join(HERE, f"fixdelta_{match.strip('.').replace('.', '_') or 'all'}.json")
    json.dump(dict(model=os.path.basename(os.path.normpath(path)), match=match, weights=count, bf16_bytes=bf16_bytes, results=out), open(dst, "w"), indent=1)
    print("->", dst)

if __name__ == "__main__":
    main()
