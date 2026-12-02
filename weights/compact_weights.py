#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Compact a model's bf16 weights with the planes code (lossless), the way the wire codes a hidden state, into one file;
then read the file back and check every weight bit for bit against the model.

planes for bf16 (codec 4), one row of n weights (a row of a matrix; a bias is one row):
    [4][base][sign|fraction: n bytes][exponent tags: ceil(n/2) bytes, 4 bits each][escapes: 1 byte each]
    base: the window of 15 exponents [base, base+14] holding most of the row (as pick_base in wire_protocol.c);
    tag = e - base when it lies in 0..14, else 15 and the exponent follows in the escapes, in order.
    A row the code would not shrink goes as it is: [5][n x bf16] (codec 5).
The float32 planes (codec 1) spend 2 bytes a value on the fraction's low 16 bits; a bf16 weight has none, so this
form keeps the sign and the 7 fraction bits in one byte: 12 bits a value + the escapes.

File: b"PL16", uint32 tensor count; per tensor: uint16 name length, the name (UTF-8), uint8 ndim, ndim x uint32 shape,
then its rows in order.

    python3 weights/compact_weights.py ../ai-ml/models/Qwen2.5-1.5B-Instruct             # attention -> weights/<model>.self_attn.pl16
    python3 weights/compact_weights.py <model dir> --match ""                             # every tensor
    python3 weights/compact_weights.py <model dir> --decode weights/<file>.pl16           # read back and check only"""
import json, os, struct, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fixdelta_weights import tensors

def pick_base(e):
    """per row: the lowest b with the most exponents in [b, b+14] (e: R x n, 0..255)"""
    R = e.shape[0]; h = np.bincount((np.arange(R)[:, None] * 256 + e).ravel(), minlength=R * 256).reshape(R, 256)
    cs = np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(h, 1)], 1); win = cs[:, 15:257] - cs[:, 0:242]   # b = 0..241
    return win.argmax(1)

def encode_tensor(U):
    """uint16 bf16 weights (R x n) -> bytes of all its rows"""
    R, n = U.shape; e = ((U >> 7) & 0xFF).astype(np.int64); hi = (((U >> 8) & 0x80) | (U & 0x7F)).astype(np.uint8)
    base = pick_base(e); t = e - base[:, None]; tag = np.where((t >= 0) & (t <= 14), t, 15).astype(np.uint8)
    tp = tag if n % 2 == 0 else np.pad(tag, ((0, 0), (0, 1)))
    packed = (tp[:, 0::2] | (tp[:, 1::2] << 4)).astype(np.uint8); esc = tag == 15; out = []
    for r in range(R):
        x = e[r][esc[r]].astype(np.uint8)
        if 2 + n + packed.shape[1] + len(x) < 1 + 2 * n: out.append(bytes((4, int(base[r]))) + hi[r].tobytes() + packed[r].tobytes() + x.tobytes())
        else: out.append(b"\x05" + U[r].astype("<u2").tobytes())
    return b"".join(out)

def decode_rows(buf, o, R, n):
    """rows of one tensor from buf at offset o -> (uint16 R x n, new offset)"""
    U = np.empty((R, n), np.uint16); nt = (n + 1) // 2
    for r in range(R):
        c = buf[o]
        if c == 5: U[r] = np.frombuffer(buf, "<u2", n, o + 1); o += 1 + 2 * n; continue
        assert c == 4, f"codec {c}"
        base = buf[o + 1]; hi = np.frombuffer(buf, np.uint8, n, o + 2).astype(np.uint16); pk = np.frombuffer(buf, np.uint8, nt, o + 2 + n)
        tag = np.empty(2 * nt, np.uint8); tag[0::2] = pk & 15; tag[1::2] = pk >> 4; tag = tag[:n]; esc = tag == 15; k = int(esc.sum())
        e = tag.astype(np.uint16) + base; e[esc] = np.frombuffer(buf, np.uint8, k, o + 2 + n + nt)
        U[r] = ((hi & 0x80) << 8) | (e << 7) | (hi & 0x7F); o += 2 + n + nt + k
    return U, o

def write(path, match, dst):
    with open(dst, "wb") as f:
        items = list(tensors(path, match)); f.write(b"PL16" + struct.pack("<I", len(items))); raw = 0; rows = {4: 0, 5: 0}
        for name, U in items:
            nb = name.encode(); f.write(struct.pack("<H", len(nb)) + nb + struct.pack("<B", U.ndim) + struct.pack(f"<{U.ndim}I", *U.shape))
            body = encode_tensor(U.reshape(1, -1) if U.ndim == 1 else U); f.write(body); raw += 2 * U.size
    return raw

def check(path, match, src):
    buf = open(src, "rb").read(); assert buf[:4] == b"PL16"; T = struct.unpack_from("<I", buf, 4)[0]; o = 8; ref = dict(tensors(path, match)); n_w = 0
    for _ in range(T):
        k = struct.unpack_from("<H", buf, o)[0]; name = buf[o + 2:o + 2 + k].decode(); o += 2 + k; nd = buf[o]; shape = struct.unpack_from(f"<{nd}I", buf, o + 1); o += 1 + 4 * nd
        R, n = (1, shape[0]) if nd == 1 else shape
        U, o = decode_rows(buf, o, R, n)
        assert U.reshape(shape).tobytes() == ref[name].tobytes(), name; n_w += U.size
    assert o == len(buf) and len(ref) == T
    return T, n_w

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; path = args[0]
    match = sys.argv[sys.argv.index("--match") + 1] if "--match" in sys.argv else "self_attn"
    model = os.path.basename(os.path.normpath(path)); dst = os.path.join(HERE, f"{model}.{match.strip('.').replace('.', '_') or 'all'}.pl16")
    if "--decode" in sys.argv: dst = sys.argv[sys.argv.index("--decode") + 1]
    else:
        t = time.time(); raw = write(path, match, dst); te = time.time() - t; size = os.path.getsize(dst)
        print(f"{model} {match or 'all'}: {raw / 1e6:.2f} MB as bf16 -> {size / 1e6:.2f} MB planes ({size / raw * 100:.2f}%), {dst} ({te:.1f} s)")
    t = time.time(); T, n_w = check(path, match, dst)
    print(f"read back: {T} tensors, {n_w:,} weights, all identical to the model bit for bit ({time.time() - t:.1f} s)")

if __name__ == "__main__":
    main()
