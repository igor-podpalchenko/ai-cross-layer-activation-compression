#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""The compressed.out container (shared by compress.py, decompress.py and verify.py).

    header   b"MLPC", version (uint16, 1), entries (uint32)
    entry    name length (uint16), name (UTF-8), rows (uint32), dim (uint32), codec (uint8: 0 raw, 1 planes,
             2 fixed12), decimals (uint8), CRC32 of the original bytes (uint32), messages (uint32),
             then each message: length (uint64) and its bytes
A message is the wire protocol's (wire_protocol.py): C rows (uint16), C row sizes (uint32), the rows, each coded and
self-described (raw float32, lossless planes, lossless bf16, or fixed12). Little-endian throughout."""
import os, struct, zlib
import numpy as np
from wire_protocol import encode, decode

MAGIC, VERSION = b"MLPC", 1
CODECS = {"raw": 0, "planes": 1, "fixed12": 2}; NAMES = {v: k for k, v in CODECS.items()}
CHUNK = 65535                                                                     # rows a message (its row count is a uint16)

def find_dim(path, default=None):
    """the vector size of a .f32 file: from manifest.json beside it (capture_activations.py), else default"""
    man = os.path.join(os.path.dirname(os.path.abspath(path)), "manifest.json")
    if os.path.exists(man):
        import json
        m = json.load(open(man))
        for f in m.get("files", []):
            if f.get("file") == os.path.basename(path): return int(f["shape"][-1])
        if m.get("hidden_size"): return int(m["hidden_size"])
    if default: return int(default)
    raise ValueError(f"{path}: the vector size is unknown (no manifest.json beside it): give --dim")

def inputs(paths):
    """files, or every *.f32 in a directory, sorted"""
    out = []
    for p in paths:
        if os.path.isdir(p): out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.endswith(".f32"))
        else: out.append(p)
    return out

def write(out_path, items, codec="planes", decimals=3):
    """items: [(name, float32 array (rows, dim))] -> compressed.out; returns the bytes written"""
    cfg = ("fixed12", decimals) if codec == "fixed12" else (codec,)
    with open(out_path, "wb") as f:
        f.write(MAGIC + struct.pack("<HI", VERSION, len(items)))
        for name, X in items:
            X = np.ascontiguousarray(X, "<f4"); rows, dim = X.shape; nm = name.encode()
            msgs = [encode(X[a:a + CHUNK], cfg) if codec != "raw" else _raw(X[a:a + CHUNK]) for a in range(0, rows, CHUNK)]
            f.write(struct.pack("<H", len(nm)) + nm + struct.pack("<IIBBII", rows, dim, CODECS[codec], decimals if codec == "fixed12" else 0, zlib.crc32(X.tobytes()), len(msgs)))
            for m in msgs: f.write(struct.pack("<Q", len(m)) + m)
    return os.path.getsize(out_path)

def _raw(X):
    return encode(X, ("raw",))

def read(path):
    """compressed.out -> [dict(name, rows, dim, codec, decimals, crc, data=float32 array (rows, dim), bytes)]"""
    b = open(path, "rb").read()
    if b[:4] != MAGIC: raise ValueError(f"{path}: not an MLPC file")
    ver, n = struct.unpack_from("<HI", b, 4); o = 10
    if ver != VERSION: raise ValueError(f"{path}: version {ver}, this reader knows {VERSION}")
    out = []
    for _ in range(n):
        k = struct.unpack_from("<H", b, o)[0]; o += 2; name = b[o:o + k].decode(); o += k
        rows, dim, codec, dec, crc, nm = struct.unpack_from("<IIBBII", b, o); o += struct.calcsize("<IIBBII"); start = o; parts = []
        for _ in range(nm):
            L = struct.unpack_from("<Q", b, o)[0]; o += 8; parts.append(decode(b[o:o + L], dim)); o += L
        X = np.concatenate(parts) if parts else np.empty((0, dim), np.float32)
        if X.shape != (rows, dim): raise ValueError(f"{name}: decoded {X.shape}, expected {(rows, dim)}")
        out.append(dict(name=name, rows=rows, dim=dim, codec=NAMES[codec], decimals=dec, crc=crc, data=X, bytes=o - start))
    return out
