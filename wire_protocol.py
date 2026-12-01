#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""The wire protocol for hidden states between split workers, for any model (wire_protocol.c has the byte layout):
codec 0 raw float32, codec 1 planes (lossless, bit for bit; the exponent base chosen per token; codec 3 bf16, 2 bytes
a value, when the values are bf16 numbers), codec 2 fixed12
(the value rounded to `dec` decimals, 12-bit packing with escapes; lossy). Every token says how it is coded, so a
receiver needs no settings. A message: C (uint16), C token sizes (uint32), the tokens.

    from wire_protocol import encode, decode
    msg = encode(X, ("planes",))            # X: C x n float32; ("raw",) | ("planes",) | ("fixed12", dec)
    Y = decode(msg, n)                      # C x n float32
The C code: prebuilt in lib/ for macOS on Apple Silicon and Linux on x86-64; elsewhere built once on first use
(build/, -O3 -march=native; needs a C compiler)."""
import ctypes, os, platform, struct, subprocess
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
_lib = None
def _bind(L):
    P = ctypes.c_void_p
    L.wp_planes_encode.argtypes = [P, ctypes.c_int, P]; L.wp_planes_encode.restype = ctypes.c_size_t
    L.wp_fixed12_encode.argtypes = [P, ctypes.c_int, ctypes.c_int, P, P]; L.wp_fixed12_encode.restype = ctypes.c_size_t
    L.wp_decode.argtypes = [P, ctypes.c_size_t, ctypes.c_int, P]; L.wp_decode.restype = ctypes.c_int
    return L
def lib():
    """the C codec: the prebuilt library for this platform (lib/wire_protocol_<system>_<machine>.so: Darwin_arm64,
    Linux_x86_64), else built here once (build/, -O3 -march=native) from wire_protocol.c"""
    global _lib
    if _lib is None:
        tag = f"{platform.system()}_{platform.machine()}".replace("amd64", "x86_64").replace("AMD64", "x86_64")
        pre = os.path.join(HERE, "lib", f"wire_protocol_{tag}.so")
        if os.path.exists(pre):
            try: _lib = _bind(ctypes.CDLL(pre)); return _lib
            except OSError: pass                                                 # not loadable here (another libc): build it
        so = os.path.join(HERE, "build", f"wire_protocol_{tag}.so"); src = os.path.join(HERE, "wire_protocol.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            os.makedirs(os.path.dirname(so), exist_ok=True)
            subprocess.run(["cc", "-std=c11", "-O3", "-mcpu=native" if platform.machine() == "arm64" else "-march=native", "-shared", "-fPIC", "-o", so, src, "-lm"], check=True, capture_output=True)
        _lib = _bind(ctypes.CDLL(so))
    return _lib

def encode(X, cfg):
    """X: C x n float32 -> message; cfg ("raw",) | ("planes",) | ("fixed12", dec)"""
    X = np.ascontiguousarray(np.asarray(X, np.float32)); X = X.reshape(-1, X.shape[-1]); C, n = X.shape; L = lib()
    out = np.empty(C * (1 + 4 * n), np.uint8); code = np.empty(n, np.int32); sizes = np.empty(C, np.uint32); o = 0
    for c in range(C):
        xp = X[c].ctypes.data; op = out.ctypes.data + o
        if cfg[0] == "planes": k = L.wp_planes_encode(xp, n, op)
        elif cfg[0] == "fixed12": k = L.wp_fixed12_encode(xp, n, int(cfg[1]), op, code.ctypes.data)
        else: out[o] = 0; out[o + 1:o + 1 + 4 * n] = X[c].view(np.uint8); k = 1 + 4 * n
        sizes[c] = k; o += k
    return struct.pack("<H", C) + sizes.tobytes() + out[:o].tobytes()

def decode(msg, n):
    """message -> C x n float32 (each token as it was coded)"""
    C = struct.unpack_from("<H", msg)[0]; sizes = np.frombuffer(msg, np.uint32, C, 2); o = 2 + 4 * C; L = lib()
    buf = np.frombuffer(msg, np.uint8); X = np.empty((C, n), np.float32)
    for c in range(C):
        if not L.wp_decode(buf.ctypes.data + o, int(sizes[c]), n, X[c].ctypes.data): raise ValueError(f"token {c}: inconsistent code")
        o += int(sizes[c])
    return X

def split(msg, counts):
    """one message of many tokens -> one message a job (counts = tokens of each job, in order)"""
    C = struct.unpack_from("<H", msg)[0]; sz = np.frombuffer(msg, np.uint32, C, 2); o = 2 + 4 * C; out = []; a = 0
    for k in counts:
        s = sz[a:a + k]; nb = int(s.astype(np.int64).sum()); out.append(struct.pack("<H", k) + s.tobytes() + msg[o:o + nb]); o += nb; a += k
    return out

if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    for n in (896, 1536, 2560, 5120, 7168, 1000):
        X = (rng.standard_normal((16, n)) * 0.6).astype(np.float32); X[:, 3] = 250.0; X[0, 10] = np.float32(-0.0); X[1, 11] = np.float32(1e-42); X[2, 12] = np.inf; X[3, 13] = np.nan
        m = encode(X, ("planes",)); Y = decode(m, n); exact = np.array_equal(X.view(np.uint32), Y.view(np.uint32))
        m3 = encode(np.nan_to_num(X, posinf=0), ("fixed12", 3)); Y3 = decode(m3, n)
        t = time.perf_counter(); [decode(encode(X[:1], ("planes",)), n) for _ in range(200)]; tp = (time.perf_counter() - t) / 200
        Xb = (X.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32); mb = encode(Xb, ("planes",)); bexact = np.array_equal(Xb.view(np.uint32), decode(mb, n).view(np.uint32))
        print(f"   bf16 values: {(len(mb) - 2 - 64) / 16:,.0f} bytes a token, bit for bit {bexact}")
        print(f"n {n}: planes {(len(m) - 2 - 64) / 16:,.0f} bytes a token (raw {4 * n + 1:,}), bit for bit {exact}; fixed12 at 3 decimals {(len(m3) - 2 - 64) / 16:,.0f} bytes, "
              f"max error {np.abs(Y3 - np.nan_to_num(X, posinf=0)).max():.1e}; planes coded + decoded {tp * 1e6:.0f} us a token")
