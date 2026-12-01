#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Check compressed.out against the original files: decompress it in memory and compare every value.

    python3 verify.py best-results                         # best-results.compressed.out against best-results/*.f32
    python3 verify.py best-results --compressed b14.out
    python3 verify.py best-results --against restored/best-results     # two folders of .f32 files (decompress.py's output)

Lossless (planes, raw): every file must come back bit for bit (CRC32 and every 32-bit word).
fixed12: every value must be within half a unit of the last decimal (0.5 x 10^-d) of the original, plus float32
rounding; the first value of each row exactly. Prints per file: values, bit-exact values, the largest error, the size,
and the result; exit code 0 when every file passes."""
import argparse, os, sys, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mlpc_format import read, inputs, find_dim

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("originals", nargs="+", help="the original .f32 files or directories"); ap.add_argument("--compressed", default=None, help="default: <folder>.compressed.out for one folder of originals, else ./compressed.out")
    ap.add_argument("--against", default=None, help="instead of compressed.out: a directory of restored .f32 files to compare"); ap.add_argument("--dim", type=int, default=None)
    A = ap.parse_args()
    if A.compressed is None:                                                      # one folder: its <folder>.compressed.out
        one = len(A.originals) == 1 and os.path.isdir(A.originals[0])
        A.compressed = os.path.normpath(A.originals[0]) + ".compressed.out" if one else "compressed.out"
    orig = {os.path.basename(p): p for p in inputs(A.originals)}
    if A.against:                                                                # two folders of raw files
        got = {}
        for p in inputs([A.against]):
            dim = find_dim(orig.get(os.path.basename(p), p), A.dim); got[os.path.basename(p)] = dict(data=np.fromfile(p, "<f4").reshape(-1, dim), codec="?", decimals=0, bytes=os.path.getsize(p))
        size = None
    else:
        ents = read(A.compressed); got = {e["name"]: e for e in ents}; size = os.path.getsize(A.compressed)
    ok_all = True; raw_total = 0
    print(f"{'file':<22} {'values':>9} {'bit-exact':>10} {'largest error':>14}  result")
    for name, path in sorted(orig.items()):
        if name not in got: print(f"{name:<22} missing from the compressed file"); ok_all = False; continue
        e = got[name]; X = np.fromfile(path, "<f4").reshape(e["data"].shape) if np.fromfile(path, "<f4").size == e["data"].size else None
        if X is None: print(f"{name:<22} size differs"); ok_all = False; continue
        raw_total += X.nbytes; Y = e["data"]
        exact = int((X.view(np.uint32) == Y.view(np.uint32)).sum()); err = float(np.nanmax(np.abs(X.astype(np.float64) - Y.astype(np.float64)))) if X.size else 0.0
        if e["codec"] in ("planes", "raw") or (A.against and exact == X.size):
            ok = exact == X.size and ("crc" not in e or zlib.crc32(X.tobytes()) == e["crc"]); why = "bit for bit" if ok else "NOT bit for bit"
        else:
            tol = 0.5 * 10.0 ** -e["decimals"] + np.abs(X.astype(np.float64)) * 2.0 ** -23 + 1e-12
            ok = bool(np.all(np.abs(X.astype(np.float64) - Y.astype(np.float64)) <= tol) and np.array_equal(X[:, 0].view(np.uint32), Y[:, 0].view(np.uint32)))
            why = f"within 0.5e-{e['decimals']}" if ok else f"ERROR above 0.5e-{e['decimals']}"
        ok_all &= ok
        print(f"{name:<22} {X.size:>9,} {exact:>10,} {err:>14.3g}  {'pass' if ok else 'FAIL'}: {why}")
    if size: print(f"\n{len(orig)} file(s), {raw_total:,} bytes raw, {size:,} bytes compressed ({size / raw_total * 100:.1f}%, {raw_total / size:.3f}x): {'ALL PASS' if ok_all else 'FAILED'}")
    else: print(f"\n{len(orig)} file(s): {'ALL PASS' if ok_all else 'FAILED'}")
    sys.exit(0 if ok_all else 1)

if __name__ == "__main__":
    main()
