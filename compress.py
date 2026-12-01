#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Compress raw float32 activation files (capture_activations.py's samples) into one file, compressed.out.

    python3 compress.py best-results                              # every *.f32 in best-results/ -> best-results.compressed.out (lossless planes)
    python3 compress.py best-results-fixed12 --codec fixed12      # -> best-results-fixed12.compressed.out
    python3 compress.py samples/boundary_14.f32 -o b14.out        # one file
    python3 compress.py samples --codec fixed12 --decimals 3      # lossy: each value rounded to 3 decimals
    python3 compress.py data.f32 --dim 4096                       # a file without manifest.json beside it

Codecs (wire_protocol.c; every row says how it was coded):
  planes   lossless, bit for bit (default): the float32 split into its low 16 fraction bits, 7 high bits + sign, and a
           4-bit exponent tag against a base chosen per row; a row of bfloat16 numbers goes as bf16 (2 bytes a value)
  fixed12  lossy: values rounded to --decimals, 12-bit packed codes with escapes (the first value of a row exact)
  raw      no compression (a reference)
The vector size of each file comes from manifest.json beside it, else --dim."""
import argparse, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mlpc_format import write, inputs, find_dim

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".f32 files or directories of them"); ap.add_argument("-o", "--out", default=None, help="default: <folder>.compressed.out beside the folder, else ./compressed.out")
    ap.add_argument("--codec", choices=["planes", "fixed12", "raw"], default="planes"); ap.add_argument("--decimals", type=int, default=3); ap.add_argument("--dim", type=int, default=None)
    A = ap.parse_args(); t0 = time.time(); items = []; raw = 0
    if A.out is None: A.out = os.path.normpath(A.inputs[0]) + ".compressed.out" if len(A.inputs) == 1 and os.path.isdir(A.inputs[0]) else "compressed.out"
    for p in inputs(A.inputs):
        dim = find_dim(p, A.dim); X = np.fromfile(p, "<f4")
        if X.size % dim: raise ValueError(f"{p}: {X.size} values do not divide into rows of {dim}")
        items.append((os.path.basename(p), X.reshape(-1, dim))); raw += X.nbytes
    if not items: sys.exit("no input files")
    size = write(A.out, items, A.codec, A.decimals); dt = time.time() - t0
    print(f"{len(items)} file(s), {sum(x.shape[0] for _, x in items):,} rows, {raw:,} bytes -> {A.out}: {size:,} bytes ({size / raw * 100:.1f}%, {raw / size:.3f}x), "
          f"codec {A.codec}{f' {A.decimals} decimals' if A.codec == 'fixed12' else ''}, {dt:.2f} s ({raw / 1e6 / max(dt, 1e-9):.0f} MB/s)")

if __name__ == "__main__":
    main()
