#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Restore the raw float32 files from compressed.out (made by compress.py), under their own names.

    python3 decompress.py best-results                     # best-results.compressed.out -> restored/best-results/
    python3 decompress.py worst-results.compressed.out     # the same, naming the file
    python3 decompress.py b14.out -o somewhere/

Each file comes back as little-endian float32, C order, the same shape as before: bit for bit with the lossless
codec (planes), rounded to the decimals with fixed12."""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mlpc_format import read

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default="compressed.out", help="a .compressed.out file, or a folder (its <folder>.compressed.out)"); ap.add_argument("-o", "--out", default=None, help="default: restored/<name>/ beside the compressed file")
    A = ap.parse_args(); t0 = time.time(); total = 0
    if os.path.isdir(A.input): A.input = os.path.normpath(A.input) + ".compressed.out"          # a folder: its <folder>.compressed.out
    if A.out is None:                                                             # restored/<name>/ beside the compressed file
        base = os.path.basename(A.input); name = base[:-len(".compressed.out")] if base.endswith(".compressed.out") else os.path.splitext(base)[0]
        A.out = os.path.join(os.path.dirname(os.path.abspath(A.input)), "restored", name)
    os.makedirs(A.out, exist_ok=True)
    entries = read(A.input)
    for e in entries:
        path = os.path.join(A.out, e["name"]); e["data"].astype("<f4").tofile(path); total += e["data"].nbytes
    dt = time.time() - t0
    print(f"{A.input}: {len(entries)} file(s), {sum(e['rows'] for e in entries):,} rows -> {os.path.relpath(A.out)}/: {total:,} bytes, codec {entries[0]['codec'] if entries else '-'}, {dt:.2f} s")

if __name__ == "__main__":
    main()
