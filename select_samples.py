#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Rank the samples by how well they compress, and keep the best and the worst.

A sample is one token position with its vector at every layer boundary (capture_activations.py: boundary_XX.f32,
each (samples, n)). Each sample's vectors (all boundaries) are coded with the protocol's codec (default: lossless
planes) and its compressed size summed; the --keep samples with the smallest size go to best-results/, the --keep with
the largest to worst-results/, in the same format as the samples (boundary_XX.f32 (keep, n) + manifest.json, with each
sample's source index, prompt, position, token, compressed size and ratio), so compress.py / verify.py /
entropy_analysis.py run on them unchanged.

    python3 capture_activations.py --prompts 100 --samples 5000 --out samples_5000
    python3 select_samples.py samples_5000                     # -> best-results/, worst-results/ (100 each)
    python3 select_samples.py samples_5000 --codec fixed12 --decimals 3 --keep 50"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from wire_protocol import encode

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="?", default=os.path.join(HERE, "samples_5000")); ap.add_argument("--keep", type=int, default=100)
    ap.add_argument("--codec", choices=["planes", "fixed12"], default="planes"); ap.add_argument("--decimals", type=int, default=3)
    ap.add_argument("--best", default=os.path.join(HERE, "best-results")); ap.add_argument("--worst", default=os.path.join(HERE, "worst-results"))
    A = ap.parse_args(); cfg = ("fixed12", A.decimals) if A.codec == "fixed12" else ("planes",)
    man = json.load(open(os.path.join(A.samples, "manifest.json"))); files = man["files"]; S, n = files[0]["shape"]
    X = [np.fromfile(os.path.join(A.samples, f["file"]), "<f4").reshape(f["shape"]) for f in files]      # each (S, n)
    size = np.zeros(S, np.int64)
    for B in X:                                                                    # each sample's coded size, boundary by boundary
        for s in range(S): size[s] += len(encode(B[s:s + 1], cfg)) - 2 - 4         # the row's code only (not the message header)
    raw = 4 * n * len(files); ratio = size / raw; order = np.argsort(size, kind="stable")
    print(f"{S} samples x {len(files)} boundaries x {n} values, codec {A.codec}: compressed size a sample {size.min():,} .. {size.max():,} bytes "
          f"(raw {raw:,}); ratio {ratio.min() * 100:.2f}% .. {ratio.max() * 100:.2f}%, median {np.median(ratio) * 100:.2f}%")
    for label, idx, out in (("best", order[:A.keep], A.best), ("worst", order[-A.keep:][::-1], A.worst)):
        os.makedirs(out, exist_ok=True)
        for f, B in zip(files, X): np.ascontiguousarray(B[idx]).astype("<f4").tofile(os.path.join(out, f["file"]))
        sel = [dict(rank=r + 1, source_index=int(i), compressed_bytes=int(size[i]), ratio=round(float(ratio[i]), 5), **man["sampled"][i]) for r, i in enumerate(idx)]
        m = dict(man, samples=len(idx), files=[dict(f, shape=[len(idx), n]) for f in files], sampled=sel, selection=dict(kind=label, of=S, source=os.path.relpath(A.samples, HERE), codec=A.codec,
                 decimals=A.decimals if A.codec == "fixed12" else None, raw_bytes_a_sample=raw, compressed_bytes=dict(min=int(size[idx].min()), max=int(size[idx].max()), mean=float(size[idx].mean())),
                 ratio_mean=float(ratio[idx].mean())))
        json.dump(m, open(os.path.join(out, "manifest.json"), "w"), ensure_ascii=False, indent=1)
        tok = [s["token"] for s in sel]; first = sum(1 for s in sel if s["position"] == 0); ans = sum(1 for s in sel if s["in_answer"])
        print(f"{label:>5}: {len(idx)} samples -> {os.path.relpath(out, HERE)}: {size[idx].mean():,.0f} bytes a sample on average ({ratio[idx].mean() * 100:.2f}% of raw); "
              f"{ans} in answers, {len(idx) - ans} in prompts, {first} at position 0; tokens e.g. {tok[:8]}")

if __name__ == "__main__":
    main()
