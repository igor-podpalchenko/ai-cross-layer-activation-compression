#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""The numbers of the paper's population table: every captured token coded alone, boundary by boundary.

    python3 capture_activations.py --prompts 100 --samples 5000 --out samples_5000
    python3 paper/population_stats.py samples_5000            # -> paper/population_stats.json

For every token vector (sample s, boundary b): bytes of the row's code (codec byte included, message header not),
for lossless planes and fixed12 at 2, 3 and 4 decimals; the planes round trip checked bit for bit, fixed12 within
0.5 x 10^-d plus half a float32 ulp of the decoded value (it is stored back as float32). Summaries: per boundary (mean bytes a token), and per sample over all boundaries (mean, median,
percentiles), with and without the first token of a text (position 0, the attention sink)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from wire_protocol import encode, decode

def pct(a):
    a = np.asarray(a, float)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p1=float(np.percentile(a, 1)), p5=float(np.percentile(a, 5)),
                p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)), min=float(a.min()), max=float(a.max()))

def main():
    src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "population_stats.json")
    man = json.load(open(os.path.join(src, "manifest.json"))); files = man["files"]; S, n = files[0]["shape"]
    sink = np.array([m["position"] == 0 for m in man["sampled"]])
    codecs = {"planes": ("planes",), "fixed12_d2": ("fixed12", 2), "fixed12_d3": ("fixed12", 3), "fixed12_d4": ("fixed12", 4)}
    size = {k: np.zeros((len(files), S), np.int64) for k in codecs}; first = {k: np.zeros((len(files), S), np.uint8) for k in codecs}
    for bi, f in enumerate(files):
        X = np.fromfile(os.path.join(src, f["file"]), "<f4").reshape(f["shape"])
        for k, cfg in codecs.items():
            for s in range(S):
                m = encode(X[s:s + 1], cfg); row = m[6:]; size[k][bi, s] = len(row); first[k][bi, s] = row[0]
                if s % 250 == 0:                                                        # round trip on a subset
                    Y = decode(m, n)
                    if cfg[0] == "planes": assert Y.tobytes() == X[s:s + 1].tobytes(), (k, bi, s)
                    else: assert (np.abs(Y.astype(np.float64) - X[s:s + 1]) <= 0.5 * 10 ** -cfg[1] + 0.5 * np.spacing(np.abs(Y)).astype(np.float64) + 1e-12).all(), (k, bi, s)   # + half a float32 ulp of the decoded value
        print(f"boundary {bi}: " + ", ".join(f"{k} {size[k][bi].mean():.0f}" for k in codecs), flush=True)
    raw = 4 * n
    R = dict(source=dict(model=man["model"], samples=S, boundaries=len(files), n=n, prompts=len(man["prompts"]), sinks=int(sink.sum())),
             raw_bytes_a_token=raw, per_boundary={}, per_sample={}, codec_bytes={})
    for k in codecs:
        R["per_boundary"][k] = [dict(boundary=b, mean=float(size[k][b].mean()), median=float(np.median(size[k][b])),
                                     mean_no_sink=float(size[k][b][~sink].mean()), codec_byte_counts={str(int(c)): int((first[k][b] == c).sum()) for c in np.unique(first[k][b])})
                                for b in range(len(files))]
        tot = size[k].sum(0) / (raw * len(files)); inner = size[k][1:].sum(0) / (raw * (len(files) - 1))
        R["per_sample"][k] = dict(all_boundaries=pct(tot), all_boundaries_no_sink=pct(tot[~sink]), boundaries_1_to_L=pct(inner), boundaries_1_to_L_no_sink=pct(inner[~sink]))
        R["codec_bytes"][k] = dict(mean_bytes_boundaries_1_to_L=float(size[k][1:].mean()), mean_bytes_boundaries_1_to_L_no_sink=float(size[k][1:, ~sink].mean()))
    np.save(os.path.join(HERE, "population_ratios.npy"), np.stack([size[k].sum(0) / (raw * len(files)) for k in codecs]))
    json.dump(R, open(out, "w"), indent=1); print("->", out)

if __name__ == "__main__":
    main()
