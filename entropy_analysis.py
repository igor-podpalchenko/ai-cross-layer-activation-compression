#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""How narrow is each position of the activation matrix that crosses a layer boundary, and how much information do its
values carry (entropy)? Reads the raw float32 samples of capture_activations.py and draws the figures.

Per boundary b and per position (dimension) i, over the samples:
  - the spread: interquartile range (robust: a few tokens - the first token's "attention sink" - carry values in the
    thousands at a few positions and would dominate a standard deviation); those outlier tokens are marked;
  - the bits a position needs at 3 decimals: the width of the integer covering 99% of its values, log2(2 x |x|_p99 x
    10^3 + 1), what a position-aware fixed-point code would send; and the entropy of its float32 exponent;
  - (the plug-in entropy of each position's 3-decimal codes is computed too, but at 100 samples it saturates at
    log2(100) = 6.6 bits: every value is distinct; it needs thousands of samples);
  - pooled over all positions: the entropy of the 3-decimal codes, and of each field of the float32 word (sign,
    8-bit exponent, 7 high and 16 low fraction bits): their sum is the bits a value needs when the fields are coded
    independently, against the 32 it takes raw.
Figures (figures/*.png) and the numbers (figures/metrics.json).

    python3 entropy_analysis.py                                   # samples/ -> figures/
    python3 entropy_analysis.py --samples best-results            # -> best-results/figures/"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]   # categorical, fixed order
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "lines.linewidth": 2})

def entropy(values):
    """plug-in Shannon entropy (bits) of the distinct values"""
    _, c = np.unique(values, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", default=os.path.join(here, "samples")); ap.add_argument("--out", default=None, help="default: figures/ for samples/, else <samples folder>/figures"); ap.add_argument("--decimals", type=int, default=3)
    A = ap.parse_args()
    if A.out is None: A.out = os.path.join(here, "figures") if os.path.abspath(A.samples) == os.path.join(here, "samples") else os.path.join(A.samples, "figures")
    os.makedirs(A.out, exist_ok=True)
    man = json.load(open(os.path.join(A.samples, "manifest.json"))); B = len(man["files"]); S, n = man["files"][0]["shape"]
    X = np.stack([np.fromfile(os.path.join(A.samples, f["file"]), "<f4").reshape(f["shape"]) for f in man["files"]])   # (B, S, n)
    name = os.path.basename(os.path.normpath(man["model"])); sc = 10.0 ** A.decimals
    q25, q75 = np.percentile(X, [25, 75], axis=1); std = q75 - q25                                         # robust spread (IQR); named std below for the plots' code
    p99 = np.percentile(np.abs(X), 99, axis=1); need = np.log2(2 * p99 * sc + 1)                               # bits a position needs at 3 decimals (99% of its values)
    norms = np.linalg.norm(X[B // 2], axis=1); sink = np.where(norms > 10 * np.percentile(norms, 20))[0]           # outlier tokens (huge hidden state; against the 20th percentile, so a folder full of them is still read right)
    codes = np.rint(X.astype(np.float64) * sc).astype(np.int64)
    Hpos = np.array([[entropy(codes[b, :, i]) for i in range(n)] for b in range(B)])                       # (B, n)
    Hpool = np.array([entropy(codes[b].ravel()) for b in range(B)])
    W = X.view(np.uint32)
    fields = dict(sign=(W >> 31) & 1, exponent=(W >> 23) & 255, fraction_high_7=(W >> 16) & 127, fraction_low_16=W & 0xFFFF)
    Hf = {k: np.array([entropy(v[b].ravel()) for b in range(B)]) for k, v in fields.items()}
    Hexp_posmat = np.array([[entropy(fields["exponent"][b, :, i]) for i in range(n)] for b in range(B)]); Hexp_pos = Hexp_posmat.mean(1)   # the exponent's entropy when its position is known
    bnd = np.arange(B)

    # 1. spread by position: heatmap boundary x position
    fig, ax = plt.subplots(figsize=(12, 4.6)); im = ax.imshow(np.log10(std + 1e-12), aspect="auto", cmap="Blues", interpolation="nearest", origin="lower")
    ax.set_xlabel("position in the vector (dimension)"); ax.set_ylabel("boundary (0 = entering layer 1)"); ax.grid(False)
    ax.set_title(f"{name}: spread of each position across {S} samples (log10 interquartile range)")
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("log10 IQR"); fig.tight_layout(); fig.savefig(os.path.join(A.out, "1_spread_by_position.png"), dpi=150); plt.close(fig)
    # 2. bits a position needs: heatmaps (fixed-point width at 3 decimals; exponent entropy)
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    for ax, M, t, lab, vmax in ((axs[0], need, f"bits a position needs at {A.decimals} decimals (integer width covering 99% of its values)", "bits", None),
                                (axs[1], Hexp_posmat, "entropy of each position's float32 exponent", "bits", None)):
        im = ax.imshow(M, aspect="auto", cmap="Blues", interpolation="nearest", origin="lower", vmax=vmax); ax.grid(False)
        ax.set_ylabel("boundary"); ax.set_title(f"{name}: {t}"); cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label(lab)
    axs[1].set_xlabel("position in the vector (dimension)"); fig.tight_layout(); fig.savefig(os.path.join(A.out, "2_bits_by_position.png"), dpi=150); plt.close(fig)
    # 3. positions sorted by spread, a few boundaries: how many positions are narrow
    fig, ax = plt.subplots(figsize=(8, 4.6)); pick = [1, B // 4, B // 2, 3 * B // 4, B - 2]
    for k, b in enumerate(pick):
        s = np.sort(std[b]); ax.plot(np.arange(n), s, color=SERIES[k], label=f"boundary {b}")
    ax.set_yscale("log"); ax.set_xlabel("positions, sorted by spread"); ax.set_ylabel("interquartile range (log scale)")
    ax.set_title("How narrow the positions are: spread sorted, per boundary"); ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(os.path.join(A.out, "3_spread_sorted.png"), dpi=150); plt.close(fig)
    # 4. bits a value: float32 fields (stacked) per boundary
    fig, ax = plt.subplots(figsize=(10, 4.6)); bottom = np.zeros(B); labels = dict(sign="sign", exponent="exponent (8 bits)", fraction_high_7="fraction, high 7 bits", fraction_low_16="fraction, low 16 bits")
    for k, f in enumerate(["sign", "exponent", "fraction_high_7", "fraction_low_16"]):
        ax.bar(bnd, Hf[f], bottom=bottom, color=SERIES[k], width=0.8, edgecolor=SURF, linewidth=1, label=labels[f]); bottom += Hf[f]
    ax.axhline(32, color=INK2, linewidth=1, linestyle="--"); ax.text(B - 0.5, 32.4, "raw float32: 32 bits", ha="right", color=INK2, fontsize=9)
    ax.set_xlabel("boundary"); ax.set_ylabel("bits a value (entropy of each field)"); ax.set_ylim(0, 35)
    ax.set_title(f"Bits a value, by float32 field (pooled over {S} x {n} values a boundary)"); ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "4_float32_fields_entropy.png"), dpi=150); plt.close(fig)
    # 5. bits a value at 3 decimals: pooled vs position known
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(bnd, Hpool, color=SERIES[0], marker="o", markersize=4, label=f"{A.decimals}-decimal codes, entropy pooled over positions")
    ax.plot(bnd, need.mean(1), color=SERIES[1], marker="o", markersize=4, label=f"{A.decimals}-decimal integer width each position needs (mean)")
    ax.plot(bnd, Hf["exponent"], color=SERIES[2], marker="o", markersize=4, label="exponent field, pooled"); ax.plot(bnd, Hexp_pos, color=SERIES[3], marker="o", markersize=4, label="exponent field, position known (mean)")
    ax.set_xlabel("boundary"); ax.set_ylabel("bits a value"); ax.set_title("What knowing the position saves"); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "5_position_aware_entropy.png"), dpi=150); plt.close(fig)
    # 6. value distributions of the narrowest and widest positions at the middle boundary
    b = B // 2; order = np.argsort(std[b]); show = [(i, "narrowest") for i in order[:3]] + [(i, "widest") for i in order[-3:]]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
    for ax, (i, kind) in zip(axs.ravel(), show):
        keep = np.setdiff1d(np.arange(S), sink) if len(sink) < S else np.arange(S)
        ax.hist(X[b, keep, i], bins=30, color=SERIES[0] if kind == "narrowest" else SERIES[1], edgecolor=SURF, linewidth=0.5)
        extra = f"\nthe outlier token here: {X[b, sink[0], i]:.1f}" if len(sink) else ""
        ax.set_title(f"position {i} ({kind})\nIQR {std[b, i]:.3g}, needs {need[b, i]:.1f} bits{extra}", fontsize=8.5); ax.tick_params(labelsize=8)
    fig.suptitle(f"Values at boundary {b}: the three narrowest and three widest positions ({S - len(sink)} samples; {len(sink)} outlier token(s) left out, value shown)", fontweight="bold", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(A.out, "6_narrow_and_wide_positions.png"), dpi=150); plt.close(fig)

    met = dict(model=name, samples=S, dimensions=n, boundaries=B, decimals=A.decimals, outlier_tokens=sink.tolist(),
               per_boundary=[dict(boundary=int(b), iqr_median=float(np.median(std[b])), iqr_min=float(std[b].min()), iqr_max=float(std[b].max()), bits_needed_mean=float(need[b].mean()), bits_needed_max=float(need[b].max()), narrowest_positions=np.argsort(std[b])[:5].tolist(),
                                  widest_positions=np.argsort(std[b])[-5:][::-1].tolist(), entropy_codes_pooled_bits=float(Hpool[b]), entropy_codes_per_position_mean_bits=float(Hpos[b].mean()),
                                  entropy_fields_bits={k: float(v[b]) for k, v in Hf.items()}, entropy_fields_sum_bits=float(sum(v[b] for v in Hf.values())), entropy_exponent_position_known_bits=float(Hexp_pos[b]))
                             for b in range(B)])
    json.dump(met, open(os.path.join(A.out, "metrics.json"), "w"), indent=1)
    print(f"{name}: {B} boundaries x {S} samples x {n} positions")
    print(f"outlier (attention-sink) tokens among the samples: {sink.tolist()}")
    print("boundary  median IQR  narrowest IQR  widest IQR | bits a position needs at 3 decimals: mean, max | 3-decimal codes pooled | float32 fields: sign exp hi7 lo16 = sum (of 32) | exponent, position known")
    for r in met["per_boundary"]:
        f = r["entropy_fields_bits"]
        print(f"{r['boundary']:>8} {r['iqr_median']:>11.4f} {r['iqr_min']:>14.5f} {r['iqr_max']:>11.2f} | {r['bits_needed_mean']:>6.2f} {r['bits_needed_max']:>6.2f}                         | {r['entropy_codes_pooled_bits']:>6.2f}                | "
              f"{f['sign']:.2f} {f['exponent']:.2f} {f['fraction_high_7']:.2f} {f['fraction_low_16']:.2f} = {r['entropy_fields_sum_bits']:.2f}       | {r['entropy_exponent_position_known_bits']:.2f}")
    print(f"figures: {os.path.relpath(A.out, here)}")

if __name__ == "__main__":
    main()
