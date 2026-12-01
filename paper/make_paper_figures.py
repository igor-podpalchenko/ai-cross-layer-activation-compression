#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""The paper's data figures (vector PDF) and generated tables, from figures/metrics.json and paper/population_stats.json.

    python3 paper/make_paper_figures.py      # -> paper/figs/*.pdf, paper/tables/*.tex"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FIG = os.path.join(HERE, "figs"); TAB = os.path.join(HERE, "tables")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd5"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6})

def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name)); plt.close(fig)

def main():
    os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
    M = json.load(open(os.path.join(ROOT, "figures", "metrics.json"))); pb = M["per_boundary"]
    b = np.array([r["boundary"] for r in pb]); F = {k: np.array([r["entropy_fields_bits"][k] for r in pb]) for k in ("sign", "exponent", "fraction_high_7", "fraction_low_16")}
    # 1: field entropies by boundary
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for (k, lab), c in zip((("fraction_low_16", "low 16 fraction bits (of 16)"), ("fraction_high_7", "high 7 fraction bits (of 7)"), ("exponent", "exponent (of 8)"), ("sign", "sign (of 1)")), S):
        ax.plot(b, F[k], color=c, label=lab, marker="o" if k == "exponent" else None, ms=2.5)
    ax.set_xlabel("boundary b (hidden state entering layer b+1)"); ax.set_ylabel("entropy, bits"); ax.set_ylim(0, 17); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7)
    save(fig, "field_entropy.pdf")
    # 2: spread and bits needed at 3 decimals
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.grid(False)
    ax.plot(b, [r["bits_needed_mean"] for r in pb], color=S[0], label="bits a position needs, mean")
    ax.plot(b, [r["bits_needed_max"] for r in pb], color=S[0], ls="--", label="bits a position needs, max")
    ax2.plot(b, [r["iqr_median"] for r in pb], color=S[1], label="median IQR (right)")
    ax.set_xlabel("boundary b"); ax.set_ylabel("bits at 3 decimals"); ax2.set_ylabel("median IQR")
    h = ax.get_legend_handles_labels(); h2 = ax2.get_legend_handles_labels(); ax.legend(h[0] + h2[0], h[1] + h2[1], loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7)
    save(fig, "spread_bits.pdf")
    # per-boundary table
    with open(os.path.join(TAB, "per_boundary.tex"), "w") as f:
        for r in pb:
            e = r["entropy_fields_bits"]
            f.write(f'{r["boundary"]} & {r["iqr_median"]:.3f} & {r["bits_needed_mean"]:.1f} & {r["bits_needed_max"]:.1f} & {e["exponent"]:.2f} & {e["fraction_high_7"]:.2f} & {abs(e["fraction_low_16"]):.2f} & {r["entropy_fields_sum_bits"]:.2f} & {r["entropy_exponent_position_known_bits"]:.2f} \\\\\n')
    P = os.path.join(HERE, "population_stats.json")
    if not os.path.exists(P): print("no population_stats.json: population figures skipped"); return
    Q = json.load(open(P)); raw = Q["raw_bytes_a_token"]
    # 3: bytes a token by boundary
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    for (k, lab), c in zip((("planes", "planes (lossless)"), ("fixed12_d4", "fixed12, 4 decimals"), ("fixed12_d3", "fixed12, 3 decimals"), ("fixed12_d2", "fixed12, 2 decimals")), (S[0], S[5], S[1], S[2])):
        ax.plot([r["boundary"] for r in Q["per_boundary"][k]], [r["mean"] / raw * 100 for r in Q["per_boundary"][k]], color=c, label=lab)
    ax.axhline(100, color=INK2, lw=0.8, ls=":"); ax.text(28, 101.5, "raw float32", ha="right", fontsize=7, color=INK2)
    ax.set_xlabel("boundary b"); ax.set_ylabel("mean size, % of raw"); ax.set_ylim(0, 108); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7)
    save(fig, "bytes_by_boundary.pdf")
    # 4: distribution of the per-token ratio over all boundaries
    R = np.load(os.path.join(HERE, "population_ratios.npy")) * 100
    fig, ax = plt.subplots(figsize=(3.4, 2.9)); bins = np.arange(30, 92, 1.0)
    for i, (lab, c) in enumerate((("planes", S[0]), ("fixed12, 2 dec.", S[2]), ("fixed12, 3 dec.", S[1]), ("fixed12, 4 dec.", S[5]))):
        ax.hist(R[i], bins=bins, color=c, alpha=0.85, label=lab, edgecolor="white", linewidth=0.3)
    ax.set_xlabel("one token, all 29 boundaries: size, % of raw"); ax.set_ylabel("tokens (of %d)" % R.shape[1]); ax.set_yscale("log"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, fontsize=7)
    save(fig, "ratio_hist.pdf")
    with open(os.path.join(TAB, "population.tex"), "w") as f:
        for k, lab in (("planes", "planes (lossless)"), ("fixed12_d4", "fixed12, $d=4$"), ("fixed12_d3", "fixed12, $d=3$"), ("fixed12_d2", "fixed12, $d=2$")):
            a = Q["per_sample"][k]["boundaries_1_to_L"]; z = Q["per_sample"][k]["boundaries_1_to_L_no_sink"]; c = Q["codec_bytes"][k]["mean_bytes_boundaries_1_to_L"]
            f.write(f'{lab} & {c:,.0f} & {a["mean"]*100:.1f} & {a["median"]*100:.1f} & {a["p5"]*100:.1f}--{a["p95"]*100:.1f} & {a["min"]*100:.1f}--{a["max"]*100:.1f} & {z["mean"]*100:.1f} \\\\\n'.replace(",", "{,}"))
    print("->", FIG, TAB)

if __name__ == "__main__":
    main()
