#!/usr/bin/env python3
# Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
# Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md).
"""Draw the README's explanatory diagrams and formula images into docs/ (matplotlib only, formulas in mathtext).

    python3 make_diagrams.py                               # -> docs/*.png
    python3 make_diagrams.py --format pdf --out paper/figs # the three diagrams as vector PDF (the paper)"""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, SURF, LINE = "#0b0b0b", "#52514e", "#fcfcfb", "#c9c8c2"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"figure.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "font.size": 11, "mathtext.fontset": "cm"})
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "docs"); EXT = "png"

def box(ax, x, y, w, h, text, color, tc="white", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=color, edgecolor=SURF, linewidth=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs)

def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))

def pipeline():
    fig, ax = plt.subplots(figsize=(12, 3.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")
    box(ax, 0.2, 1.3, 1.9, 1.0, "part A: layers 1..k\n(a machine, GPU\nor system RAM)", S[0], fs=8.5)
    box(ax, 2.6, 1.3, 1.7, 1.0, "hidden state\nN x n float32", "#e4e3df", INK)
    box(ax, 4.8, 1.3, 1.5, 1.0, "encode", S[2])
    box(ax, 6.8, 1.3, 1.4, 1.0, "network,\nPCIe or\nNVLink", "#e4e3df", INK, fs=9)
    box(ax, 8.7, 1.3, 1.5, 1.0, "decode", S[2])
    box(ax, 10.6, 1.3, 1.25, 1.0, "part B:\nlayers\nk+1..L", S[1], fs=9)
    for x0, x1 in ((2.1, 2.6), (4.3, 4.8), (6.3, 6.8), (8.2, 8.7), (10.2, 10.6)): arrow(ax, x0, 1.8, x1, 1.8)
    ax.text(3.45, 2.65, "6,144 bytes a token\n(Qwen2.5-1.5B: n = 1,536)", ha="center", fontsize=9, color=INK2)
    ax.text(7.5, 2.65, "lossless: 5,379 bytes (-12.5%)\nbf16 models: 3,073 (-50%)\n3 decimals: ~2,700 (-56%)", ha="center", fontsize=9, color=INK2)
    ax.text(6, 0.45, "Lossless: the next layers see exactly the same numbers.   Fixed-point: each value moves by at most 0.5 x 10^-d (3 decimals: 0.0005).",
            ha="center", fontsize=9.5, color=INK)
    ax.set_title("Where the codec sits: between two parts of a model split across machines, GPUs or RAM and VRAM", fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(OUT, f"pipeline.{EXT}"), dpi=150, bbox_inches="tight"); plt.close(fig)

def planes():
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 32); ax.set_ylim(-3.2, 3); ax.axis("off")
    # a float32 word
    for i, (w, lab, c) in enumerate(((1, "s", S[0]), (8, "exponent e (8 bits)", S[1]), (7, "fraction high 7", S[2]), (16, "fraction low 16 bits", S[3]))):
        x0 = sum(v for v, *_ in ((1,), (8,), (7,), (16,))[:i]); box(ax, x0, 1.4, w, 0.9, lab, c, fs=9)
    ax.text(16, 2.6, "one float32 value (32 bits)", ha="center", fontsize=10, color=INK2)
    # the planes
    y = -0.6
    box(ax, 0, y, 12, 0.9, "plane 1: low 16 bits, 2 bytes a value (2n)", S[3], INK, fs=9)
    box(ax, 12.3, y, 7.5, 0.9, "plane 2: sign + high 7, 1 byte (n)", S[2], fs=9)
    box(ax, 20.1, y, 6.2, 0.9, "plane 3: 4-bit tags (n/2)", S[1], fs=9)
    box(ax, 26.6, y, 5.4, 0.9, "escapes, 1 byte each", S[7], fs=9)
    ax.text(16, -1.55, "tag = e - base  when 0 <= e - base <= 14  (one of the 15 exponents around the token's own range);  tag = 15: the exponent follows in the escapes",
            ha="center", fontsize=9.5, color=INK)
    ax.text(16, -2.25, "base: the window of 15 exponents holding most of the token's values (chosen per token, stored in 1 byte); all 1,536 values of Qwen2.5-1.5B",
            ha="center", fontsize=9.5, color=INK2)
    ax.text(16, -2.85, "use ~2.8 bits of exponent entropy, so 4 bits nearly always suffice: 3.5 bytes a value instead of 4, every bit kept", ha="center", fontsize=9.5, color=INK2)
    ax.set_title("Lossless planes: the float32 split into fields, the exponent stored as a 4-bit offset", fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(OUT, f"planes_layout.{EXT}"), dpi=150, bbox_inches="tight"); plt.close(fig)

def fixed12():
    fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 32); ax.set_ylim(-2.6, 3); ax.axis("off")
    box(ax, 0, 1.4, 2, 0.9, "[2]", "#e4e3df", INK, 9); box(ax, 2.2, 1.4, 1.6, 0.9, "d", "#e4e3df", INK, 9); box(ax, 4, 1.4, 4, 0.9, "x0 (float32, exact)", S[0], fs=9)
    for k in range(5): box(ax, 8.3 + k * 4.7, 1.4, 4.5, 0.9, f"block {k + 1} (64 values)" if k < 4 else "...", S[2] if k < 4 else "#e4e3df", "white" if k < 4 else INK, 9)
    ax.text(16, 2.6, "one token: codec byte, decimals, the first value exactly, then blocks of 64", ha="center", fontsize=10, color=INK2)
    box(ax, 0, -0.5, 3, 0.9, "tag 1|2|4", S[1], fs=9); box(ax, 3.2, -0.5, 12, 0.9, "plain: 64 signed integers of 1, 2 or 4 bytes", S[2], fs=9)
    box(ax, 16, -0.5, 3, 0.9, "tag 12|13", S[1], fs=9); box(ax, 19.2, -0.5, 8, 0.9, "64 codes x 12 bits (96 bytes)", S[6], fs=9); box(ax, 27.4, -0.5, 4.6, 0.9, "escapes (0x800)", S[7], fs=9)
    ax.text(7.7, -1.1, "or", ha="center", fontsize=10, color=INK2); ax.text(16, -1.9, "each block takes whichever is smaller; a code outside +/-2047 is written as 0x800 and its full value follows in the escapes",
            ha="center", fontsize=9.5, color=INK)
    ax.set_title("fixed12: values rounded to d decimals, integers packed 12 bits each", fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(OUT, f"fixed12_layout.{EXT}"), dpi=150, bbox_inches="tight"); plt.close(fig)

def formulas(name, title, lines, h=None):
    k = len(lines); fig = plt.figure(figsize=(12, 1.0 + 0.8 * k)); fig.text(0.02, 1 - 0.35 / fig.get_figheight(), title, fontsize=12.5, fontweight="bold", va="center")
    for i, (f, note) in enumerate(lines):
        y = 1 - (0.95 + 0.8 * i + 0.35) / fig.get_figheight()
        fig.text(0.03, y, f, fontsize=16, va="center"); fig.text(0.64, y, note, fontsize=10, color=INK2, va="center")
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight", pad_inches=0.2); plt.close(fig)

def main():
    global OUT, EXT
    ap = argparse.ArgumentParser(); ap.add_argument("--format", choices=["png", "pdf"], default="png"); ap.add_argument("--out", default=OUT)
    A = ap.parse_args(); OUT, EXT = os.path.abspath(A.out), A.format
    os.makedirs(OUT, exist_ok=True); pipeline(); planes(); fixed12()
    if EXT == "pdf": print("->", OUT); return                                   # the paper writes its formulas in LaTeX
    formulas("formula_float32.png", "A float32 value and the planes code", [
        (r"$x = (-1)^{s}\, 2^{\,e-127}\, \left(1 + \frac{f}{2^{23}}\right)$", "the IEEE binary32 value: sign s, exponent e, fraction f"),
        (r"$t_i = e_i - b \quad \mathrm{if}\ \ 0 \leq e_i - b \leq 14$", "the 4-bit exponent tag; b chosen per token"),
        (r"$t_i = 15 \quad \mathrm{otherwise}\ \ (e_i\ \mathrm{stored\ as\ an\ escape\ byte})$", "values far from the token's range"),
        (r"$b = \arg\max_{b}\ \#\{\, i : b \leq e_i \leq b + 14 \,\}$", "the base: the 15-exponent window holding most values"),
        (r"$\mathrm{bytes} = 2 + 2n + n + \lceil n/2 \rceil + \#\mathrm{escapes}$", "n = 1,536: 5,378 + escapes (raw: 6,144)")], h=4.4)
    formulas("formula_fixed.png", "fixed12: rounding to d decimals", [
        (r"$q_i = \mathrm{round_{even}}\!\left(x_i \cdot 10^{d}\right),\quad q_0 = 0$", "the integer code of value i; x_0 is sent exactly"),
        (r"$\hat{x}_i = q_i \,/\, 10^{d}, \qquad |x_i - \hat{x}_i| \leq \frac{1}{2}\,10^{-d}$", "the decoded value and its largest error"),
        (r"$w_{block} = \min\{\, w \in \{1,2,4\} : |q_i| < 2^{8w-1}\ \forall i \,\}$", "the narrowest plain width of a block of 64"),
        (r"$\mathrm{size}_{block} = \min\left(64\,w,\ 96 + w\cdot\#\{\, i : |q_i| > 2047 \,\}\right)$", "plain, or 12-bit codes with escapes")], h=4.4)
    formulas("formula_entropy.png", "How much a value carries: the measurements", [
        (r"$H(X) = -\sum_{v} p(v)\, \log_2 p(v)$", "Shannon entropy (bits) of a value's distribution"),
        (r"$H_{float} \approx H_{sign} + H_{exp} + H_{hi7} + H_{lo16} \approx 1 + 2.8 + 7 + 15.4 = 26.2$", "bits a value when the fields are coded apart (of 32)"),
        (r"$B_i = \log_2\!\left(2\,|x_i|_{99\%}\cdot 10^{d} + 1\right)$", "bits position i needs at d decimals (99% of its values)"),
        (r"$\mathrm{IQR}_i = Q_{75}(x_i) - Q_{25}(x_i)$", "the spread of position i, robust to outlier tokens")], h=4.4)
    print("docs/:", sorted(os.listdir(OUT)))

if __name__ == "__main__":
    main()
