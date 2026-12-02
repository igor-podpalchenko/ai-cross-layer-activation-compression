# The paper

**Lossless and Fixed-Point Codecs for the Hidden States Exchanged in Layer-Split LLM Inference**:
[ai-cross-layer-activation-compression.pdf](ai-cross-layer-activation-compression.pdf) (10 pages).

| file | what it is |
|---|---|
| `main.tex`, `refs.bib`, `main.bbl` | the LaTeX source (pdfLaTeX-compatible, ASCII only) and its bibliography |
| `arxiv-source.tar.gz` | the source bundle to upload to arXiv (main.tex, main.bbl, refs.bib, figs/, tables/) |
| `figs/*.pdf` | vector figures: diagrams from `../make_diagrams.py --format pdf --out paper/figs`, data figures from `make_paper_figures.py` |
| `tables/*.tex` | tables generated from `../figures/metrics.json` and `population_stats.json` |
| `population_stats.py` | codes 5,000 captured tokens one by one (planes; fixed12 at 2, 3, 4 decimals), checks round trips, writes `population_stats.json` and `population_ratios.npy` |
| `make_paper_figures.py` | the data figures and generated tables |

Rebuild everything:

    python3 capture_activations.py --prompts 100 --samples 5000 --out samples_5000   # 850 MB, ~2 min on a GPU
    python3 paper/population_stats.py samples_5000
    python3 make_diagrams.py --format pdf --out paper/figs
    python3 paper/make_paper_figures.py
    python3 weights/compact_weights.py <model dir>        # Table 5: planes for bf16 weights (231.5 MB, read back and checked)
    python3 weights/fixdelta_weights.py <model dir>       # Table 5: fixdelta rows
    python3 weights/weights_lossless.py <model dir>       # Table 5: zstd, xz, split + zstd, Huffman, adaptive coding
    cd paper && tectonic main.tex          # or: pdflatex main; bibtex main; pdflatex main; pdflatex main

The system measurements (Table 4: two GPUs over 1 Gb/s Ethernet) and the calibration results (Table 3) come from
the distributed engine these codecs were developed in, not from scripts in this repository.
