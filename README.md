# AI cross-layer activation compression

Lossless and lossy codecs for the hidden states that cross between LLM layers, for models split across machines,
GPUs or memories: **bit-exact −14%, bf16 −50%, up to 2.4× smaller at 3 decimals.** Less traffic over the network,
between RAM and VRAM, and from one GPU's VRAM to another's.

**Weights compression too:** the same lossless planes code compacts a model's bf16 weights by row. Qwen2.5-1.5B's
attention weights go from 308.4 MB to **231.5 MB (−25%), bit for bit** ([The weights too](#the-weights-too-qwen25-15b-attention)).

Paper: [paper/ai-cross-layer-activation-compression.pdf](paper/ai-cross-layer-activation-compression.pdf).

![where the codec sits](docs/pipeline.png)

## Why it works, in plain words

When a large language model is too big for one GPU, it is cut into parts: layers 1 to k in one place, the rest in
another (another machine, another GPU, or the CPU's RAM). After every token, the first part hands the second one **the
hidden state**: a list of numbers (1,536 for Qwen2.5-1.5B), each a 32-bit float. That traffic, repeated for every token
and every cut, is what this project shrinks.

The numbers look random, but they are not spread over the whole float32 range:

- **The exponent is mostly wasted.** A float32 spends 8 bits on its exponent (its order of magnitude: 2⁻¹²⁶ to 2¹²⁷),
  but the values of one token sit within a handful of magnitudes. Measured: the exponent carries **2.8 bits** of
  information, not 8. Storing it as a 4-bit offset from the token's own range keeps every bit of every value and saves
  **12.5%** (lossless).
- **Many models compute in bfloat16.** Then the last 16 bits of each float32 are always zero; sending 16 bits instead
  of 32 is still exact: **50%** less.
- **The next layer does not need 7 significant digits.** Rounding each value to 3 decimals (a change of at most
  0.0005) left the model's next word unchanged at **100%** of the positions tested, and most rounded values fit in 12
  bits: **2.3 to 2.4× smaller**.

**What it gives:**

| | lossless (planes) | bf16 models | 3 decimals (fixed12) |
|---|---|---|---|
| bytes a token (Qwen2.5-1.5B, raw 6,144) | 5,379 (−12.5%; −14% on whole files) | 3,073 (−50%) | ~2,700 (−56%); best tokens 41.5% |
| the values after decoding | identical, bit for bit | identical | each within 0.0005 |
| the model's next word | unchanged | unchanged | unchanged at 667 of 667 positions tested |
| speed (C, one CPU core) | 15-30 µs a token coded + decoded | the same | the same |

On a model split across two machines over the network (an RTX 3080 and an RTX 4060 Ti; measured with the
[wire protocol](#related) these codecs come from), a 3-decimal code cut the link load from 988 to 591 Mbit/s and raised
throughput by 14% with 32 requests in flight.

## Where it helps

Everywhere a model is cut between layers, the hidden state is copied across a link, and every byte saved is a byte
the link does not carry:

| split | the link the hidden state crosses | what the codecs reduce |
|---|---|---|
| **across machines** (distributed / pipeline inference) | the network (Ethernet, InfiniBand) | network traffic and its latency per token; measured above |
| **between RAM and VRAM** (layers offloaded to the CPU or to system memory, hybrid CPU + GPU inference) | PCIe host ↔ device copies | the bytes copied between system memory and GPU memory every token, in both directions |
| **between GPUs** (layer-split / pipeline-parallel inference on several GPUs in one machine) | PCIe peer-to-peer, NVLink, SLI bridges | the VRAM → VRAM traffic between the GPUs |

The saving in bytes is the same on every link: 12.5% lossless, 50% for bf16 models, 2.3-2.4× at 3 decimals. Whether
it also saves time depends on the link: the codec must cost less than the bytes it saves. On a network that holds
almost always; on PCIe and NVLink the coding has to run on the GPU itself, inside the kernels that write and read
the hidden state (as the original wire protocol does for its fixed-point code), so that the CPU never touches the
values. Only the network case is measured here; the RAM ↔ VRAM and VRAM ↔ VRAM gains in time are not yet measured.

## Contents

| file | what it is |
|---|---|
| `wire_protocol.c` | the codecs in C (raw, lossless planes, lossless bf16, fixed12); every token self-described |
| `lib/wire_protocol_Darwin_arm64.so`, `lib/wire_protocol_Linux_x86_64.so` | the codecs prebuilt for macOS on Apple Silicon and Linux on x86-64 (glibc 2.29+); elsewhere built on first use into `build/` (needs `cc`) |
| `wire_protocol.py` | Python access to the codecs: `encode(X, ("planes",))`, `decode(msg, n)` |
| `mlpc_format.py` | the `.compressed.out` container |
| `compress.py`, `decompress.py`, `verify.py` | compress `.f32` files, restore them, check the round trip |
| `compress.sh`, `cleanup.sh` | the four result folders compressed, restored and verified in one go; and the cleanup |
| `capture_activations.py` | record a model's hidden states at every layer boundary as raw float32 samples |
| `select_samples.py` | rank many samples by compressed size; keep the best and the worst 100 |
| `entropy_analysis.py` | the measurements and figures (spread, bits, entropy by position) |
| `make_diagrams.py` | the diagrams and formula images in `docs/` |
| `best-results/`, `worst-results/`, `best-results-fixed12/`, `worst-results-fixed12/` | 100 samples each (29 boundaries × 100 × 1,536 float32) with manifests and figures |
| `figures/` | the measurements on 100 random samples |
| `weights/compact_weights.py` | planes for bf16 weights: compact a model's weight tensors into one `.pl16` file, read it back and check it bit for bit |
| `weights/fixdelta_weights.py` | the fixdelta / fixed / firstref codes on weight rows, at 1-6 decimals: size, exact share, error |
| `weights/weights_lossless.py` | the reference compressors on the same tensors: zstd, xz, split streams, Huffman, adaptive arithmetic coding |
| `weights/README.md` | the weights results in full |
| `paper/` | the paper (PDF, LaTeX source, arXiv bundle) and the scripts behind its numbers: see `paper/README.md` |

Requirements: Python 3.9+ and NumPy (compression, verification); matplotlib (figures); PyTorch and transformers
(only for `capture_activations.py`).

## Quick start

    git clone https://github.com/igor-podpalchenko/ai-cross-layer-activation-compression.git
    cd ai-cross-layer-activation-compression
    ./compress.sh            # the four result folders -> four .compressed.out files, restored and verified: ALL PASS
    ./cleanup.sh             # remove restored/ and every *.compressed.out

    python3 compress.py best-results                                    # -> best-results.compressed.out (lossless)
    python3 compress.py worst-results-fixed12 --codec fixed12 --decimals 3   # -> worst-results-fixed12.compressed.out
    python3 decompress.py best-results                                  # -> restored/best-results/*.f32
    python3 verify.py best-results                                      # bit for bit, CRC32, sizes
    python3 verify.py best-results --against restored/best-results      # the restored files against the originals
    python3 compress.py my_activations.f32 --dim 4096                   # any float32 file of rows of 4,096 values

## The approach

1. **Record the real traffic.** `capture_activations.py` runs a model (any Hugging Face causal LM) on prompts, lets
   it answer, and saves the hidden state of randomly drawn tokens at every layer boundary, as raw little-endian
   float32 (`boundary_XX.f32`, rows of n values) with a manifest (prompt, position, token of every sample).
2. **Measure what the numbers carry.** `entropy_analysis.py` measures, per boundary and per position of the vector,
   the spread, the bits needed at 3 decimals, and the Shannon entropy of each float32 field.
3. **Design codes for what was measured**: the exponent's small range (planes), bfloat16 origin (bf16), the
   precision the next layer needs (fixed12).
4. **Check every round trip.** `verify.py` compares every value: bit for bit (lossless) or within half a unit of the
   last decimal (fixed12), with a CRC32 of the original bytes.

## The algorithm

### Lossless planes (codec 1)

![planes layout](docs/planes_layout.png)

![planes formulas](docs/formula_float32.png)

A float32 is split into its fields. The low 16 fraction bits (2 bytes) and the sign with the 7 high fraction bits
(1 byte) are stored as they are: they are close to random (measured: 15.4 and 6.97 bits of entropy). The 8-bit
exponent becomes a 4-bit tag: its offset from a base b, chosen per token as the window of 15 exponents that holds most
of its values; an exponent outside the window gets tag 15 and its full byte in an escape list. The decoder rebuilds
each 32-bit word exactly, including NaN, infinities, −0 and subnormals. Size: 2 + 3.5 n bytes plus the escapes, against
4 n raw. When every value of a token is a bfloat16 number (low 16 bits zero), the encoder sends codec 3 instead: the
high 16 bits of each value, 2 bytes, still exact.

### fixed12 (codec 2), lossy

![fixed12 layout](docs/fixed12_layout.png)

![fixed12 formulas](docs/formula_fixed.png)

Each value is rounded to d decimals (round half to even) and kept as an integer; the first value of a token is sent
exactly as float32. The integers go in blocks of 64; a block is stored plain in the narrowest of 1, 2 or 4 bytes, or as
12-bit codes (two per 3 bytes) with the rare larger values as escapes, whichever is smaller. When that would not be
smaller than the lossless planes, the planes are sent (exact). The error of every value is at most 0.5 × 10⁻ᵈ.

### The container (`.compressed.out`)

`b"MLPC"`, version, the number of files; for each file: its name, rows, n, codec, decimals, the CRC32 of the original
bytes, and the codec's messages (a row count, the size of each row, the rows; every row starts with its codec byte, so
a decoder needs no settings). Little-endian throughout.

## The measurements

![entropy formulas](docs/formula_entropy.png)

On 100 random tokens of Qwen2.5-1.5B-Instruct (float32), every boundary between its 28 layers:

![bits a value by field](figures/4_float32_fields_entropy.png)

- **A float32 value carries about 26.2 bits of information, not 32**: sign 1.00, exponent 2.7-2.9 of 8, the 7 high
  fraction bits 6.97, the 16 low fraction bits 15.4. The room is in the exponent; coding the fields separately could
  reach ~18% losslessly; planes take 28 bits (12.5%).
- **The vectors entering layer 1 are bfloat16 numbers** (the model's word table is stored in bf16): 10.6 bits a value,
  low 16 bits always zero.

![bits by position](figures/2_bits_by_position.png)

- **The spread grows with depth**: median interquartile range 0.41 after layer 1, ~0.8 in the middle, 4.8 before the
  last layer; at 3 decimals a position needs 11.2, 12.2 and 14.4 bits on average (18.6 at most).
- **Positions differ by about 4 bits**: at boundary 14 the narrowest need ~11 bits, the widest ~15.
- **Knowing the position barely helps the exponent** (2.85 → 2.52 bits).

![narrow and wide positions](figures/6_narrow_and_wide_positions.png)

- **One kind of token is an outlier: the first token of a text** (the "attention sink"). Its values reach 157 and
  −41 where the others stay within about ±20, and thousands at a few positions; it forces 4-byte widths and escapes.

More figures: `figures/1_spread_by_position.png`, `3_spread_sorted.png`, `5_position_aware_entropy.png`; the numbers
in `figures/metrics.json` and `figures/entropy.txt`.

## The best and the worst tokens

5,000 tokens (100 prompts answered, 8,460 positions) were coded one by one and ranked by compressed size;
`select_samples.py` kept the 100 smallest and the 100 largest:

| folder | ranked by | compressed (compress.sh) | which tokens |
|---|---|---|---|
| best-results | lossless planes | 15,380,157 bytes, 86.3% | prompt tokens (" created", " helpful": the system line) |
| worst-results | lossless planes | 15,394,334 bytes, 86.4% | `<|im_start|>` at position 0 (51), ".", newline |
| best-results-fixed12 | fixed12, 3 decimals | 7,398,829 bytes, **41.5%** | newlines (67), full stops (28) in prompts |
| worst-results-fixed12 | fixed12, 3 decimals | 11,424,618 bytes, **64.1%** | `<|im_start|>` at position 0 (51), " Cloud" (40) |

(each folder 17,817,600 bytes raw; all pass `verify.py`.) The lossless code costs nearly the same for every token
(86.25 to 86.38% across all 5,000): only escaped exponents vary. fixed12 follows the values' range (41% to 82%): tokens
with many near-zero values compress best, the attention-sink tokens worst. Many best-folder samples are the same
system-line token in different prompts, so they are identical copies.

To make samples again: `python3 capture_activations.py --prompts 100 --samples 5000 --out samples_5000` (891 MB,
2 min 13 s on an Apple M-series GPU), then `python3 select_samples.py samples_5000` (and with `--codec fixed12
--decimals 3 --best best-results-fixed12 --worst worst-results-fixed12`).

## The weights too: Qwen2.5-1.5B attention

The same codes, applied to the model's weights instead of its hidden states. Every row of a weight matrix is coded the way a token is.
The tensors are all of `self_attn`: q/k/v/o weights and q/k/v biases, 28 layers, 154,198,016 weights, 308.4 MB as stored (bf16).

| method | MB | % of bf16 | lossless |
|---|---|---|---|
| bf16 as stored | 308.4 | 100% | — |
| zstd −19 | 241.0 | 78.2% | yes |
| **planes for bf16 (ours)** | **231.5** | **75.1%** | **yes**, file read back bit for bit |
| xz −9e | 222.4 | 72.1% | yes |
| exponent and sign+fraction as two byte streams, then zstd | 207.1 | 67.2% | yes |
| Huffman code on the exponent, sign and fraction as they are | 206.8 | 67.1% | yes |
| adaptive arithmetic coding, best context | 204.8 | 66.4% | yes |
| fixdelta (ours), 3 decimals | 186.9 | 60.6% | no: 12% of weights exact, each within 0.0005 |
| fixdelta (ours), 2 decimals | 157.2 | 51.0% | no: 1.2% exact, each within 0.005 |

    python3 weights/compact_weights.py <model dir>        # -> weights/<model>.self_attn.pl16 (231,531,739 bytes), read back and checked
    python3 weights/fixdelta_weights.py <model dir>       # fixdelta, fixed, firstref at 1-6 decimals
    python3 weights/weights_lossless.py <model dir>       # the reference compressors

- **planes for bf16** keeps each weight's sign and 7 fraction bits in one byte. The exponent becomes a 4-bit tag against the row's own base. That is 12 bits instead of 16, plus a base byte a row and an escape byte for the 0.016% of weights outside the row's 15-exponent window. Coding and decoding each take 1.3 s in NumPy.
- **What separates planes from the best coders:** the exponent carries 2.69 bits of information and the fixed tag spends 4. Sign and fraction carry 7.95 bits of 8, and nothing removes them. An entropy-coded tag would take planes to about 67%. No lossless method went below 66.4%.
- **fixdelta is lossy on weights.**
  - A decimal step never matches bf16's binary grid. Bringing 96.5% of the weights back exact takes 5 decimals and 2-byte codes, which is 101% of bf16 (108% with the rest sent as escapes).
  - At 3 decimals it is 60.6% of bf16, with an error of 0.29% relative RMS, about bf16's own rounding. Whether the model's answers survive that has not been measured.
  - Plain rounding without the differences is smaller (53.4% at 3 decimals): neighbouring weights in a row are unrelated, as the values of a hidden state are.
- **Weights compress further than hidden states** (67% of bf16 against 83% of float32). bf16 has already dropped the 16 low fraction bits, which are noise, and kept the exponent, where the redundancy is.

## Limits

- One model measured in depth (Qwen2.5-1.5B-Instruct); the codecs and scripts take any size n and any Hugging Face
  model.
- 100 samples are too few for the entropy of a single position's 3-decimal codes (every value differs; the estimate
  saturates at log₂ 100 = 6.6 bits): use `--samples 5000` for that.
- "Next word unchanged" was measured at 667 positions; over 311 whole answers, 304 to 310 stayed identical at 3
  decimals (near ties can flip). Use the lossless codecs where answers must be identical.
- Entropy is a bound for a coder that knows the distribution; a real code also pays for what it stores.

## Related

These codecs come from the wire protocol of a distributed chat engine (a model split by layers across machines,
per-layer calibration of the decimals to a chosen precision): branch `wire-protocol-codec-float32` of the project
they were developed in.

## License

Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>.

The code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): free for personal use, research,
education and noncommercial organisations. **Commercial use requires a separate license**: see
[COMMERCIAL.md](COMMERCIAL.md) or write to igor@podpalchenko.com. Every copy must keep the notice
`Required Notice: Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>`.

## arXiv endorsement

Please endorse my arxiv.org code: **UOQNG8**\
So I may submit researches there.
