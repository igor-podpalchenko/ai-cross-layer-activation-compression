# fixdelta on the weights: Qwen2.5-1.5B attention

`fixdelta_weights.py` applies the wire's fixdelta code to every row of a weight matrix, the way the wire codes a
token. Each row is the first value as float32, a decimals byte, then the differences of the values rounded to d
decimals, in blocks of 64 at 1, 2 or 4 bytes; a row that would not shrink goes raw. The sibling codes `fixed`
(no differences) and `firstref` (every value against the first) are measured too. The NumPy port gives the same
bytes and the same decoded values as the wire codec (`wire_codec.py`, checked on 200 rows, all three codes, d = 2, 3, 5).

```
python3 weights/fixdelta_weights.py ../ai-ml/models/Qwen2.5-1.5B-Instruct        # -> weights/fixdelta_self_attn.json, 25 s
```

All `self_attn` tensors are included: q/k/v/o weights and the q/k/v biases of 28 layers. That is 154,198,016 weights,
308.4 MB as stored (bf16). A decoded value is rounded back to bf16 and compared with the stored one. "Exact" is the
share of weights that come back bit for bit. "+ escapes" is the lossless variant: every weight that does not come
back exact is also sent as index + bf16 value, 4 bytes each.

| code | d | MB | % of bf16 | exact bf16 | max error | relative RMS error | lossless + escapes, % of bf16 |
|---|---|---|---|---|---|---|---|
| fixdelta | 2 | 157.2 | 51.0 | 1.2% | 0.005 | 2.9% | 248.6 |
| fixdelta | 3 | 186.9 | 60.6 | 12.0% | 0.0005 | 0.29% | 236.6 |
| fixdelta | 4 | 311.4 | 101.0 | 69.8% | 0.00005 | 0.029% | 161.5 |
| fixdelta | 5 | 312.0 | 101.2 | 96.5% | 0.000005 | 0.003% | 108.2 |
| fixdelta | 6 | 612.0 | 198.4 | 99.95% | 5·10⁻⁷ | 0.0001% | 198.6 |
| fixed | 3 | 164.8 | 53.4 | 12.0% | 0.0005 | 0.29% | 229.4 |
| firstref | 3 | 173.8 | 56.4 | 12.0% | 0.0005 | 0.29% | 232.5 |

Full table (d = 1–6, all three codes): `fixdelta_self_attn.json`.

**What it shows:**

- **fixdelta is not lossless on bf16 weights at any number of decimals.**
  - A fixed decimal step cannot hit bf16's binary grid. A weight near 0.02 has a bf16 step of 1.2·10⁻⁴, and small weights have much finer steps.
  - Coming back exact needs about 5 decimals. By then the codes need 2 bytes each, the same as bf16.
  - The best lossless variant (5 decimals + escapes) is 108% of bf16: larger than the file it codes.
- **It shrinks the weights only lossily.**
  - At 2–3 decimals it gives 51–61% of bf16 (0.5–0.6 bytes a weight), but 88–99% of the weights change.
  - At 3 decimals the error is 0.29% relative RMS. That is the same order as bf16's own rounding (2⁻⁹ ≈ 0.2%), so it acts like uniform 8-bit quantisation with a step of 0.001.
  - Whether the model's answers survive that has not been measured.
- **The differences cost bytes.** At 3 decimals fixdelta takes 186.9 MB against 164.8 MB for plain rounding.
  - Neighbouring weights in a row are not related, so a difference is about √2 wider than the value itself.
  - The hidden states showed the same (fixed 3,205 vs fixdelta 3,212 bytes a token).
- **For lossless compression of these weights, code the exponent instead.**
  - A Huffman code on the bf16 exponent, with sign and fraction kept as they are, gives 67.1% of bf16 bit for bit on the same tensors. Adaptive arithmetic coding gives 66.4%. zstd −19 gives 78.2% and xz −9e 72.1%.
  - The exponent carries 2.69 of its 8 bits. Sign and fraction carry 7.95 of 8, which nothing removes.
