/* Copyright (c) 2026 Igor Podpalchenko <igor@podpalchenko.com>
   Licensed under the PolyForm Noncommercial License 1.0.0 (LICENSE.md); commercial use requires a separate license (COMMERCIAL.md). */
/* The wire protocol for hidden states between split workers: any model, any vector size n (the owner, 1 December
   2026: "Different models have different parameters ... it should autofit gemma, kimi k3, Qwen3.5-27B or any other
   model"). Generalised from the owner's Qwen2.5-1.5B codecs (qwf32 / qwfixed3: n = 1536, exponent base 117, blocks of
   64); here n, the exponent base and the decimals are per token, and every token says how it is coded:

     codec 0  raw:       [0][n x float32]
     codec 1  planes:    [1][base][lo 2n][hi n][tags ceil(n/2)][escape exponents...]     LOSSLESS, bit for bit
              each float32 split into its low 16 fraction bits, one byte of the 7 high fraction bits + the sign, and
              a 4-bit exponent tag: exponent - base when it is 0..14, else 15 and the exponent byte in the tail. The
              base is chosen per token: the 15-exponent window holding most of its values (117 for Qwen2.5-1.5B's).
              NaN, infinities, signed zero and subnormals come back exactly.
     codec 2  fixed12:   [2][dec][x_0 float32][blocks]                                   LOSSY (rounding to dec decimals)
              code_i = round-to-nearest-even(x_i * 10^dec), code_0 = 0 (x_0 sent exactly); blocks of 64 (the last may be
              shorter); a block is [1|2|4] + plain signed ints of that width, or [12|13] + pairs of 12-bit codes (0x800 =
              escape) followed by the escapes as 2- or 4-byte literals, whichever is smaller (the owner's qwfixed3).
     codec 3  bf16:      [3][n x bfloat16]                                                LOSSLESS when every value is a bf16 number
              (a bf16 model's hidden state: the low 16 bits are zero); chosen by the planes encoder by itself.
   A token is never longer than raw: an encoder falls back to codec 0. Little-endian, IEEE binary32; build without
   fast-math (-O3 -march=native: the loops use the machine's vector instructions). */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

static uint32_t word(const void *p) { uint32_t w; memcpy(&w, p, 4); return w; }

/* the exponent window [base, base+14] holding the most values of x */
static unsigned pick_base(const float *x, int n) {
    unsigned h[256] = {0};
    for (int i = 0; i < n; i++) h[(word(x + i) >> 23) & 255]++;
    unsigned best = 0, bs = 0, s = 0;
    for (int e = 0; e < 15; e++) s += h[e];
    best = s; bs = 0;
    for (int b = 1; b + 14 < 256; b++) { s += h[b + 14] - h[b - 1]; if (s > best) { best = s; bs = b; } }
    return bs;
}

static size_t raw_token(const float *x, int n, uint8_t *out) { out[0] = 0; memcpy(out + 1, x, 4 * (size_t)n); return 1 + 4 * (size_t)n; }

/* codec 3: every value a bfloat16 number (its low 16 bits zero: a bf16 model's hidden state): [3][n x bf16], exact */
static int all_bf16(const float *x, int n) { uint32_t o = 0; for (int i = 0; i < n; i++) o |= word(x + i) & 0xFFFFu; return o == 0; }
static size_t bf16_token(const float *x, int n, uint8_t *out) {
    out[0] = 3; for (int i = 0; i < n; i++) { uint16_t h = (uint16_t)(word(x + i) >> 16); memcpy(out + 1 + 2 * i, &h, 2); }
    return 1 + 2 * (size_t)n;
}
/* codec 1: lossless planes (codec 3 when the values are bf16 numbers); out needs 1 + 4n bytes */
size_t wp_planes_encode(const float *x, int n, uint8_t *out) {
    if (all_bf16(x, n)) return bf16_token(x, n, out);
    unsigned base = pick_base(x, n); size_t lo = 2, hi = lo + 2 * (size_t)n, tg = hi + n, tail = tg + (n + 1) / 2, cap = 1 + 4 * (size_t)n;
    out[0] = 1; out[1] = (uint8_t)base; memset(out + tg, 0, (n + 1) / 2);
    for (int i = 0; i < n; i++) {
        uint32_t w = word(x + i); unsigned e = (w >> 23) & 255, t = (e - base) < 15u ? e - base : 15u;
        uint16_t l = (uint16_t)w; memcpy(out + lo + 2 * i, &l, 2);
        out[hi + i] = (uint8_t)(((w >> 16) & 127) | ((w >> 24) & 128));
        out[tg + i / 2] |= (uint8_t)(t << ((i & 1) * 4));
        if (t == 15) { if (tail + 1 >= cap) return raw_token(x, n, out); out[tail++] = (uint8_t)e; }
    }
    return tail;
}

static int32_t load_signed(const uint8_t *p, unsigned w) {
    if (w == 1) { int8_t v; memcpy(&v, p, 1); return v; }
    if (w == 2) { int16_t v; memcpy(&v, p, 2); return v; }
    int32_t v; memcpy(&v, p, 4); return v;
}
static unsigned code12(int32_t v) { return v >= -2047 && v <= 2047 ? (uint32_t)v & 4095 : 2048; }

/* codec 2: fixed-point at dec decimals with 12-bit packing; out needs 1 + 4n bytes; code: n int32 scratch */
size_t wp_fixed12_encode(const float *x, int n, int dec, uint8_t *out, int32_t *code) {
    double sc = pow(10.0, dec); size_t cap = 1 + 4 * (size_t)n;
    for (int i = 1; i < n; i++) { double r = nearbyint((double)x[i] * sc); if (!(r >= -2147483647.0 && r <= 2147483647.0)) return wp_planes_encode(x, n, out); }
    code[0] = 0;
    for (int i = 1; i < n; i++) code[i] = (int32_t)nearbyint((double)x[i] * sc);
    out[0] = 2; out[1] = (uint8_t)dec; memcpy(out + 2, x, 4); size_t pos = 6;
    for (int i = 0; i < n; i += 64) {
        int m = n - i < 64 ? n - i : 64; const int32_t *c = code + i; int32_t lo = 0, hi = 0; unsigned esc = 0;
        for (int j = 0; j < m; j++) { int32_t v = c[j]; lo = v < lo ? v : lo; hi = v > hi ? v : hi; esc += code12(v) == 2048; }
        unsigned w = lo >= -128 && hi <= 127 ? 1 : (lo >= -32768 && hi <= 32767 ? 2 : 4), pairs = (m + 1) / 2;
        size_t plain = (size_t)m * w, patched = (size_t)pairs * 3 + esc * w;
        if (pos + 1 + (plain < patched ? plain : patched) >= cap) return wp_planes_encode(x, n, out);
        if (patched >= plain) { out[pos++] = (uint8_t)w; for (int j = 0; j < m; j++, pos += w) memcpy(out + pos, c + j, w); }
        else {
            out[pos++] = (uint8_t)(w == 2 ? 12 : 13); size_t tail = pos + (size_t)pairs * 3;
            for (int j = 0; j < 2 * (int)pairs; j += 2) {
                int32_t va = c[j], vb = j + 1 < m ? c[j + 1] : 0; unsigned a = code12(va), b = code12(vb);
                out[pos++] = (uint8_t)a; out[pos++] = (uint8_t)((a >> 8) | (b << 4)); out[pos++] = (uint8_t)(b >> 4);
                if (a == 2048) { memcpy(out + tail, &va, w); tail += w; }
                if (b == 2048) { memcpy(out + tail, &vb, w); tail += w; }
            }
            pos = tail;
        }
    }
    size_t planes = 2 + 3 * (size_t)n + (n + 1) / 2; unsigned base = pick_base(x, n);   // the lossless planes' size: when not larger, they are sent (exact)
    for (int i = 0; i < n; i++) { unsigned e = (word(x + i) >> 23) & 255; planes += (e - base) >= 15u; }
    if (planes <= pos) return wp_planes_encode(x, n, out);
    return pos;
}

/* any token -> n floats; returns 1 if the token is consistent */
int wp_decode(const uint8_t *t, size_t len, int n, float *x) {
    if (len < 1) return 0;
    if (t[0] == 0) { if (len != 1 + 4 * (size_t)n) return 0; memcpy(x, t + 1, 4 * (size_t)n); return 1; }
    if (t[0] == 3) {
        if (len != 1 + 2 * (size_t)n) return 0;
        for (int i = 0; i < n; i++) { uint16_t h; memcpy(&h, t + 1 + 2 * i, 2); uint32_t w = (uint32_t)h << 16; memcpy(x + i, &w, 4); }
        return 1;
    }
    if (t[0] == 1) {
        unsigned base = t[1]; size_t lo = 2, hi = lo + 2 * (size_t)n, tg = hi + n, tail = tg + (n + 1) / 2;
        for (int i = 0; i < n; i++) {
            unsigned tt = (t[tg + i / 2] >> ((i & 1) * 4)) & 15, e = base + tt;
            if (tt == 15) { if (tail >= len) return 0; e = t[tail++]; }
            uint16_t l; memcpy(&l, t + lo + 2 * i, 2); uint32_t h = t[hi + i];
            uint32_t w = ((h & 128) << 24) | (e << 23) | ((h & 127) << 16) | l; memcpy(x + i, &w, 4);
        }
        return tail == len;
    }
    if (t[0] == 2) {
        double sc = pow(10.0, t[1]); size_t pos = 6;
        for (int i = 0; i < n; i += 64) {
            int m = n - i < 64 ? n - i : 64; if (pos >= len) return 0; unsigned md = t[pos++];
            if (md == 1 || md == 2 || md == 4) { for (int j = 0; j < m; j++, pos += md) x[i + j] = (float)((double)load_signed(t + pos, md) / sc); }
            else if (md == 12 || md == 13) {
                unsigned w = md == 12 ? 2 : 4, pairs = (m + 1) / 2; size_t tail = pos + (size_t)pairs * 3;
                for (int j = 0; j < 2 * (int)pairs; j += 2, pos += 3) {
                    unsigned a = t[pos] | ((t[pos + 1] & 15u) << 8), b = (t[pos + 1] >> 4) | ((unsigned)t[pos + 2] << 4); unsigned pr[2] = {a, b};
                    for (int k = 0; k < 2; k++) {
                        int32_t v = (int32_t)pr[k];
                        if (v == 2048) { v = load_signed(t + tail, w); tail += w; } else if (v > 2048) v -= 4096;
                        if (j + k < m) x[i + j + k] = (float)((double)v / sc);
                    }
                }
                pos = tail;
            } else return 0;
        }
        memcpy(x, t + 2, 4);
        return pos == len;
    }
    return 0;
}
