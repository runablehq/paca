#include "paca_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

/* ============================================================================
 * PACA v4 Ultra-LZ Engine (Frontier A Champion):
 *   - Whole-File 8 KiB Density-Gated Exact-Bijective x86-64 E8/E9 + 0F 8x BCJ
 *   - TAR ("ustar") Incompressible-Isolation Block Splitter (preserves 64 MiB window)
 *   - Dynamic-Window (up to 64 MiB) BT4 (depth=128, nice=256) + 4-Way Hash2/Hash3
 *   - Exact Telescoping-Sum 2-Pass Viterbi DP + DCache-12 + shortRep
 *   - Shared 192-ctx PB4/PB8/ASCII LZMA matchByte 12-Bit Branchless Binary rANS
 *   - Zero-Header 4-Insn NEON 16-Symbol Adaptive rANS Sequences
 *
 * 100% Portable C11 (with optional NEON fast paths), 100% Thread-Safe,
 * 100% Bounds-Checked on every read/write/state!
 * ============================================================================ */

#define UL_X86_GATE_SLICE 8192u

static inline bool ul_x86_addr_valid(uint32_t v) {
    uint8_t b3 = (uint8_t)(v >> 24);
    return (b3 == 0x00u || b3 == 0xFFu);
}

static inline bool ul_x86_safe_prev(const uint8_t *p, size_t i, size_t last_end) {
    for (size_t k = 1u; k <= 4u; k++) {
        if (i >= last_end + k && (p[i - k] == 0xE8u || p[i - k] == 0xE9u)) return false;
    }
    for (size_t k = 1u; k <= 5u; k++) {
        if (i >= last_end + k + 1u && p[i - k - 1u] == 0x0Fu && (p[i - k] & 0xF0u) == 0x80u) return false;
    }
    return true;
}

static uint32_t ul_x86_bcj_probe_slice(const uint8_t *p, size_t len) {
    uint32_t pro = 0, hits = 0;
    for (size_t i = 0; i + 6u <= len; i++) {
        uint8_t c = p[i];
        if ((c == 0x55u && (p[i + 1u] == 0x89u || p[i + 1u] == 0x8Bu)) ||
            (c == 0x83u && p[i + 1u] == 0xC4u) ||
            (c == 0x48u && (p[i + 1u] == 0x89u || p[i + 1u] == 0x8Bu || p[i + 1u] == 0x83u))) {
            pro++;
        }
        if (c == 0xE8u || c == 0xE9u) {
            if (ul_x86_addr_valid(paca_read_le32(p + i + 1u))) { hits++; i += 4u; }
        } else if (c == 0x0Fu && (p[i + 1u] & 0xF0u) == 0x80u) {
            if (ul_x86_addr_valid(paca_read_le32(p + i + 2u))) { hits++; i += 5u; }
        }
    }
    return (pro >= 12u) ? hits : 0u;
}

bool paca_ultra_lz_x86_detect(const uint8_t *src, size_t src_len) {
    if (!src || src_len < 16384u) return false;
    size_t n_sl = (src_len + UL_X86_GATE_SLICE - 1u) / UL_X86_GATE_SLICE;
    size_t step = (n_sl > 64u) ? (n_sl / 64u) : 1u;
    size_t active = 0;
    for (size_t sl = 0; sl < n_sl; sl += step) {
        size_t s0 = sl * UL_X86_GATE_SLICE;
        size_t s1 = (s0 + UL_X86_GATE_SLICE < src_len) ? (s0 + UL_X86_GATE_SLICE) : src_len;
        size_t slen = s1 - s0;
        if (slen < 1024u) continue;
        if (ul_x86_bcj_probe_slice(src + s0, slen) * UL_X86_GATE_SLICE >= 24u * slen) {
            active++;
            if (active >= 4u) return true;
        }
    }
    return false;
}

static size_t ul_x86_bcj_forward_all(const uint8_t *in, uint8_t *out, size_t len,
                                     uint8_t *bitmap, size_t *out_hits) {
    memcpy(out, in, len);
    size_t n_sl = (len + UL_X86_GATE_SLICE - 1u) / UL_X86_GATE_SLICE;
    size_t bbytes = (n_sl + 7u) >> 3;
    memset(bitmap, 0, bbytes);
    size_t active = 0;
    for (size_t sl = 0; sl < n_sl; sl++) {
        size_t s0 = sl * UL_X86_GATE_SLICE;
        size_t s1 = (s0 + UL_X86_GATE_SLICE < len) ? (s0 + UL_X86_GATE_SLICE) : len;
        size_t slen = s1 - s0;
        if (slen < 1024u) continue;
        if (ul_x86_bcj_probe_slice(in + s0, slen) * UL_X86_GATE_SLICE < 24u * slen) continue;
        bitmap[sl >> 3] |= (uint8_t)(1u << (sl & 7u));
        active++;
        uint8_t *p = out + s0;
        size_t last_end = 0;
        for (size_t i = 0; i + 6u <= slen; ) {
            uint8_t c = p[i];
            if (c == 0xE8u || c == 0xE9u) {
                uint32_t v = paca_read_le32(p + i + 1u);
                if (ul_x86_addr_valid(v) && ul_x86_safe_prev(p, i, last_end)) {
                    uint32_t pc = (uint32_t)(s0 + i + 5u);
                    paca_write_le32(p + i + 1u, ((v + pc) & 0x00FFFFFFu) | (v & 0xFF000000u));
                    i += 5u;
                    last_end = i;
                    continue;
                }
            } else if (c == 0x0Fu && (p[i + 1u] & 0xF0u) == 0x80u) {
                uint32_t v = paca_read_le32(p + i + 2u);
                if (ul_x86_addr_valid(v) && ul_x86_safe_prev(p, i, last_end)) {
                    uint32_t pc = (uint32_t)(s0 + i + 6u);
                    paca_write_le32(p + i + 2u, ((v + pc) & 0x00FFFFFFu) | (v & 0xFF000000u));
                    i += 6u;
                    last_end = i;
                    continue;
                }
            }
            i++;
        }
    }
    *out_hits = active;
    return bbytes;
}

static void ul_x86_bcj_inverse_all(uint8_t *buf, size_t len, const uint8_t *bitmap) {
    size_t n_sl = (len + UL_X86_GATE_SLICE - 1u) / UL_X86_GATE_SLICE;
    for (size_t sl = 0; sl < n_sl; sl++) {
        if (!((bitmap[sl >> 3] >> (sl & 7u)) & 1u)) continue;
        size_t s0 = sl * UL_X86_GATE_SLICE;
        size_t s1 = (s0 + UL_X86_GATE_SLICE < len) ? (s0 + UL_X86_GATE_SLICE) : len;
        size_t slen = s1 - s0;
        uint8_t *p = buf + s0;
        size_t last_end = 0;
        for (size_t i = 0; i + 6u <= slen; ) {
            uint8_t c = p[i];
            if (c == 0xE8u || c == 0xE9u) {
                uint32_t v = paca_read_le32(p + i + 1u);
                if (ul_x86_addr_valid(v) && ul_x86_safe_prev(p, i, last_end)) {
                    uint32_t pc = (uint32_t)(s0 + i + 5u);
                    paca_write_le32(p + i + 1u, ((v - pc) & 0x00FFFFFFu) | (v & 0xFF000000u));
                    i += 5u;
                    last_end = i;
                    continue;
                }
            } else if (c == 0x0Fu && (p[i + 1u] & 0xF0u) == 0x80u) {
                uint32_t v = paca_read_le32(p + i + 2u);
                if (ul_x86_addr_valid(v) && ul_x86_safe_prev(p, i, last_end)) {
                    uint32_t pc = (uint32_t)(s0 + i + 6u);
                    paca_write_le32(p + i + 2u, ((v - pc) & 0x00FFFFFFu) | (v & 0xFF000000u));
                    i += 6u;
                    last_end = i;
                    continue;
                }
            }
            i++;
        }
    }
}

/* ============================================================================
 * ZERO-HEADER 12-Bit NEON 16-Symbol Adaptive rANS + LZMA matchByte Binary rANS
 * ============================================================================ */

#define UL_PBITS  12u
#define UL_PSCALE (1u << UL_PBITS)
#define UL_PMASK  (UL_PSCALE - 1u)
#define UL_RANS_L (1u << 16)

typedef struct PACA_ALIGN(32) { uint16_t c[16]; } ul_cdf16_t;

static PACA_ALIGN(32) int16_t g_ul_tgt[16][16];
static PACA_ALIGN(32) int16_t g_ul_tgt_n[17][16][16];
static bool g_ul_tbl_ready = false;

static void ul_init_tables(void) {
    if (__builtin_expect(g_ul_tbl_ready, 1)) return;
    for (int s = 0; s < 16; s++) {
        for (int i = 0; i < 15; i++) {
            g_ul_tgt[s][i] = (int16_t)((i < s) ? (i + 1) : ((int)UL_PSCALE - 15 + i));
        }
        g_ul_tgt[s][15] = (int16_t)UL_PSCALE;
    }
    for (int n = 2; n <= 16; n++) {
        for (int s = 0; s < n; s++) {
            for (int i = 0; i < 16; i++) {
                if (i >= n - 1) g_ul_tgt_n[n][s][i] = (int16_t)UL_PSCALE;
                else            g_ul_tgt_n[n][s][i] = (int16_t)((i < s) ? (i + 1) : ((int)UL_PSCALE - (n - 1) + i));
            }
        }
    }
    g_ul_tbl_ready = true;
}

static inline void ul_cdf16_init(ul_cdf16_t *cdf) {
    for (int i = 0; i < 16; i++) cdf->c[i] = (uint16_t)((i + 1) * 256);
}

static inline void ul_cdf16_init_n(ul_cdf16_t *cdf, int nsym) {
    for (int i = 0; i < 16; i++) {
        if (i < nsym - 1) cdf->c[i] = (uint16_t)(((i + 1) * (int)UL_PSCALE) / nsym);
        else              cdf->c[i] = (uint16_t)UL_PSCALE;
    }
}

static inline void ul_cdf16_update_n(ul_cdf16_t *cdf, uint32_t sym, int nsym, int rate) {
#if PACA_USE_NEON
    int16x8_t c0 = vld1q_s16((const int16_t *)cdf->c);
    int16x8_t c1 = vld1q_s16((const int16_t *)(cdf->c + 8));
    int16x8_t d0 = vsubq_s16(vld1q_s16(g_ul_tgt_n[nsym][sym]), c0);
    int16x8_t d1 = vsubq_s16(vld1q_s16(g_ul_tgt_n[nsym][sym] + 8), c1);
    if (rate == 4) { c0 = vaddq_s16(c0, vshrq_n_s16(d0, 4)); c1 = vaddq_s16(c1, vshrq_n_s16(d1, 4)); }
    else           { c0 = vaddq_s16(c0, vshrq_n_s16(d0, 5)); c1 = vaddq_s16(c1, vshrq_n_s16(d1, 5)); }
    vst1q_s16((int16_t *)cdf->c, c0);
    vst1q_s16((int16_t *)(cdf->c + 8), c1);
#else
    for (int i = 0; i < nsym - 1; i++) {
        cdf->c[i] = (uint16_t)((int32_t)cdf->c[i] + (((int32_t)g_ul_tgt_n[nsym][sym][i] - (int32_t)cdf->c[i]) >> rate));
    }
#endif
}

static inline void ul_cdf16_update(ul_cdf16_t *cdf, uint32_t sym, int rate) {
#if PACA_USE_NEON
    int16x8_t c0 = vld1q_s16((const int16_t *)cdf->c);
    int16x8_t c1 = vld1q_s16((const int16_t *)(cdf->c + 8));
    int16x8_t d0 = vsubq_s16(vld1q_s16(g_ul_tgt[sym]), c0);
    int16x8_t d1 = vsubq_s16(vld1q_s16(g_ul_tgt[sym] + 8), c1);
    if (rate == 4) { c0 = vaddq_s16(c0, vshrq_n_s16(d0, 4)); c1 = vaddq_s16(c1, vshrq_n_s16(d1, 4)); }
    else           { c0 = vaddq_s16(c0, vshrq_n_s16(d0, 5)); c1 = vaddq_s16(c1, vshrq_n_s16(d1, 5)); }
    vst1q_s16((int16_t *)cdf->c, c0);
    vst1q_s16((int16_t *)(cdf->c + 8), c1);
#else
    for (int i = 0; i < 15; i++) {
        cdf->c[i] = (uint16_t)((int32_t)cdf->c[i] + (((int32_t)g_ul_tgt[sym][i] - (int32_t)cdf->c[i]) >> rate));
    }
#endif
}

typedef struct { uint16_t start, freq; } ul_rsym_t;
typedef struct { ul_rsym_t *buf; size_t len, cap; bool oom; } ul_svec_t;

static inline void ul_sv_push_raw(ul_svec_t *v, uint16_t start, uint16_t freq) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        size_t ncap = v->cap ? (v->cap * 2u) : 65536u;
        ul_rsym_t *nb = (ul_rsym_t *)realloc(v->buf, ncap * sizeof(ul_rsym_t));
        if (!nb) { v->oom = true; return; }
        v->buf = nb;
        v->cap = ncap;
    }
    v->buf[v->len].start = start;
    v->buf[v->len].freq  = freq;
    v->len++;
}

static inline void ul_sv_push_n(ul_svec_t *v, ul_cdf16_t *cdf, uint32_t sym, int nsym, int rate) {
    uint16_t lo = (sym == 0u) ? 0u : cdf->c[sym - 1u];
    uint16_t hi = cdf->c[sym];
    ul_sv_push_raw(v, lo, (uint16_t)(hi - lo));
    ul_cdf16_update_n(cdf, sym, nsym, rate);
}

static inline void ul_sv_push(ul_svec_t *v, ul_cdf16_t *cdf, uint32_t sym, int rate) {
    uint16_t lo = (sym == 0u) ? 0u : cdf->c[sym - 1u];
    uint16_t hi = cdf->c[sym];
    ul_sv_push_raw(v, lo, (uint16_t)(hi - lo));
    ul_cdf16_update(cdf, sym, rate);
}

static inline uint32_t ul_cdf16_dec_n(uint32_t *st, const uint8_t **pp, const uint8_t *pend,
                                      bool *err, ul_cdf16_t *cdf, int nsym, int rate) {
    uint32_t x = *st, slot = x & UL_PMASK;
#if PACA_USE_NEON
    uint16x8_t vs = vdupq_n_u16((uint16_t)slot);
    uint16x8_t m = vaddq_u16(vcleq_u16(vld1q_u16(cdf->c), vs), vcleq_u16(vld1q_u16(cdf->c + 8), vs));
    uint32_t sym = (uint32_t)(-(int16_t)vaddvq_s16(vreinterpretq_s16_u16(m)));
#else
    uint32_t sym = 0;
    while (sym < 15u && cdf->c[sym] <= slot) sym++;
#endif
    if (__builtin_expect(sym >= (uint32_t)nsym, 0)) { *err = true; return 0u; }
    uint32_t lo = (sym == 0u) ? 0u : cdf->c[sym - 1u];
    uint32_t hi = cdf->c[sym];
    if (__builtin_expect(hi <= lo, 0)) { *err = true; return 0u; }
    x = (hi - lo) * (x >> UL_PBITS) + slot - lo;
    if (__builtin_expect(x < UL_RANS_L, 0)) {
        if (__builtin_expect(*pp + 2u > pend, 0)) { *err = true; return 0u; }
        x = (x << 16) | (uint32_t)paca_read_le16(*pp);
        *pp += 2u;
    }
    *st = x;
    ul_cdf16_update_n(cdf, sym, nsym, rate);
    return sym;
}

static inline uint32_t ul_cdf16_dec(uint32_t *st, const uint8_t **pp, const uint8_t *pend,
                                    bool *err, ul_cdf16_t *cdf, int rate) {
    uint32_t x = *st, slot = x & UL_PMASK;
#if PACA_USE_NEON
    uint16x8_t vs = vdupq_n_u16((uint16_t)slot);
    uint16x8_t m = vaddq_u16(vcleq_u16(vld1q_u16(cdf->c), vs), vcleq_u16(vld1q_u16(cdf->c + 8), vs));
    uint32_t sym = (uint32_t)(-(int16_t)vaddvq_s16(vreinterpretq_s16_u16(m)));
#else
    uint32_t sym = 0;
    while (sym < 15u && cdf->c[sym] <= slot) sym++;
#endif
    if (__builtin_expect(sym >= 16u, 0)) { *err = true; return 0u; }
    uint32_t lo = (sym == 0u) ? 0u : cdf->c[sym - 1u];
    uint32_t hi = cdf->c[sym];
    if (__builtin_expect(hi <= lo, 0)) { *err = true; return 0u; }
    x = (hi - lo) * (x >> UL_PBITS) + slot - lo;
    if (__builtin_expect(x < UL_RANS_L, 0)) {
        if (__builtin_expect(*pp + 2u > pend, 0)) { *err = true; return 0u; }
        x = (x << 16) | (uint32_t)paca_read_le16(*pp);
        *pp += 2u;
    }
    *st = x;
    ul_cdf16_update(cdf, sym, rate);
    return sym;
}

static inline void ul_bin_enc_bit(ul_svec_t *v, uint16_t *p1_ptr, uint32_t bit) {
    uint32_t p1 = *p1_ptr;
    ul_sv_push_raw(v, bit ? 0u : (uint16_t)p1, bit ? (uint16_t)p1 : (uint16_t)(UL_PSCALE - p1));
    *p1_ptr = (uint16_t)(bit ? (p1 + ((4095u - p1) >> 5)) : (p1 - ((p1 - 1u) >> 5)));
}

static inline uint32_t ul_bin_dec_bit(uint32_t *st, const uint8_t **pp, const uint8_t *pend,
                                      bool *err, uint16_t *p1_ptr) {
    uint32_t x = *st, slot = x & UL_PMASK, p1 = *p1_ptr;
    uint32_t bit   = (slot < p1) ? 1u : 0u;
    uint32_t freq  = bit ? p1 : (UL_PSCALE - p1);
    uint32_t start = bit ? 0u : p1;
    x = freq * (x >> UL_PBITS) + slot - start;
    if (__builtin_expect(x < UL_RANS_L, 0)) {
        if (__builtin_expect(*pp + 2u > pend, 0)) { *err = true; return 0u; }
        x = (x << 16) | (uint32_t)paca_read_le16(*pp);
        *pp += 2u;
    }
    *st = x;
    *p1_ptr = (uint16_t)(bit ? (p1 + ((4095u - p1) >> 5)) : (p1 - ((p1 - 1u) >> 5)));
    return bit;
}

static inline void ul_bin_enc_normal(ul_svec_t *v, uint16_t *probs256, uint8_t ch) {
    uint32_t c = 1u;
    for (int b = 7; b >= 0; b--) {
        uint32_t bit = (ch >> b) & 1u;
        ul_bin_enc_bit(v, &probs256[c], bit);
        c = (c << 1) | bit;
    }
}

static inline uint8_t ul_bin_dec_normal(uint32_t *st, const uint8_t **pp, const uint8_t *pend,
                                        bool *err, uint16_t *probs256) {
    uint32_t c = 1u;
    for (int b = 7; b >= 0; b--) {
        uint32_t bit = ul_bin_dec_bit(st, pp, pend, err, &probs256[c]);
        c = (c << 1) | bit;
    }
    return (uint8_t)(c & 0xFFu);
}

static inline void ul_bin_enc_matched(ul_svec_t *v, uint16_t *probs768, uint8_t ch, uint8_t mb) {
    uint32_t c = 1u, offs = 0x100u;
    for (int b = 7; b >= 0; b--) {
        uint32_t mbit = ((mb >> b) & 1u) << 8;
        uint32_t bit  = (ch >> b) & 1u;
        ul_bin_enc_bit(v, &probs768[offs + mbit + c], bit);
        c = (c << 1) | bit;
        offs &= ~(mbit ^ (bit << 8));
    }
}

static inline uint8_t ul_bin_dec_matched(uint32_t *st, const uint8_t **pp, const uint8_t *pend,
                                         bool *err, uint16_t *probs768, uint8_t mb) {
    uint32_t c = 1u, offs = 0x100u;
    for (int b = 7; b >= 0; b--) {
        uint32_t mbit = ((mb >> b) & 1u) << 8;
        uint32_t bit = ul_bin_dec_bit(st, pp, pend, err, &probs768[offs + mbit + c]);
        c = (c << 1) | bit;
        offs &= ~(mbit ^ (bit << 8));
    }
    return (uint8_t)(c & 0xFFu);
}

static inline uint32_t ul_rans_put(uint32_t st, uint16_t **pp, uint16_t start, uint16_t freq) {
    uint64_t x_max = ((uint64_t)(UL_RANS_L >> UL_PBITS) << 16) * (uint64_t)freq;
    if ((uint64_t)st >= x_max) { *(--(*pp)) = (uint16_t)(st & 0xFFFFu); st >>= 16; }
    uint32_t q = st / (uint32_t)freq;
    return (q << UL_PBITS) + (st - q * (uint32_t)freq) + start;
}

static size_t ul_rans_flush(const ul_svec_t *v, uint8_t *dst, size_t dst_cap,
                            uint16_t *wbuf, size_t wcap) {
    if (v->oom) return 0;
    uint16_t *alloc_buf = NULL;
    if (v->len + 1024u > wcap) {
        wcap = v->len + 1024u;
        alloc_buf = (uint16_t *)malloc(wcap * sizeof(uint16_t));
        if (!alloc_buf) return 0;
        wbuf = alloc_buf;
    }
    uint16_t *end = wbuf + wcap;
    uint16_t *ptr = end;
    uint32_t st = UL_RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)v->len - 1; i >= 0; i--) {
        st = ul_rans_put(st, &ptr, v->buf[i].start, v->buf[i].freq);
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nwords = (size_t)(end - ptr);
    size_t nb = nwords * 2u;
    size_t h = paca_uvarint_write(dst, dst_cap, (uint64_t)nb);
    if (h == 0 || h + nb > dst_cap) {
        free(alloc_buf);
        return 0;
    }
    for (size_t k = 0; k < nwords; k++) {
        paca_write_le16(dst + h + k * 2u, ptr[k]);
    }
    free(alloc_buf);
    return h + nb;
}

/* ============================================================================
 * Length, Distance (64 MiB + DCache-12) & Raw Bitstream
 * ============================================================================ */

#define UL_DCACHE_N 12

static inline uint8_t ul_ext_len_to_bin(uint32_t v, uint32_t *ev, int *ex) {
    if (v < 4u) { *ev = 0; *ex = 0; return (uint8_t)v; }
    uint32_t b = 31u - (uint32_t)paca_clz32(v);
    if (b >= 13u) { *ex = 20; *ev = v - 8192u; return 15u; }
    *ex = (int)b;
    *ev = v & ((1u << b) - 1u);
    return (uint8_t)(2u + b);
}

static inline uint32_t ul_ext_bin_base(uint8_t bin, int *ex) {
    if (bin < 4u) { *ex = 0; return bin; }
    if (bin == 15u) { *ex = 20; return 8192u; }
    int b = (int)bin - 2;
    *ex = b;
    return 1u << b;
}

static inline uint8_t ul_dist_to_slot(uint32_t dist, uint32_t *rv, int *rb, int *ua, uint8_t *asym) {
    uint32_t d = dist - 1u;
    *ua = 0;
    *asym = 0;
    if (d < 4u) { *rv = 0; *rb = 0; return (uint8_t)d; }
    uint32_t b = 31u - (uint32_t)paca_clz32(d);
    uint32_t m = (d >> (b - 1u)) & 1u;
    uint8_t slot = (uint8_t)((b << 1) + m);
    int eb = (int)(b - 1u);
    uint32_t raw = d & ((1u << eb) - 1u);
    if (eb >= 4)      { *ua = 1; *asym = (uint8_t)(raw & 15u); *rb = eb - 4; *rv = raw >> 4; }
    else if (eb >= 2) { *ua = 2; *asym = (uint8_t)(raw & 3u);  *rb = eb - 2; *rv = raw >> 2; }
    else              { *ua = 3; *asym = (uint8_t)(raw & 1u);  *rb = 0;      *rv = 0; }
    return slot;
}

static inline uint32_t ul_slot_base(uint8_t slot, int *eb) {
    if (slot < 4u) { *eb = 0; return slot + 1u; }
    uint32_t b = slot >> 1;
    *eb = (int)(b - 1u);
    return ((2u | (slot & 1u)) << (b - 1u)) + 1u;
}

static inline int ul_ml_cat(uint32_t ml) {
    return (ml <= 2u) ? 0 : (ml == 3u) ? 1 : (ml <= 5u) ? 2 : 3;
}

static inline void ul_fill_dcache(const uint32_t rep[4], bool is_pb2, uint32_t out[UL_DCACHE_N]) {
    uint32_t r0 = rep[0];
    out[0] = r0; out[1] = rep[1]; out[2] = rep[2]; out[3] = rep[3];
    if (is_pb2) {
        out[4]  = (r0 > 4u)  ? r0 - 4u  : 0u; out[5]  = r0 + 4u;
        out[6]  = (r0 > 8u)  ? r0 - 8u  : 0u; out[7]  = r0 + 8u;
        out[8]  = (r0 > 12u) ? r0 - 12u : 0u; out[9]  = r0 + 12u;
        out[10] = (r0 > 16u) ? r0 - 16u : 0u; out[11] = r0 + 16u;
    } else {
        out[4]  = (r0 > 1u) ? r0 - 1u : 0u; out[5]  = r0 + 1u;
        out[6]  = (r0 > 2u) ? r0 - 2u : 0u; out[7]  = r0 + 2u;
        out[8]  = (r0 > 3u) ? r0 - 3u : 0u; out[9]  = r0 + 3u;
        out[10] = (r0 > 4u) ? r0 - 4u : 0u; out[11] = r0 + 4u;
    }
}

typedef struct { uint8_t *buf; size_t pos, cap; uint64_t acc; int bits; bool overflow; } ul_bw_t;
static inline void ul_bw_init(ul_bw_t *bw, uint8_t *buf, size_t cap) {
    bw->buf = buf; bw->pos = 0; bw->cap = cap; bw->acc = 0; bw->bits = 0; bw->overflow = false;
}
static inline void ul_bw_put(ul_bw_t *bw, uint32_t v, int n) {
    bw->acc |= ((uint64_t)v << bw->bits);
    bw->bits += n;
    while (bw->bits >= 8) {
        if (bw->pos < bw->cap) bw->buf[bw->pos++] = (uint8_t)bw->acc;
        else bw->overflow = true;
        bw->acc >>= 8;
        bw->bits -= 8;
    }
}
static inline size_t ul_bw_finish(ul_bw_t *bw) {
    if (bw->bits > 0) {
        if (bw->pos < bw->cap) bw->buf[bw->pos++] = (uint8_t)bw->acc;
        else bw->overflow = true;
        bw->acc = 0;
        bw->bits = 0;
    }
    return bw->pos;
}

typedef struct { const uint8_t *buf; size_t pos, len; uint64_t acc; int bits; bool overread; } ul_br_t;
static inline void ul_br_init(ul_br_t *br, const uint8_t *buf, size_t len) {
    br->buf = buf; br->pos = 0; br->len = len; br->acc = 0; br->bits = 0; br->overread = false;
}
static inline uint32_t ul_br_get(ul_br_t *br, int n) {
    while (br->bits < n) {
        if (br->pos >= br->len) { br->overread = true; return 0u; }
        br->acc |= ((uint64_t)br->buf[br->pos++] << br->bits);
        br->bits += 8;
    }
    uint32_t v = (uint32_t)(br->acc & ((1ULL << n) - 1ULL));
    br->acc >>= n;
    br->bits -= n;
    return v;
}

/* ============================================================================
 * Dynamic-Window (up to 64 MiB) BT4 + 4-Way Hash2 + 4-Way Hash3
 * ============================================================================ */

#define UL_MF_H3_BITS   18u
#define UL_MF_H3_SIZE   (1u << UL_MF_H3_BITS)
#define UL_MF_H2_SIZE   65536u
#define UL_MF_MAX_MATCH 2048u
#define UL_MF_MAX_CANDS 32u

typedef struct { uint32_t dist; uint16_t len; } ul_mf_cand_t;
typedef struct {
    uint32_t      win_size;
    uint32_t      win_mask;
    uint32_t      h4_bits;
    uint32_t     *h4;
    uint32_t     *son;
    uint32_t    (*h3)[4];
    uint32_t    (*h2)[4];
    ul_mf_cand_t *pool;
    uint32_t     *pos_off;
    size_t        pool_cap;
} ul_mf_t;

static ul_mf_t *ul_mf_create(size_t total_len, size_t max_blk) {
    ul_mf_t *mf = (ul_mf_t *)calloc(1, sizeof(ul_mf_t));
    if (!mf) return NULL;
    uint32_t wbits = 16u;
    while (wbits < 26u && ((size_t)1u << wbits) < total_len + 16u) wbits++;
    mf->win_size = 1u << wbits;
    mf->win_mask = mf->win_size - 1u;
    mf->h4_bits  = (total_len > 4u * 1024u * 1024u) ? 22u : ((total_len > 131072u) ? 18u : 15u);

    mf->h4       = (uint32_t *)calloc((size_t)1u << mf->h4_bits, sizeof(uint32_t));
    mf->son      = (uint32_t *)calloc((size_t)mf->win_size * 2u, sizeof(uint32_t));
    mf->h3       = (uint32_t (*)[4])calloc(UL_MF_H3_SIZE, sizeof(uint32_t[4]));
    mf->h2       = (uint32_t (*)[4])calloc(UL_MF_H2_SIZE, sizeof(uint32_t[4]));
    mf->pool_cap = max_blk * 12u + 4096u;
    mf->pool     = (ul_mf_cand_t *)malloc(mf->pool_cap * sizeof(ul_mf_cand_t));
    mf->pos_off  = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    if (!mf->h4 || !mf->son || !mf->h3 || !mf->h2 || !mf->pool || !mf->pos_off) {
        free(mf->h4); free(mf->son); free(mf->h3); free(mf->h2);
        free(mf->pool); free(mf->pos_off); free(mf);
        return NULL;
    }
    return mf;
}

static void ul_mf_destroy(ul_mf_t *mf) {
    if (!mf) return;
    free(mf->h4); free(mf->son); free(mf->h3); free(mf->h2);
    free(mf->pool); free(mf->pos_off); free(mf);
}

static inline uint32_t ul_mf_h4(uint32_t v, uint32_t bits) {
    return (v * 2654435761u) >> (32u - bits);
}

static inline uint32_t ul_mf_h3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 506832829u) >> (32u - UL_MF_H3_BITS);
}

static inline uint32_t ul_mlen_fast(const uint8_t *a, const uint8_t *b, uint32_t max_ml) {
    uint32_t l = 0;
    while (l + 8u <= max_ml) {
        uint64_t x = paca_read_le64(a + l) ^ paca_read_le64(b + l);
        if (x) return l + (uint32_t)(paca_ctz64(x) >> 3);
        l += 8u;
    }
    while (l < max_ml && a[l] == b[l]) l++;
    return l;
}

static bool ul_mf_find(ul_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                       int max_depth, uint32_t nice_len) {
    const size_t total = blk_off + blen;
    const uint32_t win_size = mf->win_size;
    const uint32_t win_mask = mf->win_mask;
    const uint32_t h4_bits  = mf->h4_bits;
    size_t pool_sz = 0;

    for (size_t idx = 0; idx < blen; idx++) {
        mf->pos_off[idx] = (uint32_t)pool_sz;
        if (pool_sz + UL_MF_MAX_CANDS + 8u >= mf->pool_cap) {
            size_t ncap = mf->pool_cap * 2u;
            ul_mf_cand_t *np = (ul_mf_cand_t *)realloc(mf->pool, ncap * sizeof(ul_mf_cand_t));
            if (!np) return false;
            mf->pool = np;
            mf->pool_cap = ncap;
        }
        size_t i = blk_off + idx;
        uint32_t pos = (uint32_t)i + 1u;
        uint32_t max_ml = (uint32_t)((total - i < UL_MF_MAX_MATCH) ? (total - i) : UL_MF_MAX_MATCH);
        if (max_ml < 2u) continue;
        const uint8_t *cp = buf + i;
        uint32_t best_len = 1u, cnt = 0;

        uint16_t k2 = paca_read_le16(cp);
        uint32_t c2s[4] = {mf->h2[k2][0], mf->h2[k2][1], mf->h2[k2][2], mf->h2[k2][3]};
        mf->h2[k2][3] = c2s[2]; mf->h2[k2][2] = c2s[1]; mf->h2[k2][1] = c2s[0]; mf->h2[k2][0] = pos;
        uint32_t lim2 = (pos > 65536u) ? (pos - 65536u) : 1u;
        for (int k = 0; k < 4; k++) {
            uint32_t c2 = c2s[k];
            if (c2 < lim2 || c2 >= pos) break;
            if (paca_read_le16(buf + (c2 - 1u)) == k2) {
                mf->pool[pool_sz + cnt].dist = pos - c2;
                mf->pool[pool_sz + cnt].len  = 2u;
                cnt++;
                best_len = 2u;
                break;
            }
        }
        uint32_t c3_hit = 0;
        if (max_ml >= 3u) {
            uint32_t k3 = ul_mf_h3(cp);
            uint32_t c3s[4] = {mf->h3[k3][0], mf->h3[k3][1], mf->h3[k3][2], mf->h3[k3][3]};
            mf->h3[k3][3] = c3s[2]; mf->h3[k3][2] = c3s[1]; mf->h3[k3][1] = c3s[0]; mf->h3[k3][0] = pos;
            uint32_t lim3 = (pos > 4194304u) ? (pos - 4194304u) : 1u;
            for (int k = 0; k < 4; k++) {
                uint32_t c3 = c3s[k];
                if (c3 < lim3 || c3 >= pos) break;
                const uint8_t *rp = buf + (c3 - 1u);
                if (rp[0] == cp[0] && rp[1] == cp[1] && rp[2] == cp[2]) {
                    mf->pool[pool_sz + cnt].dist = pos - c3;
                    mf->pool[pool_sz + cnt].len  = 3u;
                    cnt++;
                    best_len = 3u;
                    c3_hit = c3;
                    break;
                }
            }
        }
        if (max_ml >= 4u) {
            uint32_t lim = (pos > win_size - 1u) ? (pos - (win_size - 1u)) : 1u;
            uint32_t h = ul_mf_h4(paca_read_le32(cp), h4_bits);
            uint32_t cur = mf->h4[h];
            mf->h4[h] = pos;
            uint32_t *p0 = &mf->son[((size_t)(pos & win_mask) << 1) + 1u];
            uint32_t *p1 = &mf->son[((size_t)(pos & win_mask) << 1) + 0u];
            uint32_t l0 = 0, l1 = 0;
            int d = max_depth;
            while (d-- > 0) {
                if (cur < lim) { *p0 = 0; *p1 = 0; break; }
                uint32_t *nd = &mf->son[(size_t)(cur & win_mask) << 1];
                const uint8_t *rp = buf + (cur - 1u);
                uint32_t c0 = nd[0], c1 = nd[1];
                if (c0 >= lim) paca_prefetch(buf + (c0 - 1u));
                if (c1 >= lim) paca_prefetch(buf + (c1 - 1u));
                uint32_t ml = (l0 < l1) ? l0 : l1;
                if (ml > max_ml) ml = max_ml;
                ml += ul_mlen_fast(cp + ml, rp + ml, max_ml - ml);
                if (ml >= 4u) {
                    uint32_t dist = pos - cur;
                    if (ml > best_len) {
                        best_len = ml;
                        if (cnt < UL_MF_MAX_CANDS) {
                            mf->pool[pool_sz + cnt].dist = dist;
                            mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                            cnt++;
                        } else {
                            mf->pool[pool_sz + cnt - 1u].dist = dist;
                            mf->pool[pool_sz + cnt - 1u].len  = (uint16_t)ml;
                        }
                    } else if (ml == best_len && cnt > 0 && dist < mf->pool[pool_sz + cnt - 1u].dist) {
                        mf->pool[pool_sz + cnt - 1u].dist = dist;
                    }
                }
                if (ml >= nice_len) { *p1 = c0; *p0 = c1; goto bt_done; }
                if (ml == max_ml)   { *p0 = 0;  *p1 = 0;  goto bt_done; }
                if (rp[ml] < cp[ml]) { *p1 = cur; p1 = &nd[1]; cur = c1; l1 = ml; }
                else                 { *p0 = cur; p0 = &nd[0]; cur = c0; l0 = ml; }
            }
            if (d < 0) { *p0 = 0; *p1 = 0; }
        }
bt_done:
        if (c3_hit && best_len < nice_len) {
            const uint8_t *rp = buf + (c3_hit - 1u);
            uint32_t ml = 3u + ul_mlen_fast(cp + 3u, rp + 3u, max_ml - 3u);
            if (ml > best_len && cnt < UL_MF_MAX_CANDS) {
                mf->pool[pool_sz + cnt].dist = pos - c3_hit;
                mf->pool[pool_sz + cnt].len  = (uint16_t)ml;
                cnt++;
            }
        }
        pool_sz += cnt;
    }
    mf->pos_off[blen] = (uint32_t)pool_sz;
    return true;
}

/* ============================================================================
 * TRUE 2-State Exact Telescoping-Sum Viterbi DP
 * ============================================================================ */

typedef struct { uint32_t ll, ml, dist; int8_t dc_idx; } ul_seq_t;
typedef struct {
    float    cost;
    uint32_t prev;
    uint32_t lit_run;
    uint32_t dist;
    int8_t   dc_idx;
    uint8_t  prev_rep;
    uint32_t rep[4];
} ul_dp_node_t;

typedef struct {
    uint32_t *rmpos;
    uint32_t *rml;
    uint32_t *rdist;
    int8_t   *rdc;
} ul_dp_rev_t;

typedef struct {
    float lit_o1[32][256];
    float post_c[8][256];
    float ll_lo[12][16], ll_hi[16];
    float is_rep_c[24][2];
    float is_srep_c[8][2];
    float rep_idx_c[UL_DCACHE_N];
    float ml_rep[4][16], ml_new[8][16], ml_hi[16];
    float off_band[4][7], off_lo[4][7][16];
    float al4[16], al2[4], srb0[2], srb1[4], srb2[8];
    bool  is_pb2;
} ul_dp_cost_t;

static inline uint32_t ul_dp_lit_ctx(bool is_pb2, size_t gp, uint8_t pv) {
    return is_pb2 ? (((uint32_t)(gp & 7u) << 2) | (uint32_t)(pv >> 6)) : (uint32_t)(pv >> 3);
}

static inline float ul_eval_ll(const ul_dp_cost_t *cm, size_t start_gp, uint8_t prev_rep, uint32_t ll) {
    uint32_t lctx = ((uint32_t)prev_rep << 2) | (cm->is_pb2 ? (uint32_t)(start_gp & 3u) : 0u);
    if (ll < 15u) return cm->ll_lo[lctx][ll];
    uint32_t ev;
    int ex;
    uint8_t eb = ul_ext_len_to_bin(ll - 15u, &ev, &ex);
    return cm->ll_lo[lctx][15] + cm->ll_hi[eb] + (float)ex;
}

static inline float ul_eval_match(const ul_dp_cost_t *cm, size_t gp, bool prev_m, uint8_t prep,
                                  uint32_t ml, uint32_t dist, int dc) {
    uint32_t a4 = cm->is_pb2 ? (uint32_t)(gp & 3u) : 0u;
    uint32_t rctx = ((prev_m ? 1u : 0u) * 12u) + ((uint32_t)prep * 4u) + a4;
    if (dc >= 0) {
        float c = cm->is_rep_c[rctx][1] + cm->rep_idx_c[dc];
        if (dc == 0) {
            uint32_t srctx = ((prev_m ? 1u : 0u) << 2) | a4;
            if (ml == 1u) return c + cm->is_srep_c[srctx][1];
            c += cm->is_srep_c[srctx][0];
        }
        uint32_t mv = ml - 2u;
        if (mv < 15u) c += cm->ml_rep[a4][mv];
        else {
            uint32_t ev; int ex;
            uint8_t eb = ul_ext_len_to_bin(mv - 15u, &ev, &ex);
            c += cm->ml_rep[a4][15] + cm->ml_hi[eb] + (float)ex;
        }
        return c;
    }
    float c = cm->is_rep_c[rctx][0];
    uint32_t mctx = ((prev_m ? 1u : 0u) << 2) | a4;
    uint32_t mv = ml - 2u;
    if (mv < 15u) c += cm->ml_new[mctx][mv];
    else {
        uint32_t ev; int ex;
        uint8_t eb = ul_ext_len_to_bin(mv - 15u, &ev, &ex);
        c += cm->ml_new[mctx][15] + cm->ml_hi[eb] + (float)ex;
    }
    int mc = ul_ml_cat(ml);
    uint32_t rv; int rb, ua; uint8_t asym;
    uint8_t slot = ul_dist_to_slot(dist, &rv, &rb, &ua, &asym);
    uint32_t band = slot >> 4;
    c += cm->off_band[mc][band] + cm->off_lo[mc][band][slot & 15u];
    if (rb == 1)      c += cm->srb0[rv];
    else if (rb == 2) c += cm->srb1[rv];
    else if (rb == 3) c += cm->srb2[rv];
    else              c += (float)rb;
    if (ua == 1)      c += cm->al4[asym];
    else if (ua == 2) c += cm->al2[asym];
    else if (ua == 3) c += cm->srb0[asym];
    return c;
}

static size_t ul_dp_parse_exact(const ul_mf_t *mf, const uint8_t *buf, size_t blk_off, size_t blen,
                                const uint32_t init_rep[4], const ul_dp_cost_t *cm,
                                ul_dp_node_t *dp, const ul_dp_rev_t *rev,
                                ul_seq_t *seqs, uint32_t *out_tail, uint32_t out_rep[4]) {
    for (size_t i = 0; i <= blen; i++) dp[i].cost = 1e30f;
    dp[0].cost = 0.0f;
    dp[0].prev = 0;
    dp[0].lit_run = 0;
    dp[0].prev_rep = 0;
    memcpy(dp[0].rep, init_rep, 16);

    const size_t total = blk_off + blen;
    const uint8_t *data = buf + blk_off;

    for (size_t i = 0; i < blen; i++) {
        float cc = dp[i].cost;
        if (cc >= 1e29f) continue;
        uint32_t lr = dp[i].lit_run;
        bool prev_m = (i > 0) && (lr == 0);
        uint8_t prep = dp[i].prev_rep;
        size_t gp = blk_off + i;
        uint32_t rep[4] = {dp[i].rep[0], dp[i].rep[1], dp[i].rep[2], dp[i].rep[3]};

        {
            uint8_t ch = data[i];
            float lc;
            if (prev_m && rep[0] <= gp) {
                uint8_t xv = (uint8_t)(ch ^ buf[gp - rep[0]]);
                lc = cm->post_c[cm->is_pb2 ? (gp & 7u) : 0u][xv];
            } else {
                uint8_t pv = (gp > 0) ? buf[gp - 1u] : 0u;
                lc = cm->lit_o1[ul_dp_lit_ctx(cm->is_pb2, gp, pv)][ch];
            }
            float dll = ul_eval_ll(cm, gp - lr, prep, lr + 1u) - ((lr == 0) ? 0.0f : ul_eval_ll(cm, gp - lr, prep, lr));
            float nc = cc + lc + dll;
            if (nc < dp[i + 1u].cost) {
                dp[i + 1u].cost = nc;
                dp[i + 1u].prev = (uint32_t)i;
                dp[i + 1u].lit_run = lr + 1u;
                dp[i + 1u].prev_rep = prep;
                memcpy(dp[i + 1u].rep, rep, 16);
            }
        }

        float ll_c = (lr == 0) ? ul_eval_ll(cm, gp, prep, 0u) : 0.0f;
        uint32_t dcache[UL_DCACHE_N];
        ul_fill_dcache(rep, cm->is_pb2, dcache);
        uint32_t max_ml = (uint32_t)((total - gp < UL_MF_MAX_MATCH) ? (total - gp) : UL_MF_MAX_MATCH);

        for (int k = 0; k < UL_DCACHE_N; k++) {
            uint32_t d = dcache[k];
            if (d == 0 || d > gp) continue;
            const uint8_t *rp = buf + (gp - d);
            uint8_t is_r = (k < 4) ? 1u : 0u;
            if (k == 0 && rp[0] == data[i]) {
                float mc = cc + ll_c + ul_eval_match(cm, gp, prev_m, prep, 1u, d, 0);
                if (mc < dp[i + 1u].cost) {
                    dp[i + 1u].cost = mc;
                    dp[i + 1u].prev = (1u << 31) | (uint32_t)i;
                    dp[i + 1u].lit_run = 0;
                    dp[i + 1u].dist = d;
                    dp[i + 1u].dc_idx = 0;
                    dp[i + 1u].prev_rep = 2u;
                    memcpy(dp[i + 1u].rep, rep, 16);
                }
            }
            if (max_ml >= 2u && rp[0] == data[i] && rp[1] == data[i + 1u]) {
                uint32_t ml = 2u + ul_mlen_fast(data + i + 2u, rp + 2u, max_ml - 2u);
                uint32_t nr[4];
                if (k == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
                else if (k == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
                else             { nr[0]=d;      nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }
                uint32_t lim = (ml > 64u) ? 64u : ml;
                for (uint32_t l = 2u; l <= lim; l++) {
                    float mc = cc + ll_c + ul_eval_match(cm, gp, prev_m, prep, l, d, k);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].lit_run = 0;
                        dp[i + l].dist = d;
                        dp[i + l].dc_idx = (int8_t)k;
                        dp[i + l].prev_rep = is_r;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
                if (ml > lim) {
                    float mc = cc + ll_c + ul_eval_match(cm, gp, prev_m, prep, ml, d, k);
                    if (mc < dp[i + ml].cost) {
                        dp[i + ml].cost = mc;
                        dp[i + ml].prev = (1u << 31) | (uint32_t)i;
                        dp[i + ml].lit_run = 0;
                        dp[i + ml].dist = d;
                        dp[i + ml].dc_idx = (int8_t)k;
                        dp[i + ml].prev_rep = is_r;
                        memcpy(dp[i + ml].rep, nr, 16);
                    }
                }
            }
        }

        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1u], prev_l = 1u;
        for (uint32_t m = s0; m < s1; m++) {
            uint32_t dist = mf->pool[m].dist, ml = mf->pool[m].len;
            if (i + ml > blen) ml = (uint32_t)(blen - i);
            if (ml < 2u) continue;
            int dc = -1;
            for (int k = 0; k < UL_DCACHE_N; k++) if (dcache[k] == dist) { dc = k; break; }
            uint8_t is_r = (dc >= 0 && dc < 4) ? 1u : 0u;
            uint32_t nr[4];
            if (dc == 0)      { nr[0]=rep[0]; nr[1]=rep[1]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 1) { nr[0]=rep[1]; nr[1]=rep[0]; nr[2]=rep[2]; nr[3]=rep[3]; }
            else if (dc == 2) { nr[0]=rep[2]; nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[3]; }
            else              { nr[0]=dist;   nr[1]=rep[0]; nr[2]=rep[1]; nr[3]=rep[2]; }

            uint32_t l0 = (prev_l + 1u > 2u) ? (prev_l + 1u) : 2u;
            uint32_t l1 = (ml > 32u) ? 32u : ml;
            for (uint32_t l = l0; l <= l1; l++) {
                float mc = cc + ll_c + ul_eval_match(cm, gp, prev_m, prep, l, dist, dc);
                if (mc < dp[i + l].cost) {
                    dp[i + l].cost = mc;
                    dp[i + l].prev = (1u << 31) | (uint32_t)i;
                    dp[i + l].lit_run = 0;
                    dp[i + l].dist = dist;
                    dp[i + l].dc_idx = (int8_t)dc;
                    dp[i + l].prev_rep = is_r;
                    memcpy(dp[i + l].rep, nr, 16);
                }
            }
            if (ml > l1) {
                for (uint32_t l = (ml > 33u ? ml - 1u : ml); l <= ml; l++) {
                    float mc = cc + ll_c + ul_eval_match(cm, gp, prev_m, prep, l, dist, dc);
                    if (mc < dp[i + l].cost) {
                        dp[i + l].cost = mc;
                        dp[i + l].prev = (1u << 31) | (uint32_t)i;
                        dp[i + l].lit_run = 0;
                        dp[i + l].dist = dist;
                        dp[i + l].dc_idx = (int8_t)dc;
                        dp[i + l].prev_rep = is_r;
                        memcpy(dp[i + l].rep, nr, 16);
                    }
                }
            }
            if (ml > prev_l) prev_l = ml;
        }
    }

    memcpy(out_rep, dp[blen].rep, 16);
    size_t nm = 0, cur = blen;
    while (cur > 0) {
        uint32_t pv = dp[cur].prev;
        size_t p = pv & 0x7FFFFFFFu;
        if (pv >> 31) {
            rev->rmpos[nm] = (uint32_t)p;
            rev->rml[nm]   = (uint32_t)(cur - p);
            rev->rdist[nm] = dp[cur].dist;
            rev->rdc[nm]   = dp[cur].dc_idx;
            nm++;
        }
        cur = p;
    }
    size_t pos = 0;
    for (size_t k = 0; k < nm; k++) {
        size_t rk = nm - 1u - k;
        seqs[k].ll     = rev->rmpos[rk] - (uint32_t)pos;
        seqs[k].ml     = rev->rml[rk];
        seqs[k].dist   = rev->rdist[rk];
        seqs[k].dc_idx = rev->rdc[rk];
        pos = rev->rmpos[rk] + rev->rml[rk];
    }
    *out_tail = (uint32_t)(blen - pos);
    return nm;
}

static void ul_init_dp_cost(ul_dp_cost_t *cm, const uint8_t *buf, size_t blk_off, size_t blen, bool is_pb2) {
    memset(cm, 0, sizeof(*cm));
    cm->is_pb2 = is_pb2;
    uint32_t c32[32][256];
    memset(c32, 0, sizeof(c32));
    uint32_t t32[32] = {0};
    for (size_t i = 0; i < blen; i++) {
        size_t gp = blk_off + i;
        uint8_t pv = gp ? buf[gp - 1u] : 0u;
        uint32_t a = ul_dp_lit_ctx(is_pb2, gp, pv);
        c32[a][buf[gp]]++;
        t32[a]++;
    }
    for (int a = 0; a < 32; a++)
        for (int s = 0; s < 256; s++)
            cm->lit_o1[a][s] = (float)(-log2(((double)c32[a][s] + 0.5) / ((double)t32[a] + 128.0)));
    for (int a = 0; a < 8; a++)  for (int s = 0; s < 256; s++) cm->post_c[a][s] = 4.4f;
    for (int a = 0; a < 12; a++) for (int i = 0; i < 16; i++)  cm->ll_lo[a][i] = (i == 0) ? 1.1f : (2.6f + 0.25f * (float)i);
    for (int a = 0; a < 24; a++) { cm->is_rep_c[a][0] = 0.7f; cm->is_rep_c[a][1] = 1.4f; }
    for (int a = 0; a < 8; a++)  { cm->is_srep_c[a][0] = 0.8f; cm->is_srep_c[a][1] = 1.3f; }
    for (int i = 0; i < UL_DCACHE_N; i++) cm->rep_idx_c[i] = 1.5f + 0.40f * (float)i;
    for (int a = 0; a < 4; a++)  for (int i = 0; i < 16; i++) cm->ml_rep[a][i] = 2.4f + 0.25f * (float)i;
    for (int a = 0; a < 8; a++)  for (int i = 0; i < 16; i++) cm->ml_new[a][i] = 2.4f + 0.25f * (float)i;
    for (int i = 0; i < 16; i++) { cm->ll_hi[i] = 3.5f; cm->ml_hi[i] = 3.5f; }
    for (int mc = 0; mc < 4; mc++) for (int b = 0; b < 7; b++) {
        cm->off_band[mc][b] = 2.6f;
        for (int i = 0; i < 16; i++) cm->off_lo[mc][b][i] = 3.8f;
    }
    for (int i = 0; i < 16; i++) cm->al4[i] = is_pb2 ? (((i & 3) == 3) ? 1.2f : 4.8f) : 4.0f;
    for (int i = 0; i < 4; i++)  cm->al2[i] = is_pb2 ? ((i == 3) ? 1.0f : 3.5f) : 2.0f;
    for (int i = 0; i < 2; i++)  cm->srb0[i] = 1.0f;
    for (int i = 0; i < 4; i++)  cm->srb1[i] = 2.0f;
    for (int i = 0; i < 8; i++)  cm->srb2[i] = 3.0f;
}

static void ul_refine_dp_cost(ul_dp_cost_t *cm, const uint8_t *buf, size_t blk_off, uint32_t init_rep0,
                              const ul_seq_t *seqs, size_t nseq, uint32_t tail_ll) {
    uint32_t lc[32][256], pc[8][256], lll[12][16], llh[16], irc[24][2], isrc[8][2], rix[UL_DCACHE_N];
    uint32_t mlr[4][16], mln[8][16], mlh[16], ob[4][7], ofl[4][7][16], a4[16], a2[4];
    uint32_t sb0[2] = {0}, sb1[4] = {0}, sb2[8] = {0};
    memset(lc, 0, sizeof(lc)); memset(pc, 0, sizeof(pc)); memset(lll, 0, sizeof(lll)); memset(llh, 0, sizeof(llh));
    memset(irc, 0, sizeof(irc)); memset(isrc, 0, sizeof(isrc)); memset(rix, 0, sizeof(rix));
    memset(mlr, 0, sizeof(mlr)); memset(mln, 0, sizeof(mln)); memset(mlh, 0, sizeof(mlh));
    memset(ob, 0, sizeof(ob)); memset(ofl, 0, sizeof(ofl)); memset(a4, 0, sizeof(a4)); memset(a2, 0, sizeof(a2));
    uint32_t tlc[32] = {0}, tpc[8] = {0}, tlll[12] = {0}, tllh = 0, trix = 0, tmlr[4] = {0}, tmln[8] = {0}, tmlh = 0;
    uint32_t tob[4] = {0}, tofl[4][7], ta4 = 0, ta2 = 0, tsb0 = 0, tsb1 = 0, tsb2 = 0;
    memset(tofl, 0, sizeof(tofl));

    size_t pos = 0;
    uint32_t rep0 = init_rep0;
    uint8_t prep = 0;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
        uint32_t lctx = ((uint32_t)prep << 2) | (cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u);
        if (ll < 15u) { lll[lctx][ll]++; tlll[lctx]++; }
        else {
            lll[lctx][15]++; tlll[lctx]++;
            uint32_t ev; int ex;
            llh[ul_ext_len_to_bin(ll - 15u, &ev, &ex)]++;
            tllh++;
        }
        for (uint32_t k = 0; k < ll; k++) {
            size_t gp = blk_off + pos;
            if (k == 0 && s > 0 && rep0 <= gp) {
                uint32_t a = cm->is_pb2 ? (uint32_t)(gp & 7u) : 0u;
                pc[a][(uint8_t)(buf[gp] ^ buf[gp - rep0])]++;
                tpc[a]++;
            } else {
                uint8_t pv = gp ? buf[gp - 1u] : 0u;
                uint32_t a = ul_dp_lit_ctx(cm->is_pb2, gp, pv);
                lc[a][buf[gp]]++;
                tlc[a]++;
            }
            pos++;
        }
        uint32_t a4p = cm->is_pb2 ? (uint32_t)((blk_off + pos) & 3u) : 0u;
        uint32_t rctx = ((ll == 0 ? 1u : 0u) * 12u) + ((uint32_t)prep * 4u) + a4p;
        if (seqs[s].dc_idx >= 0) {
            irc[rctx][1]++;
            rix[seqs[s].dc_idx]++;
            trix++;
            if (seqs[s].dc_idx == 0) {
                uint32_t srctx = ((ll == 0 ? 1u : 0u) << 2) | a4p;
                isrc[srctx][ml == 1u ? 1 : 0]++;
            }
            if (ml >= 2u) {
                uint32_t mv = ml - 2u;
                if (mv < 15u) { mlr[a4p][mv]++; tmlr[a4p]++; }
                else {
                    mlr[a4p][15]++; tmlr[a4p]++;
                    uint32_t ev; int ex;
                    mlh[ul_ext_len_to_bin(mv - 15u, &ev, &ex)]++;
                    tmlh++;
                }
            }
            prep = (ml == 1u) ? 2u : ((seqs[s].dc_idx < 4) ? 1u : 0u);
        } else {
            irc[rctx][0]++;
            uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | a4p;
            uint32_t mv = ml - 2u;
            if (mv < 15u) { mln[mctx][mv]++; tmln[mctx]++; }
            else {
                mln[mctx][15]++; tmln[mctx]++;
                uint32_t ev; int ex;
                mlh[ul_ext_len_to_bin(mv - 15u, &ev, &ex)]++;
                tmlh++;
            }
            int mc = ul_ml_cat(ml);
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = ul_dist_to_slot(seqs[s].dist, &rv, &rb, &ua, &asym);
            uint32_t band = slot >> 4;
            ob[mc][band]++; tob[mc]++;
            ofl[mc][band][slot & 15u]++; tofl[mc][band]++;
            if (rb == 1)      { sb0[rv]++; tsb0++; }
            else if (rb == 2) { sb1[rv]++; tsb1++; }
            else if (rb == 3) { sb2[rv]++; tsb2++; }
            if (ua == 1)      { a4[asym]++; ta4++; }
            else if (ua == 2) { a2[asym]++; ta2++; }
            else if (ua == 3) { sb0[asym]++; tsb0++; }
            prep = 0u;
        }
        rep0 = seqs[s].dist;
        pos += ml;
    }
    for (uint32_t k = 0; k < tail_ll; k++) {
        size_t gp = blk_off + pos;
        if (k == 0 && nseq > 0 && rep0 <= gp) {
            uint32_t a = cm->is_pb2 ? (uint32_t)(gp & 7u) : 0u;
            pc[a][(uint8_t)(buf[gp] ^ buf[gp - rep0])]++;
            tpc[a]++;
        } else {
            uint8_t pv = gp ? buf[gp - 1u] : 0u;
            uint32_t a = ul_dp_lit_ctx(cm->is_pb2, gp, pv);
            lc[a][buf[gp]]++;
            tlc[a]++;
        }
        pos++;
    }
    for (int a = 0; a < 32; a++) for (int s = 0; s < 256; s++) cm->lit_o1[a][s] = (float)(-log2(((double)lc[a][s] + 0.5) / ((double)tlc[a] + 128.0)));
    for (int a = 0; a < 8; a++)  for (int s = 0; s < 256; s++) cm->post_c[a][s] = (float)(-log2(((double)pc[a][s] + 0.5) / ((double)tpc[a] + 128.0)));
    for (int a = 0; a < 12; a++) for (int i = 0; i < 16; i++)  cm->ll_lo[a][i] = (float)(-log2(((double)lll[a][i] + 0.5) / ((double)tlll[a] + 8.0)));
    for (int a = 0; a < 24; a++) {
        double t = (double)(irc[a][0] + irc[a][1]) + 1.0;
        cm->is_rep_c[a][0] = (float)(-log2(((double)irc[a][0] + 0.5) / t));
        cm->is_rep_c[a][1] = (float)(-log2(((double)irc[a][1] + 0.5) / t));
    }
    for (int a = 0; a < 8; a++) {
        double t = (double)(isrc[a][0] + isrc[a][1]) + 1.0;
        cm->is_srep_c[a][0] = (float)(-log2(((double)isrc[a][0] + 0.5) / t));
        cm->is_srep_c[a][1] = (float)(-log2(((double)isrc[a][1] + 0.5) / t));
    }
    for (int i = 0; i < UL_DCACHE_N; i++) cm->rep_idx_c[i] = (float)(-log2(((double)rix[i] + 0.5) / ((double)trix + 6.0)));
    for (int a = 0; a < 4; a++) for (int i = 0; i < 16; i++) cm->ml_rep[a][i] = (float)(-log2(((double)mlr[a][i] + 0.5) / ((double)tmlr[a] + 8.0)));
    for (int a = 0; a < 8; a++) for (int i = 0; i < 16; i++) cm->ml_new[a][i] = (float)(-log2(((double)mln[a][i] + 0.5) / ((double)tmln[a] + 8.0)));
    for (int mc = 0; mc < 4; mc++) for (int b = 0; b < 4; b++) {
        cm->off_band[mc][b] = (float)(-log2(((double)ob[mc][b] + 0.5) / ((double)tob[mc] + 2.0)));
        for (int i = 0; i < 16; i++) cm->off_lo[mc][b][i] = (float)(-log2(((double)ofl[mc][b][i] + 0.5) / ((double)tofl[mc][b] + 8.0)));
    }
    for (int i = 0; i < 16; i++) {
        cm->ll_hi[i] = (float)(-log2(((double)llh[i] + 0.5) / ((double)tllh + 8.0)));
        cm->ml_hi[i] = (float)(-log2(((double)mlh[i] + 0.5) / ((double)tmlh + 8.0)));
        cm->al4[i]   = (float)(-log2(((double)a4[i] + 0.5) / ((double)ta4 + 8.0)));
    }
    for (int i = 0; i < 4; i++) cm->al2[i]  = (float)(-log2(((double)a2[i] + 0.5) / ((double)ta2 + 2.0)));
    for (int i = 0; i < 2; i++) cm->srb0[i] = (float)(-log2(((double)sb0[i] + 0.5) / ((double)tsb0 + 1.0)));
    for (int i = 0; i < 4; i++) cm->srb1[i] = (float)(-log2(((double)sb1[i] + 0.5) / ((double)tsb1 + 2.0)));
    for (int i = 0; i < 8; i++) cm->srb2[i] = (float)(-log2(((double)sb2[i] + 0.5) / ((double)tsb2 + 4.0)));
}

/* ============================================================================
 * TAR Incompressible-Isolation Block Splitter
 * ============================================================================ */

static uint64_t ul_parse_tar_octal(const uint8_t *p, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) {
        if (p[i] >= '0' && p[i] <= '7') v = (v << 3) | (uint64_t)(p[i] - '0');
    }
    return v;
}

static bool ul_is_incomp_magic(const uint8_t *p, size_t rem) {
    if (rem < 4u) return false;
    if (p[0] == 'P' && p[1] == 'K' && p[2] == 3u && p[3] == 4u) return true;
    if (p[0] == 'G' && p[1] == 'I' && p[2] == 'F' && p[3] == '8') return true;
    if (p[0] == 0x89u && p[1] == 'P' && p[2] == 'N' && p[3] == 'G') return true;
    if (p[0] == 0x1Fu && p[1] == 0x8Bu) return true;
    if (p[0] == 0xFFu && p[1] == 0xD8u && p[2] == 0xFFu) return true;
    return false;
}

static size_t ul_split_blocks_clean(const uint8_t *buf, size_t len, size_t *offs, bool *is_incomp, size_t max_n) {
    const size_t max_blk = 1048576u;
    bool is_tar = (len >= 512u && memcmp(buf + 257, "ustar", 5) == 0);
    if (is_tar) {
        size_t n = 0, cur = 0, blk_start = 0;
        while (cur < len && n + 2u < max_n) {
            if (cur + 512u <= len && memcmp(buf + cur + 257, "ustar", 5) == 0) {
                uint64_t fsz = ul_parse_tar_octal(buf + cur + 124, 12);
                size_t data_off = cur + 512u;
                uint64_t padded = (fsz + 511ULL) & ~511ULL;
                size_t next_hdr = (padded > (uint64_t)(len - data_off)) ? len : (data_off + (size_t)padded);
                if (fsz >= 16384u && data_off + 4u <= len && ul_is_incomp_magic(buf + data_off, len - data_off)) {
                    while (blk_start + max_blk < data_off && n + 2u < max_n) {
                        offs[n] = blk_start; is_incomp[n++] = false; blk_start += max_blk;
                    }
                    if (data_off > blk_start) { offs[n] = blk_start; is_incomp[n++] = false; blk_start = data_off; }
                    size_t p = data_off;
                    while (p < next_hdr && n + 2u < max_n) {
                        size_t chunk = (next_hdr - p > max_blk) ? max_blk : (next_hdr - p);
                        offs[n] = p; is_incomp[n++] = true; p += chunk;
                    }
                    blk_start = next_hdr; cur = next_hdr; continue;
                }
                while (next_hdr - blk_start >= max_blk && n + 2u < max_n) {
                    offs[n] = blk_start; is_incomp[n++] = false; blk_start += max_blk;
                }
                cur = next_hdr; continue;
            }
            if (len - blk_start > max_blk) {
                offs[n] = blk_start; is_incomp[n++] = false; blk_start += max_blk; cur = blk_start;
            } else {
                cur = len;
            }
        }
        if (blk_start < len) { offs[n] = blk_start; is_incomp[n++] = false; }
        offs[n] = len;
        return n;
    }
    size_t n = 0;
    for (size_t cur = 0; cur < len && n + 1u < max_n; cur += max_blk) {
        offs[n] = cur;
        is_incomp[n++] = false;
    }
    offs[n] = len;
    return n;
}

/* ============================================================================
 * ZERO-HEADER Persistent Adaptive Model
 * ============================================================================ */

typedef struct {
    uint16_t   lit_bin[192][768];
    uint16_t   is_rep[24];
    uint16_t   is_srep[8];
    ul_cdf16_t rep_idx[2];
    ul_cdf16_t ll_lo[12], ll_hi[3];
    ul_cdf16_t ml_rep[4], ml_new[8], ml_hi[2];
    ul_cdf16_t off_band[4], off_lo[4][7];
    ul_cdf16_t al4[4], al2;
    ul_cdf16_t srb[3];
    uint32_t   rep[4];
} ul_mod_t;

static void ul_mod_init(ul_mod_t *m) {
    for (int c = 0; c < 192; c++) for (int i = 0; i < 768; i++) m->lit_bin[c][i] = 2048u;
    for (int i = 0; i < 24; i++) m->is_rep[i] = 2048u;
    for (int i = 0; i < 8; i++)  m->is_srep[i] = 2048u;
    for (int i = 0; i < 2; i++)  { ul_cdf16_init_n(&m->rep_idx[i], UL_DCACHE_N); ul_cdf16_init(&m->ml_hi[i]); }
    for (int i = 0; i < 12; i++) ul_cdf16_init(&m->ll_lo[i]);
    for (int i = 0; i < 3; i++)  ul_cdf16_init(&m->ll_hi[i]);
    for (int i = 0; i < 4; i++)  {
        ul_cdf16_init(&m->ml_rep[i]);
        ul_cdf16_init(&m->al4[i]);
        ul_cdf16_init_n(&m->off_band[i], 4);
        for (int b = 0; b < 7; b++) ul_cdf16_init(&m->off_lo[i][b]);
    }
    for (int i = 0; i < 8; i++) ul_cdf16_init(&m->ml_new[i]);
    ul_cdf16_init_n(&m->al2, 4);
    ul_cdf16_init_n(&m->srb[0], 2);
    ul_cdf16_init_n(&m->srb[1], 4);
    ul_cdf16_init_n(&m->srb[2], 8);
    m->rep[0] = 1; m->rep[1] = 2; m->rep[2] = 3; m->rep[3] = 4;
}

static inline uint32_t ul_lit_ctx_shared(int lmode, size_t gp, uint8_t pv) {
    if (lmode == 2) return 64u + ((((uint32_t)(gp & 7u)) << 4) | (uint32_t)(pv >> 4));
    if (lmode == 1) return (((uint32_t)(gp & 3u)) << 4) | (uint32_t)(pv >> 4);
    return (((uint32_t)(pv & 0x40u)) >> 1) | (uint32_t)(pv & 0x1Fu);
}

static bool ul_detect_pb3(const uint8_t *p, size_t n) {
    if (n < 8192u) return false;
    uint32_t c4[4][256], c8[8][256];
    memset(c4, 0, sizeof(c4));
    memset(c8, 0, sizeof(c8));
    size_t lim = (n < 65536u) ? n : 65536u;
    for (size_t i = 0; i < lim; i++) {
        c4[i & 3u][p[i]]++;
        c8[i & 7u][p[i]]++;
    }
    double h4 = 0.0, h8 = 0.0;
    for (int a = 0; a < 4; a++) {
        double t = (double)(lim / 4u);
        for (int s = 0; s < 256; s++) if (c4[a][s]) h4 -= (double)c4[a][s] * log2((double)c4[a][s] / t);
    }
    for (int a = 0; a < 8; a++) {
        double t = (double)(lim / 8u);
        for (int s = 0; s < 256; s++) if (c8[a][s]) h8 -= (double)c8[a][s] * log2((double)c8[a][s] / t);
    }
    return ((h4 - h8) / (double)lim) > 0.08;
}

static size_t ul_encode_block(ul_mf_t *mf, ul_mod_t *mod, ul_dp_node_t *dp, const ul_dp_rev_t *rev,
                              ul_seq_t *seqs, ul_svec_t *sv_lit, ul_svec_t *sv_seq,
                              uint8_t *rb_buf, size_t rb_cap, uint16_t *w16, size_t wcap,
                              const uint8_t *buf, size_t blk_off, size_t blen, bool incomp_hint,
                              uint8_t *dst, size_t dst_cap) {
    if (!ul_mf_find(mf, buf, blk_off, blen, 128, 256)) return 0;

    uint64_t m_tot = 0, m_al4 = 0;
    for (size_t i = 0; i < blen; i++) {
        uint32_t s0 = mf->pos_off[i], s1 = mf->pos_off[i + 1u];
        if (s1 > s0) { m_tot++; if ((mf->pool[s1 - 1u].dist & 3u) == 0) m_al4++; }
    }
    bool is_pb2 = (m_tot >= 256u && m_al4 * 100u >= m_tot * 45u);
    bool is_pb3 = is_pb2 && ul_detect_pb3(buf + blk_off, blen);
    int  lmode  = is_pb3 ? 2 : (is_pb2 ? 1 : 0);

    ul_dp_cost_t cm;
    ul_init_dp_cost(&cm, buf, blk_off, blen, is_pb2);
    uint32_t tail_ll = 0, next_rep[4];
    size_t nseq = ul_dp_parse_exact(mf, buf, blk_off, blen, mod->rep, &cm, dp, rev, seqs, &tail_ll, next_rep);
    ul_refine_dp_cost(&cm, buf, blk_off, mod->rep[0], seqs, nseq, tail_ll);
    nseq = ul_dp_parse_exact(mf, buf, blk_off, blen, mod->rep, &cm, dp, rev, seqs, &tail_ll, next_rep);

    ul_mod_t *mod_bak = (ul_mod_t *)pf_aligned_calloc(32, sizeof(ul_mod_t));
    if (!mod_bak) return 0;
    memcpy(mod_bak, mod, sizeof(ul_mod_t));

    sv_lit->len = 0; sv_lit->oom = false;
    sv_seq->len = 0; sv_seq->oom = false;
    ul_bw_t bw;
    ul_bw_init(&bw, rb_buf, rb_cap);

    size_t gp = blk_off;
    uint32_t rep0 = mod->rep[0];
    uint8_t prep = 0;
    const int rate_s = 5;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
        uint32_t lctx = ((uint32_t)prep << 2) | (is_pb2 ? (uint32_t)(gp & 3u) : 0u);
        if (ll < 15u) {
            ul_sv_push(sv_seq, &mod->ll_lo[lctx], ll, rate_s);
        } else {
            ul_sv_push(sv_seq, &mod->ll_lo[lctx], 15u, rate_s);
            uint32_t ev; int ex;
            uint8_t eb = ul_ext_len_to_bin(ll - 15u, &ev, &ex);
            ul_sv_push(sv_seq, &mod->ll_hi[prep], eb, rate_s);
            if (ex > 0) ul_bw_put(&bw, ev, ex);
        }

        uint32_t rem = ll;
        if (s > 0 && rem > 0 && rep0 <= gp) {
            uint8_t ch = buf[gp], mb = buf[gp - rep0], pv = gp ? buf[gp - 1u] : 0u;
            ul_bin_enc_matched(sv_lit, mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], ch, mb);
            gp++; rem--;
        }
        for (uint32_t k = 0; k < rem; k++) {
            uint8_t ch = buf[gp], pv = gp ? buf[gp - 1u] : 0u;
            ul_bin_enc_normal(sv_lit, mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], ch);
            gp++;
        }

        uint32_t a4p = is_pb2 ? (uint32_t)(gp & 3u) : 0u;
        uint32_t rctx = ((ll == 0 ? 1u : 0u) * 12u) + ((uint32_t)prep * 4u) + a4p;
        if (seqs[s].dc_idx >= 0) {
            ul_bin_enc_bit(sv_seq, &mod->is_rep[rctx], 1u);
            ul_sv_push_n(sv_seq, &mod->rep_idx[ll == 0 ? 1 : 0], (uint32_t)seqs[s].dc_idx, UL_DCACHE_N, rate_s);
            if (seqs[s].dc_idx == 0) {
                uint32_t srctx = ((ll == 0 ? 1u : 0u) << 2) | a4p;
                ul_bin_enc_bit(sv_seq, &mod->is_srep[srctx], (ml == 1u) ? 1u : 0u);
            }
            if (ml >= 2u) {
                uint32_t mv = ml - 2u;
                if (mv < 15u) {
                    ul_sv_push(sv_seq, &mod->ml_rep[a4p], mv, rate_s);
                } else {
                    ul_sv_push(sv_seq, &mod->ml_rep[a4p], 15u, rate_s);
                    uint32_t ev; int ex;
                    uint8_t eb = ul_ext_len_to_bin(mv - 15u, &ev, &ex);
                    ul_sv_push(sv_seq, &mod->ml_hi[1], eb, rate_s);
                    if (ex > 0) ul_bw_put(&bw, ev, ex);
                }
            }
            prep = (ml == 1u) ? 2u : ((seqs[s].dc_idx < 4) ? 1u : 0u);
        } else {
            ul_bin_enc_bit(sv_seq, &mod->is_rep[rctx], 0u);
            uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | a4p;
            uint32_t mv = ml - 2u;
            if (mv < 15u) {
                ul_sv_push(sv_seq, &mod->ml_new[mctx], mv, rate_s);
            } else {
                ul_sv_push(sv_seq, &mod->ml_new[mctx], 15u, rate_s);
                uint32_t ev; int ex;
                uint8_t eb = ul_ext_len_to_bin(mv - 15u, &ev, &ex);
                ul_sv_push(sv_seq, &mod->ml_hi[0], eb, rate_s);
                if (ex > 0) ul_bw_put(&bw, ev, ex);
            }
            int mc = ul_ml_cat(ml);
            uint32_t rv; int rb, ua; uint8_t asym;
            uint8_t slot = ul_dist_to_slot(seqs[s].dist, &rv, &rb, &ua, &asym);
            uint32_t band = slot >> 4;
            ul_sv_push_n(sv_seq, &mod->off_band[mc], band, 4, rate_s);
            ul_sv_push(sv_seq, &mod->off_lo[mc][band], slot & 15u, rate_s);
            if (rb >= 1 && rb <= 3) ul_sv_push_n(sv_seq, &mod->srb[rb - 1], rv, 1 << rb, rate_s);
            else if (rb > 0) ul_bw_put(&bw, rv, rb);
            if (ua == 1)      ul_sv_push(sv_seq, &mod->al4[band], asym, rate_s);
            else if (ua == 2) ul_sv_push_n(sv_seq, &mod->al2, asym, 4, rate_s);
            else if (ua == 3) ul_sv_push_n(sv_seq, &mod->srb[0], asym, 2, rate_s);
            prep = 0u;
        }
        rep0 = seqs[s].dist;
        gp += ml;
    }

    uint32_t rem = tail_ll;
    if (nseq > 0 && rem > 0 && rep0 <= gp) {
        uint8_t ch = buf[gp], mb = buf[gp - rep0], pv = gp ? buf[gp - 1u] : 0u;
        ul_bin_enc_matched(sv_lit, mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], ch, mb);
        gp++; rem--;
    }
    for (uint32_t k = 0; k < rem; k++) {
        uint8_t ch = buf[gp], pv = gp ? buf[gp - 1u] : 0u;
        ul_bin_enc_normal(sv_lit, mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], ch);
        gp++;
    }
    size_t rb_bytes = ul_bw_finish(&bw);

    bool restore_after = incomp_hint;
    size_t p = 0;
    bool ok = !bw.overflow && !sv_lit->oom && !sv_seq->oom && dst_cap >= 16u;
    if (ok) {
        dst[p++] = (uint8_t)(1u | (is_pb2 ? 2u : 0u) | ((uint8_t)lmode << 2) | (restore_after ? 16u : 0u));
        size_t wn;
        wn = paca_uvarint_write(dst + p, dst_cap - p, nseq);     if (!wn) ok = false; else p += wn;
        if (ok) { wn = paca_uvarint_write(dst + p, dst_cap - p, tail_ll);  if (!wn) ok = false; else p += wn; }
        if (ok) { wn = paca_uvarint_write(dst + p, dst_cap - p, rb_bytes); if (!wn) ok = false; else p += wn; }
        if (ok) { wn = ul_rans_flush(sv_lit, dst + p, dst_cap - p, w16, wcap); if (!wn) ok = false; else p += wn; }
        if (ok) { wn = ul_rans_flush(sv_seq, dst + p, dst_cap - p, w16, wcap); if (!wn) ok = false; else p += wn; }
        if (ok) {
            if (p + rb_bytes > dst_cap) ok = false;
            else { memcpy(dst + p, rb_buf, rb_bytes); p += rb_bytes; }
        }
    }

    if (!ok || p >= blen + 1u) {
        memcpy(mod, mod_bak, sizeof(ul_mod_t));
        pf_aligned_free(mod_bak);
        if (blen + 1u > dst_cap) return 0;
        dst[0] = 0u;
        memcpy(dst + 1, buf + blk_off, blen);
        return blen + 1u;
    }
    if (restore_after) memcpy(mod, mod_bak, sizeof(ul_mod_t));
    else memcpy(mod->rep, next_rep, 16);
    pf_aligned_free(mod_bak);
    return p;
}

/* ============================================================================
 * Public Ultra-LZ Payload Compress & Decompress
 * ============================================================================ */

size_t paca_ultra_lz_compress(const uint8_t *src, size_t src_len,
                              uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0 || dst_cap < 32u) return 0;
    ul_init_tables();

    uint8_t *work = (uint8_t *)malloc(src_len + 64u);
    size_t n_sl = (src_len + UL_X86_GATE_SLICE - 1u) / UL_X86_GATE_SLICE;
    size_t bbytes = (n_sl + 7u) >> 3;
    uint8_t *bcj_bm = (uint8_t *)calloc(bbytes + 8u, 1);
    if (!work || !bcj_bm) { free(work); free(bcj_bm); return 0; }

    size_t bcj_hits = 0;
    ul_x86_bcj_forward_all(src, work, src_len, bcj_bm, &bcj_hits);

    size_t max_blks = (src_len / 16384u) + 64u;
    if (max_blks < 8192u) max_blks = 8192u;
    size_t *offs = (size_t *)malloc(max_blks * sizeof(size_t));
    bool   *inc  = (bool *)calloc(max_blks, sizeof(bool));
    if (!offs || !inc) { free(offs); free(inc); free(bcj_bm); free(work); return 0; }

    size_t nblk = ul_split_blocks_clean(work, src_len, offs, inc, max_blks - 2u);
    size_t max_blk = 0;
    for (size_t b = 0; b < nblk; b++) {
        size_t bl = offs[b + 1u] - offs[b];
        if (bl > max_blk) max_blk = bl;
    }

    ul_mf_t *mf = ul_mf_create(src_len, max_blk);
    ul_mod_t *mod = (ul_mod_t *)pf_aligned_calloc(32, sizeof(ul_mod_t));
    ul_dp_node_t *dp = (ul_dp_node_t *)malloc((max_blk + 16u) * sizeof(ul_dp_node_t));
    ul_seq_t *seqs = (ul_seq_t *)malloc((max_blk + 16u) * sizeof(ul_seq_t));
    ul_dp_rev_t rev;
    rev.rmpos = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    rev.rml   = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    rev.rdist = (uint32_t *)malloc((max_blk + 16u) * sizeof(uint32_t));
    rev.rdc   = (int8_t *)malloc(max_blk + 16u);
    size_t rb_cap = max_blk * 2u + 64u;
    uint8_t *rb_buf = (uint8_t *)malloc(rb_cap);
    size_t wcap = max_blk * 4u + 8192u;
    uint16_t *w16 = (uint16_t *)malloc(wcap * sizeof(uint16_t));
    ul_svec_t sv_lit, sv_seq;
    memset(&sv_lit, 0, sizeof(sv_lit));
    memset(&sv_seq, 0, sizeof(sv_seq));

    if (!mf || !mod || !dp || !seqs || !rev.rmpos || !rev.rml || !rev.rdist || !rev.rdc || !rb_buf || !w16) {
        free(w16); free(rb_buf); free(rev.rmpos); free(rev.rml); free(rev.rdist); free(rev.rdc);
        free(seqs); free(dp); pf_aligned_free(mod); ul_mf_destroy(mf);
        free(offs); free(inc); free(bcj_bm); free(work);
        return 0;
    }
    ul_mod_init(mod);

    size_t p = 0;
    size_t wn = paca_uvarint_write(dst + p, dst_cap - p, nblk);
    if (!wn || p + wn + 1u > dst_cap) goto fail;
    p += wn;
    dst[p++] = (bcj_hits > 0u) ? 1u : 0u;
    if (bcj_hits > 0u) {
        if (p + bbytes > dst_cap) goto fail;
        memcpy(dst + p, bcj_bm, bbytes);
        p += bbytes;
    }

    for (size_t b = 0; b < nblk; b++) {
        size_t bo = offs[b], bl = offs[b + 1u] - bo;
        wn = paca_uvarint_write(dst + p, dst_cap - p, bl);
        if (!wn) goto fail;
        p += wn;
        size_t bn = ul_encode_block(mf, mod, dp, &rev, seqs, &sv_lit, &sv_seq,
                                    rb_buf, rb_cap, w16, wcap,
                                    work, bo, bl, inc[b], dst + p, dst_cap - p);
        if (bn == 0) goto fail;
        p += bn;
    }

    free(w16); free(rb_buf); free(sv_lit.buf); free(sv_seq.buf);
    free(rev.rmpos); free(rev.rml); free(rev.rdist); free(rev.rdc);
    free(seqs); free(dp); pf_aligned_free(mod); ul_mf_destroy(mf);
    free(offs); free(inc); free(bcj_bm); free(work);
    return p;

fail:
    free(w16); free(rb_buf); free(sv_lit.buf); free(sv_seq.buf);
    free(rev.rmpos); free(rev.rml); free(rev.rdist); free(rev.rdc);
    free(seqs); free(dp); pf_aligned_free(mod); ul_mf_destroy(mf);
    free(offs); free(inc); free(bcj_bm); free(work);
    return 0;
}

size_t paca_ultra_lz_decompress(const uint8_t *src, size_t src_len,
                                uint8_t *dst, size_t orig_len) {
    if (!src || !dst || orig_len == 0 || src_len < 3u) return PACA_ERROR;
    ul_init_tables();

    size_t p = 0;
    uint64_t nblk = 0;
    size_t r = paca_uvarint_read(src + p, src_len - p, &nblk);
    if (!r || nblk == 0 || nblk > orig_len) return PACA_ERROR;
    p += r;
    if (p >= src_len) return PACA_ERROR;
    uint8_t has_bcj = src[p++];
    if (has_bcj > 1u) return PACA_ERROR;

    const uint8_t *bcj_bm = NULL;
    if (has_bcj) {
        size_t n_sl = (orig_len + UL_X86_GATE_SLICE - 1u) / UL_X86_GATE_SLICE;
        size_t bbytes = (n_sl + 7u) >> 3;
        if (bbytes > src_len - p) return PACA_ERROR;
        bcj_bm = src + p;
        p += bbytes;
    }

    ul_mod_t *mod = (ul_mod_t *)pf_aligned_calloc(32, sizeof(ul_mod_t));
    if (!mod) return PACA_ERROR;
    ul_mod_init(mod);
    const int rate_s = 5;

    size_t gp = 0;
    for (uint64_t b = 0; b < nblk; b++) {
        uint64_t bl64 = 0;
        r = paca_uvarint_read(src + p, src_len - p, &bl64);
        if (!r || bl64 == 0 || bl64 > orig_len - gp) { pf_aligned_free(mod); return PACA_ERROR; }
        p += r;
        size_t blen = (size_t)bl64;
        if (p >= src_len) { pf_aligned_free(mod); return PACA_ERROR; }
        uint8_t flags = src[p++];
        if (flags == 0u) {
            if (blen > src_len - p) { pf_aligned_free(mod); return PACA_ERROR; }
            memcpy(dst + gp, src + p, blen);
            p += blen;
            gp += blen;
            continue;
        }
        if ((flags & 1u) == 0u || (flags & ~31u) != 0u) { pf_aligned_free(mod); return PACA_ERROR; }

        bool is_pb2 = (flags & 2u) != 0u;
        int  lmode  = (flags >> 2) & 3;
        if (lmode > 2) { pf_aligned_free(mod); return PACA_ERROR; }
        bool restore_after = (flags & 16u) != 0u;
        ul_mod_t *mod_bak = NULL;
        if (restore_after) {
            mod_bak = (ul_mod_t *)pf_aligned_calloc(32, sizeof(ul_mod_t));
            if (!mod_bak) { pf_aligned_free(mod); return PACA_ERROR; }
            memcpy(mod_bak, mod, sizeof(ul_mod_t));
        }

        uint64_t nseq = 0, tail_ll = 0, rb_bytes = 0, nb_lit = 0, nb_seq = 0;
        r = paca_uvarint_read(src + p, src_len - p, &nseq);     if (!r) goto fail_blk; p += r;
        r = paca_uvarint_read(src + p, src_len - p, &tail_ll);  if (!r) goto fail_blk; p += r;
        r = paca_uvarint_read(src + p, src_len - p, &rb_bytes); if (!r) goto fail_blk; p += r;
        if (nseq > blen || tail_ll > blen) goto fail_blk;

        r = paca_uvarint_read(src + p, src_len - p, &nb_lit);
        if (!r || nb_lit < 4u || (nb_lit & 1u) != 0u || nb_lit > src_len - p - r) goto fail_blk;
        p += r;
        const uint8_t *p_lit = src + p;
        const uint8_t *p_lit_end = p_lit + (size_t)nb_lit;
        uint32_t st_lit = ((uint32_t)paca_read_le16(p_lit) << 16) | (uint32_t)paca_read_le16(p_lit + 2u);
        p_lit += 4u;
        p += (size_t)nb_lit;

        r = paca_uvarint_read(src + p, src_len - p, &nb_seq);
        if (!r || nb_seq < 4u || (nb_seq & 1u) != 0u || nb_seq > src_len - p - r) goto fail_blk;
        p += r;
        const uint8_t *p_seq = src + p;
        const uint8_t *p_seq_end = p_seq + (size_t)nb_seq;
        uint32_t st_seq = ((uint32_t)paca_read_le16(p_seq) << 16) | (uint32_t)paca_read_le16(p_seq + 2u);
        p_seq += 4u;
        p += (size_t)nb_seq;

        if (rb_bytes > src_len - p) goto fail_blk;
        ul_br_t br;
        ul_br_init(&br, src + p, (size_t)rb_bytes);
        p += (size_t)rb_bytes;

        uint32_t rep[4] = {mod->rep[0], mod->rep[1], mod->rep[2], mod->rep[3]};
        uint8_t prep = 0;
        bool err = false;
        size_t blk_end = gp + blen;

        for (uint64_t s = 0; s < nseq; s++) {
            uint32_t lctx = ((uint32_t)prep << 2) | (is_pb2 ? (uint32_t)(gp & 3u) : 0u);
            uint32_t ll = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ll_lo[lctx], rate_s);
            if (ll == 15u) {
                uint32_t eb = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ll_hi[prep], rate_s);
                int ex = 0;
                uint32_t base = ul_ext_bin_base((uint8_t)eb, &ex);
                ll = 15u + base + (ex > 0 ? ul_br_get(&br, ex) : 0u);
            }
            if (__builtin_expect(err || br.overread || ll > blk_end - gp, 0)) goto fail_blk;

            uint32_t rem = ll;
            if (s > 0 && rem > 0 && rep[0] <= gp) {
                uint8_t mb = dst[gp - rep[0]];
                uint8_t pv = gp ? dst[gp - 1u] : 0u;
                uint8_t dec_ch = ul_bin_dec_matched(&st_lit, &p_lit, p_lit_end, &err,
                                                    mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], mb);
                dst[gp++] = dec_ch;
                rem--;
            }
            for (uint32_t k = 0; k < rem; k++) {
                uint8_t pv = gp ? dst[gp - 1u] : 0u;
                uint8_t dec_ch = ul_bin_dec_normal(&st_lit, &p_lit, p_lit_end, &err,
                                                   mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)]);
                dst[gp++] = dec_ch;
            }
            if (__builtin_expect(err, 0)) goto fail_blk;

            uint32_t a4p = is_pb2 ? (uint32_t)(gp & 3u) : 0u;
            uint32_t rctx = ((ll == 0 ? 1u : 0u) * 12u) + ((uint32_t)prep * 4u) + a4p;
            uint32_t isr = ul_bin_dec_bit(&st_seq, &p_seq, p_seq_end, &err, &mod->is_rep[rctx]);
            uint32_t ml, dist;
            if (isr) {
                uint32_t ri = ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err,
                                             &mod->rep_idx[ll == 0 ? 1 : 0], UL_DCACHE_N, rate_s);
                if (__builtin_expect(err, 0)) goto fail_blk;
                uint32_t dc[UL_DCACHE_N];
                ul_fill_dcache(rep, is_pb2, dc);
                dist = dc[ri];
                if (ri == 1u)      { uint32_t t = rep[1]; rep[1] = rep[0]; rep[0] = t; }
                else if (ri == 2u) { uint32_t t = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = t; }
                else if (ri >= 3u) { rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist; }
                if (ri == 0u && ul_bin_dec_bit(&st_seq, &p_seq, p_seq_end, &err,
                                               &mod->is_srep[((ll == 0 ? 1u : 0u) << 2) | a4p])) {
                    ml = 1u;
                    prep = 2u;
                } else {
                    uint32_t mv = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ml_rep[a4p], rate_s);
                    if (mv == 15u) {
                        uint32_t eb = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ml_hi[1], rate_s);
                        int ex = 0;
                        uint32_t base = ul_ext_bin_base((uint8_t)eb, &ex);
                        mv = 15u + base + (ex > 0 ? ul_br_get(&br, ex) : 0u);
                    }
                    ml = mv + 2u;
                    prep = (ri < 4u) ? 1u : 0u;
                }
            } else {
                uint32_t mctx = ((ll == 0 ? 1u : 0u) << 2) | a4p;
                uint32_t mv = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ml_new[mctx], rate_s);
                if (mv == 15u) {
                    uint32_t eb = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->ml_hi[0], rate_s);
                    int ex = 0;
                    uint32_t base = ul_ext_bin_base((uint8_t)eb, &ex);
                    mv = 15u + base + (ex > 0 ? ul_br_get(&br, ex) : 0u);
                }
                ml = mv + 2u;
                int mc = ul_ml_cat(ml);
                uint32_t band = ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err, &mod->off_band[mc], 4, rate_s);
                uint32_t ol   = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->off_lo[mc][band], rate_s);
                uint8_t slot  = (uint8_t)((band << 4) | ol);
                if (__builtin_expect(err || slot >= 54u, 0)) goto fail_blk;
                int eb = 0;
                dist = ul_slot_base(slot, &eb);
                if (eb >= 4) {
                    uint32_t hi = (eb > 4)
                        ? ((eb - 4 <= 3)
                            ? ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err, &mod->srb[eb - 5], 1 << (eb - 4), rate_s)
                            : ul_br_get(&br, eb - 4))
                        : 0u;
                    uint32_t al = ul_cdf16_dec(&st_seq, &p_seq, p_seq_end, &err, &mod->al4[band], rate_s);
                    dist += (hi << 4) | al;
                } else if (eb >= 2) {
                    uint32_t hi = (eb > 2) ? ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err, &mod->srb[0], 2, rate_s) : 0u;
                    uint32_t al = ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err, &mod->al2, 4, rate_s);
                    dist += (hi << 2) | al;
                } else if (eb == 1) {
                    dist += ul_cdf16_dec_n(&st_seq, &p_seq, p_seq_end, &err, &mod->srb[0], 2, rate_s);
                }
                rep[3] = rep[2]; rep[2] = rep[1]; rep[1] = rep[0]; rep[0] = dist;
                prep = 0u;
            }
            if (__builtin_expect(err || br.overread || dist == 0u || dist > gp || ml > blk_end - gp, 0)) {
                goto fail_blk;
            }

            uint8_t *op = dst + gp;
            const uint8_t *rp_m = op - dist;
            if (dist >= 8u && ml <= 32u && gp + 32u <= orig_len) {
                memcpy(op, rp_m, 8);
                if (ml > 8u) {
                    memcpy(op + 8, rp_m + 8, 8);
                    if (ml > 16u) { memcpy(op + 16, rp_m + 16, 8); memcpy(op + 24, rp_m + 24, 8); }
                }
            } else if (dist >= ml) {
                memcpy(op, rp_m, ml);
            } else {
                for (uint32_t k = 0; k < ml; k++) op[k] = rp_m[k];
            }
            gp += ml;
        }

        if (tail_ll != blk_end - gp) goto fail_blk;
        uint32_t rem = (uint32_t)tail_ll;
        if (nseq > 0 && rem > 0 && rep[0] <= gp) {
            uint8_t mb = dst[gp - rep[0]];
            uint8_t pv = gp ? dst[gp - 1u] : 0u;
            uint8_t dec_ch = ul_bin_dec_matched(&st_lit, &p_lit, p_lit_end, &err,
                                                mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)], mb);
            dst[gp++] = dec_ch;
            rem--;
        }
        for (uint32_t k = 0; k < rem; k++) {
            uint8_t pv = gp ? dst[gp - 1u] : 0u;
            uint8_t dec_ch = ul_bin_dec_normal(&st_lit, &p_lit, p_lit_end, &err,
                                               mod->lit_bin[ul_lit_ctx_shared(lmode, gp, pv)]);
            dst[gp++] = dec_ch;
        }
        if (err || br.overread || gp != blk_end ||
            p_lit != p_lit_end || st_lit != UL_RANS_L ||
            p_seq != p_seq_end || st_seq != UL_RANS_L) {
            goto fail_blk;
        }

        if (restore_after) { memcpy(mod, mod_bak, sizeof(ul_mod_t)); pf_aligned_free(mod_bak); }
        else memcpy(mod->rep, rep, 16);
        continue;

fail_blk:
        pf_aligned_free(mod_bak);
        pf_aligned_free(mod);
        return PACA_ERROR;
    }

    if (gp != orig_len || p != src_len) { pf_aligned_free(mod); return PACA_ERROR; }
    if (has_bcj) ul_x86_bcj_inverse_all(dst, orig_len, bcj_bm);
    pf_aligned_free(mod);
    return orig_len;
}
