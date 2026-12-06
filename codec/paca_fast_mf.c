#include "paca_fast.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

/* ============================================================================
 * Fast Wide-Window Match Finder (2-Way H6 + Newest-First NEON 16-Way RowH4)
 * ============================================================================ */

#define PF_MAX_MATCH    4096u
#define PF_POS_WRAP_LIM 0xE0000000u

typedef struct PACA_ALIGN(128) {
    uint8_t  tags[16];
    uint16_t tag_hi[16];
    uint32_t pos[16];
    uint32_t cursor;
    uint32_t _pad[3];
} pf_row16_t;

typedef struct {
    uint32_t p0;
    uint32_t p1;
} pf_h2way_t;

struct pf_mf_ctx {
    int            level;
    uint32_t       max_window;
    uint32_t       abs_pos;
    uint32_t       low_limit;
    const uint8_t *last_end_ptr;
    int            last_tier;

    /* Tier 6..9: 2-way H6 (1M x 8B = 8 MiB) + 16-way RowH4 (64K x 128B = 8 MiB) + H3 (128 KiB) */
    pf_h2way_t    *h6_2way;
    pf_row16_t    *r4_64k;
    uint32_t      *h3_32k;

    /* Tier 1..5: 1-way H6 (512K x 4B = 2 MiB) + 16-way RowH4 (32K x 128B = 4 MiB) */
    uint32_t      *h6_1way;
    pf_row16_t    *r4_32k;
    uint32_t      *h4_fast;
};

static inline uint32_t pf_match_len(const uint8_t *a, const uint8_t *b, uint32_t max_len) {
    uint32_t ml = 0;
    while (ml + 8u <= max_len) {
        uint64_t d = paca_read_le64(a + ml) ^ paca_read_le64(b + ml);
        if (d) return ml + (uint32_t)(paca_ctz64(d) >> 3);
        ml += 8u;
    }
    while (ml < max_len && a[ml] == b[ml]) ml++;
    return ml;
}

static inline uint32_t pf_hash3(const uint8_t *p) {
    uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    return (v * 2654435761u) >> (32u - 15u);
}

static inline uint32_t pf_hash6(const uint8_t *p, int bits) {
    uint64_t v = paca_read_le64(p) & 0xFFFFFFFFFFFFULL;
    return (uint32_t)((v * 227718039650203ULL) >> (64 - bits));
}

static inline uint32_t pf_hash5(const uint8_t *p, int bits) {
    uint64_t v = paca_read_le64(p) & 0xFFFFFFFFFFULL;
    return (uint32_t)((v * 889523592379ULL) >> (64 - bits));
}

static inline uint32_t pf_row16_mask_newest(const pf_row16_t *bkt, uint8_t tg, uint32_t *out_head) {
#if PACA_USE_NEON
    static const uint8_t kB[16] = {1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    uint8x16_t eq = vceqq_u8(vld1q_u8(bkt->tags), vdupq_n_u8(tg));
    uint8x16_t m  = vandq_u8(eq, vld1q_u8(kB));
    uint32_t raw_m = (uint32_t)vaddv_u8(vget_low_u8(m)) | ((uint32_t)vaddv_u8(vget_high_u8(m)) << 8);
#else
    uint32_t raw_m = 0;
    for (int k = 0; k < 16; k++) if (bkt->tags[k] == tg) raw_m |= (1u << k);
#endif
    uint32_t head = (bkt->cursor - 1u) & 15u;
    *out_head = head;
    uint32_t rot = ((raw_m >> (head + 1u)) | (raw_m << (15u - head))) & 0xFFFFu;
#if defined(__clang__) && !defined(PACA_PORTABLE_C)
    return __builtin_bitreverse32(rot) >> 16;
#else
    uint32_t r = 0;
    for (int k = 0; k < 16; k++) if (rot & (1u << k)) r |= (1u << (15 - k));
    return r;
#endif
}

static inline void pf_row16_ins(pf_row16_t *bkt, uint8_t tg, uint16_t tgh, uint32_t abs_p) {
    uint32_t s = bkt->cursor++ & 15u;
    bkt->tags[s]   = tg;
    bkt->tag_hi[s] = tgh;
    bkt->pos[s]    = abs_p;
}

static bool pf_ensure_alloc(pf_mf_ctx_t *ctx, int level) {
    if (level >= 6) {
        if (!ctx->h6_2way) ctx->h6_2way = (pf_h2way_t *)pf_aligned_calloc(64, (1u << 21) * sizeof(pf_h2way_t));
        if (!ctx->r4_64k)  ctx->r4_64k  = (pf_row16_t *)pf_aligned_calloc(128, (1u << 16) * sizeof(pf_row16_t));
        if (!ctx->h3_32k)  ctx->h3_32k  = (uint32_t *)pf_aligned_calloc(64, (1u << 15) * sizeof(uint32_t));
        return ctx->h6_2way && ctx->r4_64k && ctx->h3_32k;
    } else if (level >= 3) {
        if (!ctx->h6_1way) ctx->h6_1way = (uint32_t *)pf_aligned_calloc(64, (1u << 19) * sizeof(uint32_t));
        if (!ctx->r4_32k)  ctx->r4_32k  = (pf_row16_t *)pf_aligned_calloc(128, (1u << 15) * sizeof(pf_row16_t));
        if (!ctx->h3_32k)  ctx->h3_32k  = (uint32_t *)pf_aligned_calloc(64, (1u << 15) * sizeof(uint32_t));
        return ctx->h6_1way && ctx->r4_32k && ctx->h3_32k;
    } else {
        if (!ctx->h4_fast) ctx->h4_fast = (uint32_t *)pf_aligned_calloc(64, (1u << 17) * sizeof(uint32_t));
        return ctx->h4_fast != NULL;
    }
}

static void pf_hard_zero(pf_mf_ctx_t *ctx) {
    if (ctx->h6_2way) memset(ctx->h6_2way, 0, (1u << 21) * sizeof(pf_h2way_t));
    if (ctx->r4_64k)  memset(ctx->r4_64k,  0, (1u << 16) * sizeof(pf_row16_t));
    if (ctx->h3_32k)  memset(ctx->h3_32k,  0, (1u << 15) * sizeof(uint32_t));
    if (ctx->h6_1way) memset(ctx->h6_1way, 0, (1u << 19) * sizeof(uint32_t));
    if (ctx->r4_32k)  memset(ctx->r4_32k,  0, (1u << 15) * sizeof(pf_row16_t));
    if (ctx->h4_fast) memset(ctx->h4_fast, 0, (1u << 17) * sizeof(uint32_t));
    ctx->abs_pos      = 1u;
    ctx->low_limit    = 1u;
    ctx->last_end_ptr = NULL;
    ctx->last_tier    = 0;
}

pf_mf_ctx_t *pf_mf_create(int level, size_t max_window) {
    if (max_window > PF_MAX_WINDOW) max_window = PF_MAX_WINDOW;
    pf_mf_ctx_t *ctx = (pf_mf_ctx_t *)calloc(1, sizeof(pf_mf_ctx_t));
    if (!ctx) return NULL;
    ctx->level      = level;
    ctx->max_window = (uint32_t)max_window;
    ctx->abs_pos    = 1u;
    ctx->low_limit  = 1u;
    if (!pf_ensure_alloc(ctx, level)) {
        pf_mf_destroy(ctx);
        return NULL;
    }
    return ctx;
}

void pf_mf_destroy(pf_mf_ctx_t *ctx) {
    if (!ctx) return;
    pf_aligned_free(ctx->h6_2way);
    pf_aligned_free(ctx->r4_64k);
    pf_aligned_free(ctx->h3_32k);
    pf_aligned_free(ctx->h6_1way);
    pf_aligned_free(ctx->r4_32k);
    pf_aligned_free(ctx->h4_fast);
    free(ctx);
}

void pf_mf_reset(pf_mf_ctx_t *ctx) {
    if (!ctx) return;
    /* O(1) epoch jump — zero memset unless near 32-bit wrap! */
    uint32_t bump = ctx->max_window + 524288u;
    if (ctx->abs_pos > PF_POS_WRAP_LIM - bump) {
        pf_hard_zero(ctx);
    } else {
        ctx->abs_pos += bump;
        ctx->low_limit = ctx->abs_pos;
        ctx->last_end_ptr = NULL;
        ctx->last_tier = 0;
    }
}

static inline void pf_guard_wrap(pf_mf_ctx_t *ctx, size_t advance) {
    if ((uint64_t)ctx->abs_pos + (uint64_t)advance >= (uint64_t)PF_POS_WRAP_LIM) {
        pf_hard_zero(ctx);
    }
}

/* Fixed-point bit gain in 1/4 bits */
static inline int pf_gain_q4(uint32_t ml, uint32_t dist, int is_rep, int lit_q4) {
    int lbits = (int)ml * lit_q4;
    int ml_cost = (ml < 18u) ? 10 : (14 + (31 - paca_clz32(ml)) * 4);
    if (is_rep >= 0) {
        static const int kRepCost[4] = {8, 12, 15, 17};
        return lbits - (ml_cost + kRepCost[is_rep]);
    }
    int ob = 31 - paca_clz32(dist);
    int off_cost = 20 + (ob > 2 ? (ob - 2) * 4 : 0);
    return lbits - (ml_cost + off_cost);
}

static inline int estimate_lit_q4(const uint8_t *data, size_t len) {
    size_t sl = (len < 4096u) ? len : 4096u;
    if (sl < 64u) return 24;
    uint32_t cnt[256] = {0};
    for (size_t k = 0; k < sl; k++) cnt[data[k]]++;
    double inv = 1.0 / (double)sl, h = 0.0;
    for (int i = 0; i < 256; i++) {
        if (cnt[i]) {
            double p = (double)cnt[i] * inv;
            h -= p * log2(p);
        }
    }
    int q = (int)(h * 4.0 + 0.5);
    if (q < 12) q = 12;
    if (q > 32) q = 32;
    return q;
}

typedef struct { uint32_t ml, dist; int8_t rep; int gain; } pf_cand_t;

/* ============================================================================
 * Tier 6..9: 2-Way H6 (1M*2 = 8 MiB) + Newest-First NEON 16-Way RowH4 (8 MiB)
 *            + H3 (128 KiB) + 4-Rep + True Lazy2 + Exact Tail-Byte Pruning
 * ============================================================================ */

static inline pf_cand_t probe_t6(const uint8_t *win_base, size_t total, size_t i,
                                 uint32_t win_abs, uint32_t base_limit, uint32_t max_win,
                                 const uint32_t rep[4], int lit_q4,
                                 pf_h2way_t * restrict h6_tbl,
                                 pf_row16_t * restrict r4_tbl,
                                 uint32_t   * restrict h3_tbl,
                                 int check_reps, int check_h3, int max_checks, int do_ins) {
    pf_cand_t best = {0, 0, -1, 0};
    const uint8_t *ip = win_base + i;
    uint32_t max_m = (uint32_t)(total - i);
    if (max_m > PF_MAX_MATCH) max_m = PF_MAX_MATCH;
    const uint32_t cur_abs = win_abs + (uint32_t)i;
    const uint32_t limit = (cur_abs > max_win && cur_abs - max_win > base_limit)
                         ? (cur_abs - max_win) : base_limit;

    uint32_t v4 = paca_read_le32(ip);
    uint16_t cur2 = (uint16_t)v4;

    /* 1. 4-rep check */
    for (int r = 0; r < check_reps; r++) {
        uint32_t d = rep[r];
        if (d > 0u && d <= i && d <= max_win && paca_read_le16(ip - d) == cur2) {
            uint32_t ml = 2u + pf_match_len(ip + 2u, ip - d + 2u, max_m - 2u);
            int g = pf_gain_q4(ml, d, r, lit_q4);
            if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = (int8_t)r; best.gain = g; }
        }
    }

    /* 2. 2-way H6 long-range table (2M buckets, reaches full 16 MiB window!) */
    if (i + 8u <= total) {
        uint32_t h6i = pf_hash6(ip, 21);
        uint32_t c6a = h6_tbl[h6i].p0;
        uint32_t c6b = h6_tbl[h6i].p1;
        if (do_ins) { h6_tbl[h6i].p1 = c6a; h6_tbl[h6i].p0 = cur_abs; }
        if (best.ml < 48u && c6a >= limit && c6a < cur_abs) {
            const uint8_t *rp = win_base + (c6a - win_abs);
            if (paca_read_le32(rp) == v4) {
                uint32_t d = cur_abs - c6a;
                uint32_t ml = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                int g = pf_gain_q4(ml, d, -1, lit_q4);
                if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = -1; best.gain = g; }
            }
        }
        if (best.ml < 48u && c6b >= limit && c6b < cur_abs) {
            const uint8_t *rp = win_base + (c6b - win_abs);
            if (paca_read_le32(rp) == v4) {
                uint32_t d = cur_abs - c6b;
                uint32_t ml = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                int g = pf_gain_q4(ml, d, -1, lit_q4);
                if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = -1; best.gain = g; }
            }
        }
    }

    /* 3. 16-way NEON RowH4 — newest-first circular scan + exact tail-byte reject */
    uint32_t h4  = v4 * 2654435761u;
    uint32_t bi  = h4 >> (32u - 16u);
    uint8_t  tg  = (uint8_t)(h4 >> (32u - 16u - 8u));
    uint16_t tgh = (uint16_t)(v4 >> 16) ^ (uint16_t)v4;
    pf_row16_t *bkt = &r4_tbl[bi];
    if (best.ml < 48u) {
        uint32_t head = 0;
        uint32_t mm = pf_row16_mask_newest(bkt, tg, &head);
        uint32_t r4_best_ml = 0;
        uint8_t  r4_tail_b  = 0;
        int checks = max_checks;
        while (mm && checks > 0) {
            int off_k = paca_ctz32(mm);
            mm &= mm - 1u;
            int k = (int)((head - (uint32_t)off_k) & 15u);
            if (bkt->tag_hi[k] != tgh) continue;
            uint32_t cpos = bkt->pos[k];
            if (cpos < limit || cpos >= cur_abs) continue;
            checks--;
            const uint8_t *rp = win_base + (cpos - win_abs);
            if (r4_best_ml >= 4u && r4_best_ml < max_m && rp[r4_best_ml] != r4_tail_b) continue;
            if (paca_read_le32(rp) == v4) {
                uint32_t l = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                if (l > r4_best_ml) {
                    r4_best_ml = l;
                    r4_tail_b = (l < max_m) ? ip[l] : 0u;
                    int g = pf_gain_q4(l, cur_abs - cpos, -1, lit_q4);
                    if (g > best.gain) {
                        best.ml = l; best.dist = cur_abs - cpos; best.rep = -1; best.gain = g;
                        if (l >= 48u) break;
                    }
                }
            }
        }
    }
    if (do_ins) pf_row16_ins(bkt, tg, tgh, cur_abs);

    /* 4. H3 close matches (d <= 2048) */
    if (check_h3) {
        uint32_t h3i = pf_hash3(ip);
        uint32_t c3 = h3_tbl[h3i];
        if (do_ins) h3_tbl[h3i] = cur_abs;
        if (best.ml < 4u && c3 >= limit && c3 < cur_abs) {
            uint32_t d = cur_abs - c3;
            if (d <= 2048u) {
                const uint8_t *rp = win_base + (c3 - win_abs);
                if (rp[0] == ip[0] && rp[1] == ip[1] && rp[2] == ip[2]) {
                    uint32_t ml = 3u + pf_match_len(ip + 3u, rp + 3u, max_m - 3u);
                    int g = pf_gain_q4(ml, d, -1, lit_q4);
                    if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = -1; best.gain = g; }
                }
            }
        }
    }
    return best;
}

static inline void ins_t6(const uint8_t *win_base, size_t total, size_t p, uint32_t win_abs,
                          pf_h2way_t * restrict h6_tbl,
                          pf_row16_t * restrict r4_tbl,
                          uint32_t   * restrict h3_tbl, int do_h3) {
    uint32_t abs_p = win_abs + (uint32_t)p;
    const uint8_t *pp = win_base + p;
    if (p + 8u <= total) {
        uint32_t h6i = pf_hash6(pp, 21);
        h6_tbl[h6i].p1 = h6_tbl[h6i].p0;
        h6_tbl[h6i].p0 = abs_p;
    }
    uint32_t v4 = paca_read_le32(pp);
    uint32_t h4 = v4 * 2654435761u;
    pf_row16_ins(&r4_tbl[h4 >> 16], (uint8_t)(h4 >> 8),
                 (uint16_t)(v4 >> 16) ^ (uint16_t)v4, abs_p);
    if (do_h3) h3_tbl[pf_hash3(pp)] = abs_p;
}

static size_t parse_t6(pf_mf_ctx_t *ctx,
                       const uint8_t *win_base, size_t hist_len, size_t len, int level,
                       pf_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!pf_ensure_alloc(ctx, 6)) { *out_tail_ll = (uint32_t)len; return 0; }
    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t max_win = ctx->max_window;

    bool continuous = (hist_len > 0 && ctx->last_tier == 6 && ctx->last_end_ptr == data);
    if (!continuous) {
        pf_mf_reset(ctx);
        pf_guard_wrap(ctx, total);
    } else {
        pf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    pf_h2way_t * restrict h6_tbl = ctx->h6_2way;
    pf_row16_t * restrict r4_tbl = ctx->r4_64k;
    uint32_t   * restrict h3_tbl = ctx->h3_32k;

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
        size_t b0 = (hist_len >= 8u) ? (hist_len - 8u) : 0u;
        for (size_t p = b0; p < hist_len && p + 4u <= total; p++) {
            ins_t6(win_base, total, p, win_abs, h6_tbl, r4_tbl, h3_tbl, 1);
        }
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = 4u * 1024u * 1024u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0u;
            size_t h3_s = (hist_len > 16384u) ? (hist_len - 16384u) : 0u;
            for (size_t p = s0; p < hist_len && p + 4u <= total; p += 2u) {
                ins_t6(win_base, total, p, win_abs, h6_tbl, r4_tbl, h3_tbl, p >= h3_s);
            }
        }
    }

    const int lit_q4 = estimate_lit_q4(data, len);
    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;
    const int max_checks  = (level >= 7) ? 16 : 16;
    const int lazy_checks = (level >= 7) ? 12 : 10;
    const uint32_t lazy1_lim = (level >= 7) ? 56u : 48u;
    const uint32_t lazy2_lim = (level >= 7) ? 36u : 28u;
    const uint32_t ins_cap   = (level >= 7) ? 24u : 16u;

    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 8u <= total) {
        pf_cand_t m0 = probe_t6(win_base, total, i, win_abs, base_limit, max_win,
                                rep, lit_q4, h6_tbl, r4_tbl, h3_tbl,
                                4, 1, max_checks, 1);
        if (m0.ml < 2u || m0.gain <= 0) {
            size_t miss = i - anchor;
            i += (miss >= 48u) ? (1u + (miss >> 5)) : 1u;
            continue;
        }

        while (m0.ml < lazy1_lim && i + 10u <= total) {
            pf_cand_t m1 = probe_t6(win_base, total, i + 1u, win_abs, base_limit, max_win,
                                    rep, lit_q4, h6_tbl, r4_tbl, h3_tbl,
                                    2, 0, lazy_checks, 1);
            if (m1.ml >= 2u && m1.gain > m0.gain + 3) {
                m0 = m1;
                i++;
                continue;
            }
            if (m0.ml < lazy2_lim && i + 11u <= total) {
                pf_cand_t m2 = probe_t6(win_base, total, i + 2u, win_abs, base_limit, max_win,
                                        rep, lit_q4, h6_tbl, r4_tbl, h3_tbl,
                                        1, 0, 4, 0);
                if (m2.ml >= 2u && m2.gain > m0.gain + 8) {
                    ins_t6(win_base, total, i + 2u, win_abs, h6_tbl, r4_tbl, h3_tbl, 0);
                    m0 = m2;
                    i += 2u;
                    continue;
                }
            }
            break;
        }

        size_t mi = i;
        uint32_t ml = m0.ml;
        if (m0.rep < 0 && mi > anchor && mi > m0.dist) {
            size_t mr = mi - m0.dist;
            while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                mi--; mr--; ml++;
            }
        }
        int8_t ridx = m0.rep;
        if (ridx < 0) {
            for (int r = 0; r < 4; r++) {
                if (rep[r] == m0.dist) { ridx = (int8_t)r; break; }
            }
        }

        out_seqs[nseq].ll      = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml      = ml;
        out_seqs[nseq].dist    = m0.dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;

        uint32_t r0 = rep[0], r1 = rep[1], r2 = rep[2];
        if (ridx == 0) {}
        else if (ridx == 1) { rep[0] = r1; rep[1] = r0; }
        else if (ridx == 2) { rep[0] = r2; rep[1] = r0; rep[2] = r1; }
        else { rep[0] = m0.dist; rep[1] = r0; rep[2] = r1; rep[3] = r2; }

        size_t end_m = mi + ml;
        size_t ins_end = (ml > ins_cap) ? (i + ins_cap) : end_m;
        for (size_t p = i + 2u; p < ins_end && p + 4u <= total; p++) {
            ins_t6(win_base, total, p, win_abs, h6_tbl, r4_tbl, h3_tbl, 0);
        }
        if (end_m >= 2u && end_m + 2u <= total) {
            ins_t6(win_base, total, end_m - 2u, win_abs, h6_tbl, r4_tbl, h3_tbl, 1);
        }

        i = end_m;
        anchor = i;
    }

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 6;
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

/* ============================================================================
 * Tier 3..5: Fast 1-Way H6 (2 MiB) + Newest-First NEON RowH4 (4 MiB) + Lazy1
 * ============================================================================ */

static inline pf_cand_t probe_t3(const uint8_t *win_base, size_t total, size_t i,
                                 uint32_t win_abs, uint32_t base_limit, uint32_t max_win,
                                 const uint32_t rep[4], int lit_q4,
                                 uint32_t   * restrict h6_tbl,
                                 pf_row16_t * restrict r4_tbl,
                                 int check_reps, int do_ins) {
    pf_cand_t best = {0, 0, -1, 0};
    const uint8_t *ip = win_base + i;
    uint32_t max_m = (uint32_t)(total - i);
    if (max_m > PF_MAX_MATCH) max_m = PF_MAX_MATCH;
    const uint32_t cur_abs = win_abs + (uint32_t)i;
    const uint32_t limit = (cur_abs > max_win && cur_abs - max_win > base_limit)
                         ? (cur_abs - max_win) : base_limit;

    uint32_t v4 = paca_read_le32(ip);
    uint16_t cur2 = (uint16_t)v4;

    for (int r = 0; r < check_reps; r++) {
        uint32_t d = rep[r];
        if (d > 0u && d <= i && d <= max_win && paca_read_le16(ip - d) == cur2) {
            uint32_t ml = 2u + pf_match_len(ip + 2u, ip - d + 2u, max_m - 2u);
            int g = pf_gain_q4(ml, d, r, lit_q4);
            if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = (int8_t)r; best.gain = g; }
        }
    }

    if (i + 8u <= total) {
        uint32_t h6i = pf_hash6(ip, 19);
        uint32_t c6 = h6_tbl[h6i];
        if (do_ins) h6_tbl[h6i] = cur_abs;
        if (best.ml < 40u && c6 >= limit && c6 < cur_abs) {
            const uint8_t *rp = win_base + (c6 - win_abs);
            if (paca_read_le32(rp) == v4) {
                uint32_t d = cur_abs - c6;
                uint32_t ml = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                int g = pf_gain_q4(ml, d, -1, lit_q4);
                if (g > best.gain) { best.ml = ml; best.dist = d; best.rep = -1; best.gain = g; }
            }
        }
    }

    uint32_t h4  = v4 * 2654435761u;
    uint32_t bi  = h4 >> (32u - 15u);
    uint8_t  tg  = (uint8_t)(h4 >> (32u - 15u - 8u));
    uint16_t tgh = (uint16_t)(v4 >> 16) ^ (uint16_t)v4;
    pf_row16_t *bkt = &r4_tbl[bi];
    if (best.ml < 32u) {
        uint32_t head = 0;
        uint32_t mm = pf_row16_mask_newest(bkt, tg, &head);
        uint32_t r4_best_ml = 0;
        uint8_t  r4_tail_b  = 0;
        int checks = 6;
        while (mm && checks > 0) {
            int off_k = paca_ctz32(mm);
            mm &= mm - 1u;
            int k = (int)((head - (uint32_t)off_k) & 15u);
            if (bkt->tag_hi[k] != tgh) continue;
            uint32_t cpos = bkt->pos[k];
            if (cpos < limit || cpos >= cur_abs) continue;
            checks--;
            const uint8_t *rp = win_base + (cpos - win_abs);
            if (r4_best_ml >= 4u && r4_best_ml < max_m && rp[r4_best_ml] != r4_tail_b) continue;
            if (paca_read_le32(rp) == v4) {
                uint32_t l = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                if (l > r4_best_ml) {
                    r4_best_ml = l;
                    r4_tail_b = (l < max_m) ? ip[l] : 0u;
                    int g = pf_gain_q4(l, cur_abs - cpos, -1, lit_q4);
                    if (g > best.gain) {
                        best.ml = l; best.dist = cur_abs - cpos; best.rep = -1; best.gain = g;
                        if (l >= 32u) break;
                    }
                }
            }
        }
    }
    if (do_ins) pf_row16_ins(bkt, tg, tgh, cur_abs);
    return best;
}

static size_t parse_t3(pf_mf_ctx_t *ctx,
                       const uint8_t *win_base, size_t hist_len, size_t len,
                       pf_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!pf_ensure_alloc(ctx, 3)) { *out_tail_ll = (uint32_t)len; return 0; }
    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t max_win = (ctx->max_window < (8u << 20)) ? ctx->max_window : (8u << 20);

    bool continuous = (hist_len > 0 && ctx->last_tier == 3 && ctx->last_end_ptr == data);
    if (!continuous) {
        pf_mf_reset(ctx);
        pf_guard_wrap(ctx, total);
    } else {
        pf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint32_t   * restrict h6_tbl = ctx->h6_1way;
    pf_row16_t * restrict r4_tbl = ctx->r4_32k;

    uint32_t win_abs, blk_abs;
    if (continuous) {
        blk_abs = ctx->abs_pos;
        win_abs = blk_abs - (uint32_t)hist_len;
    } else {
        win_abs = ctx->abs_pos;
        blk_abs = win_abs + (uint32_t)hist_len;
        if (hist_len > 0) {
            size_t max_seed = 1024u * 1024u;
            size_t s0 = (hist_len > max_seed) ? (hist_len - max_seed) : 0u;
            for (size_t p = s0; p < hist_len && p + 8u <= total; p += 4u) {
                uint32_t abs_p = win_abs + (uint32_t)p;
                const uint8_t *pp = win_base + p;
                h6_tbl[pf_hash6(pp, 19)] = abs_p;
                uint32_t v4 = paca_read_le32(pp);
                uint32_t h4 = v4 * 2654435761u;
                pf_row16_ins(&r4_tbl[h4 >> 17], (uint8_t)(h4 >> 9), (uint16_t)(v4 >> 16) ^ (uint16_t)v4, abs_p);
            }
        }
    }

    const int lit_q4 = estimate_lit_q4(data, len);
    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 8u <= total) {
        pf_cand_t m0 = probe_t3(win_base, total, i, win_abs, base_limit, max_win,
                                rep, lit_q4, h6_tbl, r4_tbl, 4, 1);
        if (m0.ml < 2u || m0.gain <= 0) {
            size_t miss = i - anchor;
            i += (miss >= 32u) ? (1u + (miss >> 5)) : 1u;
            continue;
        }
        if (m0.ml < 24u && i + 9u <= total) {
            pf_cand_t m1 = probe_t3(win_base, total, i + 1u, win_abs, base_limit, max_win,
                                    rep, lit_q4, h6_tbl, r4_tbl, 1, 1);
            if (m1.ml >= 2u && m1.gain > m0.gain + 4) { m0 = m1; i++; }
        }

        size_t mi = i;
        uint32_t ml = m0.ml;
        if (m0.rep < 0 && mi > anchor && mi > m0.dist) {
            size_t mr = mi - m0.dist;
            while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                mi--; mr--; ml++;
            }
        }
        int8_t ridx = m0.rep;
        if (ridx < 0) {
            for (int r = 0; r < 4; r++) if (rep[r] == m0.dist) { ridx = (int8_t)r; break; }
        }
        out_seqs[nseq].ll = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml = ml;
        out_seqs[nseq].dist = m0.dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;

        uint32_t r0 = rep[0], r1 = rep[1], r2 = rep[2];
        if (ridx == 0) {}
        else if (ridx == 1) { rep[0] = r1; rep[1] = r0; }
        else if (ridx == 2) { rep[0] = r2; rep[1] = r0; rep[2] = r1; }
        else { rep[0] = m0.dist; rep[1] = r0; rep[2] = r1; rep[3] = r2; }

        size_t end_m = mi + ml;
        if (end_m >= 2u && end_m + 6u <= total) {
            size_t p = end_m - 2u;
            uint32_t abs_p = win_abs + (uint32_t)p;
            const uint8_t *pp = win_base + p;
            h6_tbl[pf_hash6(pp, 19)] = abs_p;
            uint32_t v4 = paca_read_le32(pp);
            uint32_t h4 = v4 * 2654435761u;
            pf_row16_ins(&r4_tbl[h4 >> 17], (uint8_t)(h4 >> 9), (uint16_t)(v4 >> 16) ^ (uint16_t)v4, abs_p);
        }
        i = end_m;
        anchor = i;
    }

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 3;
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

/* ============================================================================
 * Tier 1..2: Ultra-Fast Greedy 1-Way H5 (>200 MB/s encode!)
 * ============================================================================ */

static size_t parse_t1(pf_mf_ctx_t *ctx,
                       const uint8_t *win_base, size_t hist_len, size_t len,
                       pf_mf_seq_t *out_seqs, uint32_t *out_tail_ll) {
    if (!pf_ensure_alloc(ctx, 1)) { *out_tail_ll = (uint32_t)len; return 0; }
    const uint8_t *data = win_base + hist_len;
    const size_t total = hist_len + len;
    const uint32_t max_win = (ctx->max_window < (4u << 20)) ? ctx->max_window : (4u << 20);

    bool continuous = (hist_len > 0 && ctx->last_tier == 1 && ctx->last_end_ptr == data);
    if (!continuous) {
        pf_mf_reset(ctx);
        pf_guard_wrap(ctx, total);
    } else {
        pf_guard_wrap(ctx, len);
        if (ctx->last_end_ptr != data) continuous = false;
    }

    uint32_t * restrict htbl = ctx->h4_fast;
    uint32_t win_abs = continuous ? (ctx->abs_pos - (uint32_t)hist_len) : ctx->abs_pos;
    uint32_t blk_abs = win_abs + (uint32_t)hist_len;
    const uint32_t base_limit = (win_abs > ctx->low_limit) ? win_abs : ctx->low_limit;

    size_t nseq = 0;
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    size_t anchor = hist_len;
    size_t i = hist_len;

    while (i + 8u <= total) {
        const uint8_t *ip = win_base + i;
        uint32_t cur_abs = win_abs + (uint32_t)i;
        uint32_t h = pf_hash5(ip, 17);
        uint32_t c = htbl[h];
        htbl[h] = cur_abs;

        uint32_t ml = 0, dist = 0; int8_t ridx = -1;
        uint32_t max_m = (uint32_t)(total - i);
        if (max_m > PF_MAX_MATCH) max_m = PF_MAX_MATCH;

        if (i == anchor && rep[0] <= i && rep[0] <= max_win &&
            paca_read_le32(ip) == paca_read_le32(ip - rep[0])) {
            ml = 4u + pf_match_len(ip + 4u, ip - rep[0] + 4u, max_m - 4u);
            dist = rep[0]; ridx = 0;
        } else if (c >= base_limit && c < cur_abs && cur_abs - c <= max_win) {
            const uint8_t *rp = win_base + (c - win_abs);
            if (paca_read_le32(rp) == paca_read_le32(ip)) {
                ml = 4u + pf_match_len(ip + 4u, rp + 4u, max_m - 4u);
                dist = cur_abs - c;
            }
        }
        if (ml < 4u) {
            size_t miss = i - anchor;
            i += 1u + (miss >> 5);
            continue;
        }
        size_t mi = i;
        if (ridx < 0 && mi > anchor && mi > dist) {
            size_t mr = mi - dist;
            while (mi > anchor && mr > 0 && win_base[mi - 1u] == win_base[mr - 1u]) {
                mi--; mr--; ml++;
            }
            for (int r = 0; r < 4; r++) if (rep[r] == dist) { ridx = (int8_t)r; break; }
        }
        out_seqs[nseq].ll = (uint32_t)(mi - anchor);
        out_seqs[nseq].ml = ml;
        out_seqs[nseq].dist = dist;
        out_seqs[nseq].rep_idx = ridx;
        nseq++;

        uint32_t r0 = rep[0], r1 = rep[1], r2 = rep[2];
        if (ridx == 0) {}
        else if (ridx == 1) { rep[0] = r1; rep[1] = r0; }
        else if (ridx == 2) { rep[0] = r2; rep[1] = r0; rep[2] = r1; }
        else { rep[0] = dist; rep[1] = r0; rep[2] = r1; rep[3] = r2; }

        i = mi + ml;
        anchor = i;
    }

    ctx->abs_pos      = blk_abs + (uint32_t)len;
    ctx->last_end_ptr = data + len;
    ctx->last_tier    = 1;
    *out_tail_ll = (uint32_t)(total - anchor);
    return nseq;
}

size_t pf_mf_parse_block(pf_mf_ctx_t *ctx,
                         const uint8_t *win_base, size_t hist_len, size_t len,
                         int level,
                         pf_mf_seq_t *out_seqs,
                         uint32_t *out_tail_ll) {
    if (!ctx || len == 0u) {
        if (out_tail_ll) *out_tail_ll = (uint32_t)len;
        return 0;
    }
    if (level <= 2) return parse_t1(ctx, win_base, hist_len, len, out_seqs, out_tail_ll);
    if (level <= 5) return parse_t3(ctx, win_base, hist_len, len, out_seqs, out_tail_ll);
    return parse_t6(ctx, win_base, hist_len, len, level, out_seqs, out_tail_ll);
}
