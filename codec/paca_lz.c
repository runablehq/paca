#include "paca_internal.h"
#include "paca_mf.h"

#include <math.h>
#include <stdlib.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

/* ============================================================================
 * Thread-Local Reusable Encoder & Decoder Scratch Buffers (Zero Per-Block Malloc!)
 * ============================================================================ */

typedef struct {
    size_t         cap_len;
    paca_mf_seq_t *seqs;
    uint8_t       *lit_main;
    uint8_t       *lit_post[4];
    uint8_t       *lane_buf[4];
    uint8_t       *ll_s[4];
    uint8_t       *ml_s[8];
    uint8_t       *off_s[4];
    uint8_t       *al4_s;
    uint8_t       *al2_s;
    uint8_t       *rb_buf;
    size_t         rb_cap;
    uint8_t       *lit_best;
    uint8_t       *lit_try;
    size_t         lit_cap;
    uint8_t       *g_hi;
    uint8_t       *g_bank[8];
    uint16_t      *g_u16;
    uint8_t       *g_prev_lb;
    paca_tans_o0_cache_t   *win_o0;
    paca_tans_o1_cache_t   *win_o1;
    paca_tans_o1_cache_t   *tmp_o1;
    paca_tans_o15_cache_t  *win_o15;
    paca_tans_o15_cache_t  *tmp_o15;
    paca_tans_gram_cache_t *win_gj;
    paca_tans_gram_cache_t *tmp_gj;
} lz_enc_scr_t;

static inline void lz_copy_o0_meta(paca_tans_o0_cache_t *d, const paca_tans_o0_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log = s->table_log;
        d->max_sym   = s->max_sym;
        memcpy(d->freqs, s->freqs, s->max_sym * sizeof(uint16_t));
    }
}

static inline void lz_copy_o1_meta(paca_tans_o1_cache_t *d, const paca_tans_o1_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log    = s->table_log;
        d->num_clusters = s->num_clusters;
        memcpy(d->ctx_lut, s->ctx_lut, 256);
        memcpy(d->freqs, s->freqs, s->num_clusters * sizeof(uint16_t[256]));
    }
}

static inline void lz_copy_o15_meta(paca_tans_o15_cache_t *d, const paca_tans_o15_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log    = s->table_log;
        d->num_clusters = s->num_clusters;
        memcpy(d->p2_cls, s->p2_cls, 256);
        memcpy(d->ctx_lut, s->ctx_lut, 1024);
        memcpy(d->freqs, s->freqs, s->num_clusters * sizeof(uint16_t[256]));
    }
}

static PACA_THREAD_LOCAL lz_enc_scr_t g_enc;

static bool ensure_lz_enc_scr(size_t len) {
    if (len <= g_enc.cap_len) return true;
    size_t nl = (len < 262144u) ? 262144u : len;
    size_t nseq_cap = nl / 2u + 64u;
    size_t rb_cap   = nseq_cap * 6u + 256u;
    size_t lit_cap  = nl * 2u + 49152u;

    free(g_enc.seqs);
    free(g_enc.lit_main);
    for (int a = 0; a < 4; a++) { free(g_enc.lit_post[a]); free(g_enc.lane_buf[a]); free(g_enc.ll_s[a]); free(g_enc.off_s[a]); }
    for (int k = 0; k < 8; k++) free(g_enc.ml_s[k]);
    free(g_enc.al4_s); free(g_enc.al2_s); free(g_enc.rb_buf);
    free(g_enc.lit_best); free(g_enc.lit_try);
    free(g_enc.g_hi);
    for (int b = 0; b < 8; b++) free(g_enc.g_bank[b]);
    free(g_enc.g_u16);
    free(g_enc.g_prev_lb);
    pf_aligned_free(g_enc.win_o0); pf_aligned_free(g_enc.win_o1); pf_aligned_free(g_enc.tmp_o1);
    pf_aligned_free(g_enc.win_o15); pf_aligned_free(g_enc.tmp_o15);
    pf_aligned_free(g_enc.win_gj); pf_aligned_free(g_enc.tmp_gj);
    memset(&g_enc, 0, sizeof(g_enc));

    g_enc.seqs     = (paca_mf_seq_t *)malloc(nseq_cap * sizeof(paca_mf_seq_t));
    g_enc.lit_main = (uint8_t *)malloc(nl + 16u);
    for (int a = 0; a < 4; a++) {
        g_enc.lit_post[a] = (uint8_t *)malloc(nseq_cap + 16u);
        g_enc.lane_buf[a] = (uint8_t *)malloc(nl / 4u + 64u);
        g_enc.ll_s[a]     = (uint8_t *)malloc(nseq_cap + 16u);
        g_enc.off_s[a]    = (uint8_t *)malloc(nseq_cap + 16u);
    }
    for (int k = 0; k < 8; k++) g_enc.ml_s[k] = (uint8_t *)malloc(nseq_cap + 16u);
    g_enc.al4_s    = (uint8_t *)malloc(nseq_cap + 16u);
    g_enc.al2_s    = (uint8_t *)malloc(nseq_cap + 16u);
    g_enc.rb_buf   = (uint8_t *)malloc(rb_cap);
    g_enc.lit_best = (uint8_t *)malloc(lit_cap);
    g_enc.lit_try  = (uint8_t *)malloc(lit_cap);
    g_enc.g_hi     = (uint8_t *)malloc(nl + 16u);
    for (int b = 0; b < 8; b++) g_enc.g_bank[b] = (uint8_t *)malloc(nl + 16u);
    g_enc.g_u16     = (uint16_t *)malloc((nl + 16u) * sizeof(uint16_t));
    g_enc.g_prev_lb = (uint8_t *)malloc(nl + 16u);
    g_enc.win_o0    = (paca_tans_o0_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o0_cache_t));
    g_enc.win_o1   = (paca_tans_o1_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o1_cache_t));
    g_enc.tmp_o1   = (paca_tans_o1_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o1_cache_t));
    g_enc.win_o15  = (paca_tans_o15_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o15_cache_t));
    g_enc.tmp_o15  = (paca_tans_o15_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o15_cache_t));
    g_enc.win_gj   = (paca_tans_gram_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_gram_cache_t));
    g_enc.tmp_gj   = (paca_tans_gram_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_gram_cache_t));

    if (!g_enc.seqs || !g_enc.lit_main || !g_enc.al4_s || !g_enc.al2_s || !g_enc.rb_buf ||
        !g_enc.lit_best || !g_enc.lit_try || !g_enc.g_hi || !g_enc.g_u16 || !g_enc.g_prev_lb ||
        !g_enc.win_o0 || !g_enc.win_o1 || !g_enc.tmp_o1 || !g_enc.win_o15 || !g_enc.tmp_o15 ||
        !g_enc.win_gj || !g_enc.tmp_gj) {
        return false;
    }
    for (int b = 0; b < 8; b++) if (!g_enc.g_bank[b]) return false;
    for (int a = 0; a < 4; a++) {
        if (!g_enc.lit_post[a] || !g_enc.lane_buf[a] || !g_enc.ll_s[a] || !g_enc.off_s[a]) return false;
    }
    for (int k = 0; k < 8; k++) {
        if (!g_enc.ml_s[k]) return false;
    }
    g_enc.cap_len = nl;
    g_enc.rb_cap  = rb_cap;
    g_enc.lit_cap = lit_cap;
    return true;
}

static PACA_THREAD_LOCAL uint8_t *g_dec_scratch = NULL;
static PACA_THREAD_LOCAL size_t   g_dec_scratch_cap = 0;

static uint8_t *get_dec_scratch(size_t need) {
    if (need > g_dec_scratch_cap) {
        size_t new_cap = need + 65536u;
        uint8_t *p = (uint8_t *)realloc(g_dec_scratch, new_cap);
        if (!p) return NULL;
        g_dec_scratch = p;
        g_dec_scratch_cap = new_cap;
    }
    return g_dec_scratch;
}

/* ============================================================================
 * Encoder Helper: ALIGN4 Literal Coding (up to 16cl/lane = 64cl total!)
 * ============================================================================ */

static size_t encode_align4_lits(uint8_t * const lane_buf[4], const uint32_t lane_len[4],
                                 bool try_o1, uint8_t *dst, size_t dst_cap) {
    if (dst_cap < 16u) return PACA_ERROR;
    size_t pos = 0;
    for (int a = 0; a < 4; a++) {
        size_t w = paca_uvarint_write(dst + pos, dst_cap - pos, lane_len[a]);
        if (!w) return PACA_ERROR;
        pos += w;
    }

    size_t tmp_cap = 0;
    for (int a = 0; a < 4; a++) if (lane_len[a] > tmp_cap) tmp_cap = lane_len[a];
    tmp_cap += 32768u;
    uint8_t *tmp_o0 = (uint8_t *)malloc(tmp_cap);
    uint8_t *tmp_o1 = try_o1 ? (uint8_t *)malloc(tmp_cap) : NULL;
    if (!tmp_o0 || (try_o1 && !tmp_o1)) {
        free(tmp_o0); free(tmp_o1);
        return PACA_ERROR;
    }

    for (int a = 0; a < 4; a++) {
        size_t sz0 = paca_tans_encode_o0(lane_buf[a], lane_len[a], 256, 10, tmp_o0, tmp_cap);
        if (sz0 == PACA_ERROR) { free(tmp_o0); free(tmp_o1); return PACA_ERROR; }

        bool use_o1 = false;
        size_t sz1 = PACA_ERROR;

        if (try_o1 && lane_len[a] >= 512u) {
            uint32_t ctx_cnt[256][256];
            memset(ctx_cnt, 0, sizeof(ctx_cnt));
            size_t slen = lane_len[a] >> 3;
            for (int m = 0; m < 8; m++) {
                uint8_t pv = 0;
                const uint8_t *sp = lane_buf[a] + (size_t)m * slen;
                for (size_t i = 0; i < slen; i++) {
                    ctx_cnt[pv][sp[i]]++;
                    pv = sp[i];
                }
            }
            uint8_t lut[256];
            uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];
            uint32_t nc = (lane_len[a] >= 8192u) ? 16u : ((lane_len[a] >= 3072u) ? 8u : 4u);
            paca_cluster_contexts(ctx_cnt, nc, 9, lut, cl);
            sz1 = paca_tans_encode_o1_clust(lane_buf[a], lane_len[a], nc, 9, lut, tmp_o1, tmp_cap);
            if (sz1 != PACA_ERROR && sz1 < sz0) use_o1 = true;
        }

        size_t best_sz = use_o1 ? sz1 : sz0;
        const uint8_t *best_src = use_o1 ? tmp_o1 : tmp_o0;
        if (pos + 1u + best_sz > dst_cap) {
            free(tmp_o0); free(tmp_o1);
            return PACA_ERROR;
        }
        dst[pos++] = use_o1 ? 1u : 0u;
        memcpy(dst + pos, best_src, best_sz);
        pos += best_sz;
    }

    free(tmp_o0);
    free(tmp_o1);
    return pos;
}

/* ============================================================================
 * Byte-Stream LZ Block Compression (PACA v2: DCache-10, 2b-Mant, pb2, O1.5, Reuse)
 * ============================================================================ */

size_t paca_lz_compress_block_v2(paca_mf_ctx_t *mf,
                                 const uint8_t *win_base, size_t hist_len, size_t len,
                                 int level, uint8_t transform_id, bool is_pb2,
                                 const uint8_t *trans_hdr, size_t trans_hdr_len,
                                 paca_lz_reuse_t *reuse,
                                 uint8_t *dst, size_t dst_cap) {
    if (len == 0 || !mf || !ensure_lz_enc_scr(len)) return PACA_ERROR;
    const uint8_t *data = win_base + hist_len;

    paca_mf_seq_t *seqs = g_enc.seqs;
    uint32_t tail_ll = 0;
    int use_post_dlt = 0;
    size_t nseq = paca_mf_parse_block(mf, win_base, hist_len, len, level, is_pb2,
                                      seqs, &tail_ll, &use_post_dlt);

    /* Fast post-match delta check for levels 3..6 */
    if (level >= 3 && level <= 6 && nseq >= 64u) {
        uint32_t dcnt[256] = {0}, rcnt[256] = {0}, dtot = 0;
        size_t pos = 0;
        uint32_t rep0 = 1u;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = seqs[s].ll;
            if (s > 0 && ll > 0 && rep0 <= hist_len + pos) {
                dcnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
                rcnt[data[pos]]++;
                dtot++;
            }
            pos += ll + seqs[s].ml;
            rep0 = seqs[s].dist;
        }
        if (tail_ll > 0 && rep0 <= hist_len + pos) {
            dcnt[(uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0])]++;
            rcnt[data[pos]]++;
            dtot++;
        }
        if (dtot >= 64u) {
            double hd = 0.0, hr = 0.0; uint32_t nzd = 0; double inv = 1.0 / (double)dtot;
            for (int c = 0; c < 256; c++) {
                if (dcnt[c]) { nzd++; hd -= (double)dcnt[c] * log2((double)dcnt[c] * inv); }
                if (rcnt[c]) { hr -= (double)rcnt[c] * log2((double)rcnt[c] * inv); }
            }
            if (hd + 512.0 + (double)nzd * 6.0 < hr) use_post_dlt = 1;
        }
    }

    /* Decide pb2 sub-flags (LL4, ML8, DLT4) if is_pb2 */
    bool pb2_ll4 = false, pb2_ml8 = false, pb2_dlt4 = false;
    if (is_pb2 && level >= 6 && nseq >= 512u) {
        uint32_t ll1[PACA_LEN_BINS] = {0}, ll4[4][PACA_LEN_BINS];
        uint32_t ml2[2][PACA_LEN_BINS], ml8[8][PACA_LEN_BINS];
        uint32_t dp1[256] = {0}, dp4[4][256];
        memset(ll4, 0, sizeof(ll4));
        memset(ml2, 0, sizeof(ml2));
        memset(ml8, 0, sizeof(ml8));
        memset(dp4, 0, sizeof(dp4));
        size_t p = 0; uint32_t r0 = 1u;
        for (size_t s = 0; s < nseq; s++) {
            uint32_t ll = seqs[s].ll, ml = seqs[s].ml;
            uint32_t ev; int ex;
            uint8_t lb = paca_len_to_bin(ll, &ev, &ex);
            ll1[lb]++; ll4[p & 3u][lb]++;
            if (use_post_dlt && s > 0 && ll > 0) {
                uint8_t dv = (uint8_t)(data[p] - data[(ptrdiff_t)p - (ptrdiff_t)r0]);
                dp1[dv]++; dp4[p & 3u][dv]++;
            }
            p += ll;
            uint8_t mb = paca_len_to_bin(ml - 2u, &ev, &ex);
            uint32_t lst = (ll == 0u) ? 1u : 0u;
            ml2[lst][mb]++; ml8[(lst << 2) | (p & 3u)][mb]++;
            p += ml; r0 = seqs[s].dist;
        }
        if (use_post_dlt && nseq > 0 && tail_ll > 0) {
            uint8_t dv = (uint8_t)(data[p] - data[(ptrdiff_t)p - (ptrdiff_t)r0]);
            dp1[dv]++; dp4[p & 3u][dv]++;
        }
        double b_ll1 = paca_tans_estimate_bits(ll1, PACA_LEN_BINS, 10, NULL);
        double b_ll4 = 0.0;
        for (int a = 0; a < 4; a++) b_ll4 += paca_tans_estimate_bits(ll4[a], PACA_LEN_BINS, 9, NULL);
        pb2_ll4 = (b_ll4 + 2048.0 < b_ll1);

        double b_ml2 = paca_tans_estimate_bits(ml2[0], PACA_LEN_BINS, 9, NULL) +
                       paca_tans_estimate_bits(ml2[1], PACA_LEN_BINS, 9, NULL);
        double b_ml8 = 0.0;
        for (int k = 0; k < 8; k++) b_ml8 += paca_tans_estimate_bits(ml8[k], PACA_LEN_BINS, 9, NULL);
        pb2_ml8 = (b_ml8 + 3072.0 < b_ml2);

        if (use_post_dlt) {
            double b_d1 = paca_tans_estimate_bits(dp1, 256, 9, NULL);
            double b_d4 = 0.0;
            for (int a = 0; a < 4; a++) b_d4 += paca_tans_estimate_bits(dp4[a], 256, 9, NULL);
            pb2_dlt4 = (b_d4 + 512.0 < b_d1);
        }
    }

    paca_bitwriter_t bw;
    paca_bw_init(&bw, g_enc.rb_buf, g_enc.rb_cap);

    uint32_t n_lits = 0;
    uint32_t n_post[4] = {0}, n_ll[4] = {0}, n_ml[8] = {0}, n_off[4] = {0};
    uint32_t n_al4 = 0, n_al2 = 0, lane_len[4] = {0};
    size_t pos = 0;
    uint32_t rep0 = 1u;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll;
        uint32_t ev = 0; int ex = 0;
        uint8_t lb = paca_len_to_bin(ll, &ev, &ex);
        uint32_t lctx = pb2_ll4 ? (uint32_t)(pos & 3u) : 0u;
        g_enc.ll_s[lctx][n_ll[lctx]++] = lb;
        if (ex > 0) paca_bw_put(&bw, ev, ex);

        uint32_t ll_rem = ll;
        if (use_post_dlt && s > 0 && ll_rem > 0) {
            uint32_t dctx = pb2_dlt4 ? (uint32_t)(pos & 3u) : 0u;
            g_enc.lit_post[dctx][n_post[dctx]++] = (uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0]);
            pos++;
            ll_rem--;
        }
        if (level >= 3) {
            for (uint32_t k = 0; k < ll_rem; k++) {
                uint8_t ch = data[pos];
                g_enc.lit_main[n_lits++] = ch;
                g_enc.lane_buf[pos & 3u][lane_len[pos & 3u]++] = ch;
                pos++;
            }
        } else if (ll_rem > 0) {
            memcpy(g_enc.lit_main + n_lits, data + pos, ll_rem);
            n_lits += ll_rem;
            pos += ll_rem;
        }

        uint32_t ml = seqs[s].ml;
        uint8_t mbin = paca_len_to_bin(ml - 2u, &ev, &ex);
        uint32_t lst = (ll == 0u) ? 1u : 0u;
        uint32_t mctx = pb2_ml8 ? ((lst << 2) | (uint32_t)(pos & 3u)) : lst;
        g_enc.ml_s[mctx][n_ml[mctx]++] = mbin;
        if (ex > 0) paca_bw_put(&bw, ev, ex);

        uint8_t osym;
        if (seqs[s].rep_idx >= 0) {
            osym = (uint8_t)seqs[s].rep_idx;
        } else {
            uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
            uint8_t slot = paca_dist_to_slot_v2(seqs[s].dist, is_pb2, &rv, &rb, &ua, &asym);
            osym = (uint8_t)(PACA_DCACHE_N + slot);
            if (rb > 0) paca_bw_put(&bw, rv, rb);
            if (ua == 1)      g_enc.al4_s[n_al4++] = asym;
            else if (ua == 2) g_enc.al2_s[n_al2++] = asym;
        }
        int mc = paca_ml_to_cat(ml);
        g_enc.off_s[mc][n_off[mc]++] = osym;

        rep0 = seqs[s].dist;
        pos += ml;
    }

    {
        uint32_t ll_rem = tail_ll;
        if (use_post_dlt && nseq > 0 && ll_rem > 0) {
            uint32_t dctx = pb2_dlt4 ? (uint32_t)(pos & 3u) : 0u;
            g_enc.lit_post[dctx][n_post[dctx]++] = (uint8_t)(data[pos] - data[(ptrdiff_t)pos - (ptrdiff_t)rep0]);
            pos++;
            ll_rem--;
        }
        if (level >= 3) {
            for (uint32_t k = 0; k < ll_rem; k++) {
                uint8_t ch = data[pos];
                g_enc.lit_main[n_lits++] = ch;
                g_enc.lane_buf[pos & 3u][lane_len[pos & 3u]++] = ch;
                pos++;
            }
        } else if (ll_rem > 0) {
            memcpy(g_enc.lit_main + n_lits, data + pos, ll_rem);
            n_lits += ll_rem;
            pos += ll_rem;
        }
    }

    size_t raw_bits_bytes = paca_bw_finish(&bw);

    /* Literal coding competition: O0 (cached) vs O1 (<=64cl cached) vs O1.5 (<=64cl cached) vs ALIGN4.
     * Keep `reuse` untouched during competition so ONLY the winning mode mutates `reuse`! */
    uint8_t *lit_best_buf = g_enc.lit_best;
    uint8_t *lit_try_buf  = g_enc.lit_try;
    size_t   lit_cap      = g_enc.lit_cap;

    if (reuse) lz_copy_o0_meta(g_enc.win_o0, &reuse->lit_o0);
    uint8_t best_lit_mode = PACA_LIT_O0;

    size_t w0 = paca_uvarint_write(lit_best_buf, lit_cap, n_lits);
    int lit_tlog = (level <= 1) ? 9 : 10;
    size_t best_lit_sz = paca_tans_encode_o0_cached(g_enc.lit_main, n_lits, 256, lit_tlog,
                                                    reuse ? g_enc.win_o0 : NULL,
                                                    lit_best_buf + w0, lit_cap - w0);
    if (best_lit_sz != PACA_ERROR) best_lit_sz += w0;

    if (level >= 6 && n_lits >= 512u && best_lit_sz != PACA_ERROR) {
        /* 1. Try reusing previous block's O1 / O1.5 table FIRST (instant, saves headers!) */
        if (reuse && reuse->lit_o1.valid) {
            lz_copy_o1_meta(g_enc.tmp_o1, &reuse->lit_o1);
            size_t wr = paca_uvarint_write(lit_try_buf, lit_cap, n_lits);
            size_t szr = paca_tans_encode_o1_cached(g_enc.lit_main, n_lits, 0, 9, NULL,
                                                    g_enc.tmp_o1, true, lit_try_buf + wr, lit_cap - wr);
            if (szr != PACA_ERROR && szr + wr < best_lit_sz) {
                best_lit_sz = szr + wr;
                best_lit_mode = PACA_LIT_O1_CLUST;
                lz_copy_o1_meta(g_enc.win_o1, g_enc.tmp_o1);
                uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
            }
        }
        if (level >= 6 && reuse && reuse->lit_o15.valid) {
            lz_copy_o15_meta(g_enc.tmp_o15, &reuse->lit_o15);
            size_t wr = paca_uvarint_write(lit_try_buf, lit_cap, n_lits);
            size_t szr = paca_tans_encode_o15_cached(g_enc.lit_main, n_lits, 0, 9, NULL, NULL,
                                                     g_enc.tmp_o15, true, lit_try_buf + wr, lit_cap - wr);
            if (szr != PACA_ERROR && szr + wr < best_lit_sz) {
                best_lit_sz = szr + wr;
                best_lit_mode = PACA_LIT_O15_CLUST;
                lz_copy_o15_meta(g_enc.win_o15, g_enc.tmp_o15);
                uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
            }
        }

        /* 2. Train fresh O1 (<=16cl 10b / <=32cl 9b / <=64cl 9b) */
        bool train_fresh_o1 = (level >= 9) || (best_lit_mode == PACA_LIT_O0);
        if (train_fresh_o1) {
            uint32_t o1_cnt[256][256];
            memset(o1_cnt, 0, sizeof(o1_cnt));
            size_t slen = n_lits >> 3;
            for (int m = 0; m < 8; m++) {
                uint8_t pv = 0;
                const uint8_t *sp = g_enc.lit_main + (size_t)m * slen;
                for (size_t i = 0; i < slen; i++) {
                    o1_cnt[pv][sp[i]]++;
                    pv = sp[i];
                }
            }
            uint8_t lut[256];
            uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];

            if (level >= 9 || n_lits < 16384u || level < 6) {
                uint32_t nc = (n_lits >= 4096u) ? 16u : ((n_lits >= 1536u) ? 8u : 4u);
                paca_cluster_contexts(o1_cnt, nc, 10, lut, cl);
                if (reuse) lz_copy_o1_meta(g_enc.tmp_o1, &reuse->lit_o1);
                size_t w1 = paca_uvarint_write(lit_try_buf, lit_cap, n_lits);
                size_t sz1 = paca_tans_encode_o1_cached(g_enc.lit_main, n_lits, nc, 10, lut,
                                                        reuse ? g_enc.tmp_o1 : NULL, false,
                                                        lit_try_buf + w1, lit_cap - w1);
                if (sz1 != PACA_ERROR && sz1 + w1 < best_lit_sz) {
                    best_lit_sz = sz1 + w1;
                    best_lit_mode = PACA_LIT_O1_CLUST;
                    if (reuse) lz_copy_o1_meta(g_enc.win_o1, g_enc.tmp_o1);
                    uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
                }
            }

            if ((level >= 9 && n_lits >= 10240u) || (level >= 6 && level < 9 && n_lits >= 16384u)) {
                uint32_t nc_hi = (level >= 9 && n_lits >= 24576u) ? 64u : 32u;
                paca_cluster_contexts(o1_cnt, nc_hi, 9, lut, cl);
                if (reuse) lz_copy_o1_meta(g_enc.tmp_o1, &reuse->lit_o1);
                size_t w2 = paca_uvarint_write(lit_try_buf, lit_cap, n_lits);
                size_t sz2 = paca_tans_encode_o1_cached(g_enc.lit_main, n_lits, nc_hi, 9, lut,
                                                        reuse ? g_enc.tmp_o1 : NULL, false,
                                                        lit_try_buf + w2, lit_cap - w2);
                if (sz2 != PACA_ERROR && sz2 + w2 < best_lit_sz) {
                    best_lit_sz = sz2 + w2;
                    best_lit_mode = PACA_LIT_O1_CLUST;
                    if (reuse) lz_copy_o1_meta(g_enc.win_o1, g_enc.tmp_o1);
                    uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
                }
            }
        }

        /* 3. Train fresh Order-1.5 (4-class p2 x p1 -> 64cl 9-bit = 128 KiB L1D) at level >= 9
         * on literal-rich non-pb2 blocks! */
        if (!is_pb2 && level >= 9 && n_lits >= 16384u) {
            uint32_t p2_cnt[256][256];
            memset(p2_cnt, 0, sizeof(p2_cnt));
            size_t slen = n_lits >> 3;
            for (int m = 0; m < 8; m++) {
                uint8_t pv1 = 0, pv2 = 0;
                const uint8_t *sp = g_enc.lit_main + (size_t)m * slen;
                for (size_t i = 0; i < slen; i++) {
                    p2_cnt[pv2][sp[i]]++;
                    pv2 = pv1; pv1 = sp[i];
                }
            }
            uint8_t p2_cls[256];
            paca_learn_p2_classes(p2_cnt, 4u, p2_cls);

            uint32_t (*c15)[256] = (uint32_t (*)[256])calloc(1024, sizeof(uint32_t[256]));
            if (c15) {
                for (int m = 0; m < 8; m++) {
                    uint8_t pv1 = 0, pv2 = 0;
                    const uint8_t *sp = g_enc.lit_main + (size_t)m * slen;
                    for (size_t i = 0; i < slen; i++) {
                        c15[((uint32_t)p2_cls[pv2] << 8) | pv1][sp[i]]++;
                        pv2 = pv1; pv1 = sp[i];
                    }
                }
                uint8_t lut15[1024];
                uint32_t cl15[PACA_TANS_MAX_CLUSTERS][256];
                uint32_t nc15 = (n_lits >= 32768u) ? 64u : 32u;
                paca_cluster_contexts_n(c15, 1024u, nc15, 9, lut15, cl15);
                free(c15);

                if (reuse) lz_copy_o15_meta(g_enc.tmp_o15, &reuse->lit_o15);
                size_t w15 = paca_uvarint_write(lit_try_buf, lit_cap, n_lits);
                size_t sz15 = paca_tans_encode_o15_cached(g_enc.lit_main, n_lits, nc15, 9,
                                                          p2_cls, lut15,
                                                          reuse ? g_enc.tmp_o15 : NULL, false,
                                                          lit_try_buf + w15, lit_cap - w15);
                if (sz15 != PACA_ERROR && sz15 + w15 < best_lit_sz) {
                    best_lit_sz = sz15 + w15;
                    best_lit_mode = PACA_LIT_O15_CLUST;
                    if (reuse) lz_copy_o15_meta(g_enc.win_o15, g_enc.tmp_o15);
                    uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
                }
            }
        }
    }

    /* 4. ALIGN4 (pos & 3) with optional per-lane <=16cl O1 */
    if (level >= 6 && n_lits >= 512u && best_lit_sz != PACA_ERROR) {
        double h_all = paca_byte_h0(g_enc.lit_main, n_lits) * (double)n_lits;
        double h_4 = 0.0;
        for (int a = 0; a < 4; a++) h_4 += paca_byte_h0(g_enc.lane_buf[a], lane_len[a]) * (double)lane_len[a];
        if (h_4 + 1200.0 < h_all || (level >= 6 && is_pb2)) {
            size_t sz4 = encode_align4_lits(g_enc.lane_buf, lane_len, (level >= 9 || is_pb2), lit_try_buf, lit_cap);
            if (sz4 != PACA_ERROR && sz4 < best_lit_sz) {
                best_lit_sz = sz4;
                best_lit_mode = PACA_LIT_ALIGN4;
                uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
            }
        }
    }

    /* Commit ONLY the winning literal mode's cache update */
    if (reuse && best_lit_sz != PACA_ERROR) {
        if (best_lit_mode == PACA_LIT_O0) {
            lz_copy_o0_meta(&reuse->lit_o0, g_enc.win_o0);
        } else if (best_lit_mode == PACA_LIT_O1_CLUST) {
            lz_copy_o1_meta(&reuse->lit_o1, g_enc.win_o1);
        } else if (best_lit_mode == PACA_LIT_O15_CLUST) {
            lz_copy_o15_meta(&reuse->lit_o15, g_enc.win_o15);
        }
    }

    size_t out_pos = 0;
    bool ok = (best_lit_sz != PACA_ERROR && !bw.overflow);

    if (ok) {
        bool allow_hist = (hist_len > 0 && (transform_id == PACA_TRANS_ID ||
                                            transform_id == PACA_TRANS_ARM64_BCJ ||
                                            transform_id == PACA_TRANS_X86_BCJ));
        uint8_t blk_hdr = (uint8_t)(
            PACA_BLK_LZ |
            ((transform_id & 7u) << 3) |
            (allow_hist ? PACA_BLK_FLAG_HISTORY : 0u) |
            (use_post_dlt ? PACA_BLK_FLAG_POST_DLT : 0u)
        );
        uint8_t lz_flags = (uint8_t)(
            (best_lit_mode & 3u) |
            (is_pb2   ? PACA_LZ_FLAG_PB2      : 0u) |
            (pb2_ll4  ? PACA_LZ_FLAG_PB2_LL4  : 0u) |
            (pb2_ml8  ? PACA_LZ_FLAG_PB2_ML8  : 0u) |
            (pb2_dlt4 ? PACA_LZ_FLAG_PB2_DLT4 : 0u)
        );

        if (1u + trans_hdr_len + 128u + best_lit_sz > dst_cap) {
            ok = false;
        } else {
            dst[out_pos++] = blk_hdr;
            if (trans_hdr_len > 0) {
                memcpy(dst + out_pos, trans_hdr, trans_hdr_len);
                out_pos += trans_hdr_len;
            }
            dst[out_pos++] = lz_flags;

            #define PUT_V(VAL) do { \
                size_t _w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, (uint64_t)(VAL)); \
                if (!_w) { ok = false; } else { out_pos += _w; } \
            } while (0)

            PUT_V(nseq);
            PUT_V(tail_ll);
            if (pb2_ll4) { PUT_V(n_ll[0]); PUT_V(n_ll[1]); PUT_V(n_ll[2]); }
            if (pb2_ml8) {
                for (int k = 0; k < 7 && ok; k++) PUT_V(n_ml[k]);
            } else {
                PUT_V(n_ml[1]);
            }
            PUT_V(n_off[0]); PUT_V(n_off[1]); PUT_V(n_off[2]);
            if (is_pb2) { PUT_V(n_al4); PUT_V(n_al2); }
            if (use_post_dlt) {
                if (pb2_dlt4) { for (int a = 0; a < 4 && ok; a++) PUT_V(n_post[a]); }
                else          { PUT_V(n_post[0]); }
            }
            PUT_V(raw_bits_bytes);
            #undef PUT_V

            if (ok) {
                if (out_pos + best_lit_sz > dst_cap) ok = false;
                else { memcpy(dst + out_pos, lit_best_buf, best_lit_sz); out_pos += best_lit_sz; }
            }
        }
    }

    if (ok && use_post_dlt) {
        int nd = pb2_dlt4 ? 4 : 1;
        for (int a = 0; a < nd && ok; a++) {
            size_t sz = paca_tans_encode_o0_cached(g_enc.lit_post[a], n_post[a], 256, 9,
                                                   reuse ? &reuse->lit_post[a] : NULL,
                                                   dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
    }

    if (ok && nseq > 0) {
        size_t sz;
        int nll_s = pb2_ll4 ? 4 : 1;
        for (int a = 0; a < nll_s && ok; a++) {
            int tl = (!pb2_ll4 && n_ll[a] >= 16384u) ? 10 : 9;
            sz = paca_tans_encode_o0_cached(g_enc.ll_s[a], n_ll[a], PACA_LEN_BINS, tl,
                                            reuse ? &reuse->ll[a] : NULL,
                                            dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
        int nml_s = pb2_ml8 ? 8 : 2;
        for (int k = 0; k < nml_s && ok; k++) {
            sz = paca_tans_encode_o0_cached(g_enc.ml_s[k], n_ml[k], PACA_LEN_BINS, 9,
                                            reuse ? &reuse->ml[k] : NULL,
                                            dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
        for (int mc = 0; mc < 4 && ok; mc++) {
            int tl = (n_off[mc] >= 16384u) ? 10 : 9;
            sz = paca_tans_encode_o0_cached(g_enc.off_s[mc], n_off[mc], PACA_OFF_BINS, tl,
                                            reuse ? &reuse->off[mc] : NULL,
                                            dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
        if (is_pb2 && ok) {
            sz = paca_tans_encode_o0_cached(g_enc.al4_s, n_al4, PACA_ALIGN4_BINS, 9,
                                            reuse ? &reuse->align4 : NULL,
                                            dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
        if (is_pb2 && ok) {
            sz = paca_tans_encode_o0_cached(g_enc.al2_s, n_al2, PACA_ALIGN2_BINS, 9,
                                            reuse ? &reuse->align2 : NULL,
                                            dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) ok = false; else out_pos += sz;
        }
        if (ok) {
            if (out_pos + raw_bits_bytes > dst_cap) ok = false;
            else { memcpy(dst + out_pos, g_enc.rb_buf, raw_bits_bytes); out_pos += raw_bits_bytes; }
        }
    }

    return ok ? out_pos : PACA_ERROR;
}

/* Backwards-compatible wrapper used by paca_columnar.c */
static PACA_THREAD_LOCAL paca_mf_ctx_t *g_col_mf = NULL;
size_t paca_lz_compress_block(const uint8_t *win_base, size_t hist_len, size_t len,
                              int level, uint8_t transform_id, bool allow_min2,
                              const uint8_t *trans_hdr, size_t trans_hdr_len,
                              uint8_t *dst, size_t dst_cap) {
    (void)allow_min2;
    if (!g_col_mf) {
        g_col_mf = paca_mf_create(6, 262144u, 262144u);
        if (!g_col_mf) return PACA_ERROR;
    }
    paca_mf_reset(g_col_mf);
    return paca_lz_compress_block_v2(g_col_mf, win_base, hist_len, len,
                                     (level > 6) ? 6 : level, transform_id, false,
                                     trans_hdr, trans_hdr_len, NULL, dst, dst_cap);
}

/* ============================================================================
 * Byte-Stream LZ Decoder (Branchless DCache-10 + 2b-Mant + 4-Ahead Prefetch!)
 * ============================================================================ */

#if PACA_USE_NEON
static PACA_ALIGN(64) const uint8_t kRepeatTbl[17][16] = {
    {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0},
    {0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0},
    {0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1},
    {0,1,2,0, 1,2,0,1, 2,0,1,2, 0,1,2,0},
    {0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3},
    {0,1,2,3, 4,0,1,2, 3,4,0,1, 2,3,4,0},
    {0,1,2,3, 4,5,0,1, 2,3,4,5, 0,1,2,3},
    {0,1,2,3, 4,5,6,0, 1,2,3,4, 5,6,0,1},
    {0,1,2,3, 4,5,6,7, 0,1,2,3, 4,5,6,7},
    {0,1,2,3, 4,5,6,7, 8,0,1,2, 3,4,5,6},
    {0,1,2,3, 4,5,6,7, 8,9,0,1, 2,3,4,5},
    {0,1,2,3, 4,5,6,7, 8,9,10,0,1,2,3,4},
    {0,1,2,3, 4,5,6,7, 8,9,10,11,0,1,2,3},
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,0,1,2},
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,13,0,1},
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,13,14,0},
    {0,1,2,3, 4,5,6,7, 8,9,10,11,12,13,14,15}
};
static PACA_ALIGN(16) const uint8_t kRepeatStep[16] = {
    16, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15
};
static PACA_ALIGN(64) const uint8_t kAlign4Perm[4][16] = {
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15 },
    { 1, 2, 3, 0,  5, 6, 7, 4,  9,10,11, 8, 13,14,15,12 },
    { 2, 3, 0, 1,  6, 7, 4, 5, 10,11, 8, 9, 14,15,12,13 },
    { 3, 0, 1, 2,  7, 4, 5, 6, 11, 8, 9,10, 15,12,13,14 }
};

static inline void wildcopy16(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t i = 0;
    do {
        vst1q_u8(dst + i, vld1q_u8(src + i));
        i += 16;
    } while (i < len);
}
#endif

static inline bool copy_align4_lits(uint8_t *out, size_t *io_pos, uint32_t ll,
                                    uint8_t *lane_ptr[4], uint8_t * const lane_end[4]) {
    size_t pos = *io_pos;
    while (ll > 0 && (pos & 3u) != 0) {
        uint32_t a = (uint32_t)(pos & 3u);
        if (lane_ptr[a] >= lane_end[a]) return false;
        out[pos++] = *lane_ptr[a]++;
        ll--;
    }
#if PACA_USE_NEON
    if (ll >= 64u) {
        uint32_t chunks = ll >> 6;
        uint32_t need16 = chunks << 4;
        if ((size_t)(lane_end[0] - lane_ptr[0]) < need16 ||
            (size_t)(lane_end[1] - lane_ptr[1]) < need16 ||
            (size_t)(lane_end[2] - lane_ptr[2]) < need16 ||
            (size_t)(lane_end[3] - lane_ptr[3]) < need16) {
            return false;
        }
        uint8_t *p0 = lane_ptr[0], *p1 = lane_ptr[1], *p2 = lane_ptr[2], *p3 = lane_ptr[3];
        for (uint32_t c = 0; c < chunks; c++) {
            uint8x16x4_t v;
            v.val[0] = vld1q_u8(p0); p0 += 16;
            v.val[1] = vld1q_u8(p1); p1 += 16;
            v.val[2] = vld1q_u8(p2); p2 += 16;
            v.val[3] = vld1q_u8(p3); p3 += 16;
            vst4q_u8(out + pos, v);
            pos += 64;
        }
        lane_ptr[0] = p0; lane_ptr[1] = p1; lane_ptr[2] = p2; lane_ptr[3] = p3;
        ll &= 63u;
    }
#endif
    while (ll >= 4u) {
        if (lane_ptr[0] >= lane_end[0] || lane_ptr[1] >= lane_end[1] ||
            lane_ptr[2] >= lane_end[2] || lane_ptr[3] >= lane_end[3]) {
            return false;
        }
        out[pos + 0] = *lane_ptr[0]++;
        out[pos + 1] = *lane_ptr[1]++;
        out[pos + 2] = *lane_ptr[2]++;
        out[pos + 3] = *lane_ptr[3]++;
        pos += 4;
        ll -= 4;
    }
    while (ll > 0u) {
        uint32_t a = (uint32_t)(pos & 3u);
        if (lane_ptr[a] >= lane_end[a]) return false;
        out[pos++] = *lane_ptr[a]++;
        ll--;
    }
    *io_pos = pos;
    return true;
}

typedef struct {
    uint32_t ll;
    uint32_t ml;
    uint32_t dist;
    uint32_t match_pos; /* Precomputed output offset for 4-ahead prefetch! */
} lz_dec_seq_t;

typedef struct {
    const uint8_t *ll_p[4];
    const uint8_t *ml_p[8];
    const uint8_t *off_p[4];
    const uint8_t *al4_p;
    const uint8_t *al2_p;
    const uint8_t *rb_src;
    size_t         rbit;
    size_t         rb_limit_bits;
    uint32_t       rep0, rep1, rep2, rep3;
    size_t         cur_pos;
} lz_seq_dec_state_t;

/* Packed L1D lookup tables for 2-bit mantissa slots (0..109, up to 64 MiB) & lengths (0..53) */
static PACA_ALIGN(64) uint32_t g_len_tbl[256];
static PACA_ALIGN(64) uint8_t  g_ml_cat[256];
static PACA_ALIGN(64) uint64_t g_off_tbl_txt[256]; /* (base_d << 5) | rb */
static PACA_ALIGN(64) uint64_t g_off_tbl_pb2[256]; /* (base_d << 7) | (ua << 5) | rb */
static bool     g_lz_tbl_init = false;

static void init_lz_dec_tables(void) {
    if (__builtin_expect(g_lz_tbl_init, 1)) return;
    memset(g_len_tbl, 0, sizeof(g_len_tbl));
    memset(g_off_tbl_txt, 0, sizeof(g_off_tbl_txt));
    memset(g_off_tbl_pb2, 0, sizeof(g_off_tbl_pb2));
    for (uint32_t b = 0; b < 256u; b++) {
        if (b < PACA_LEN_BINS) {
            uint32_t base = 0; int ex = 0;
            paca_bin_to_len_info((uint8_t)b, &base, &ex);
            uint32_t cat = (uint32_t)paca_ml_to_cat(base + 2u);
            g_len_tbl[b] = (base << 8) | (cat << 5) | (uint32_t)ex;
            g_ml_cat[b] = (uint8_t)cat;
        } else {
            g_len_tbl[b] = (3u << 5);
            g_ml_cat[b] = 3u;
        }
    }
    for (uint32_t s = 0; s < PACA_OFF_BINS - PACA_DCACHE_N; s++) {
        uint32_t bd = 0; int rb = 0, ua = 0;
        paca_slot_to_dist_v2((uint8_t)s, false, &bd, &rb, &ua);
        g_off_tbl_txt[PACA_DCACHE_N + s] = ((uint64_t)bd << 5) | (uint64_t)rb;
        paca_slot_to_dist_v2((uint8_t)s, true, &bd, &rb, &ua);
        g_off_tbl_pb2[PACA_DCACHE_N + s] = ((uint64_t)bd << 7) | ((uint64_t)ua << 5) | (uint64_t)rb;
    }
    g_lz_tbl_init = true;
}

/* Fast Path Stage A: Non-PB2 3-Subpass OOO-Decoupled Tile Decoder (ZERO align streams!) */
PACA_NOINLINE
static bool decode_seq_tile_txt(lz_seq_dec_state_t *st, lz_dec_seq_t *tile, uint32_t cnt) {
    const uint8_t *ll_p = st->ll_p[0];
    uint8_t mbin_t[256];
    uint8_t osym_t[256];

    {
        const uint8_t *ml0_p = st->ml_p[0];
        const uint8_t *ml1_p = st->ml_p[1];
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t is_z = (ll_p[i] == 0u);
            mbin_t[i] = is_z ? *ml1_p : *ml0_p;
            ml1_p += is_z;
            ml0_p += (1u - is_z);
        }
        st->ml_p[0] = ml0_p;
        st->ml_p[1] = ml1_p;
    }

    {
        const uint8_t *o0_p = st->off_p[0], *o1_p = st->off_p[1];
        const uint8_t *o2_p = st->off_p[2], *o3_p = st->off_p[3];
        const uint8_t *cat_tbl = g_ml_cat;
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t mc = cat_tbl[mbin_t[i]];
            const uint8_t *pa = (mc & 1u) ? o1_p : o0_p;
            const uint8_t *pb = (mc & 1u) ? o3_p : o2_p;
            osym_t[i] = (mc & 2u) ? *pb : *pa;
            o0_p += (mc == 0u); o1_p += (mc == 1u);
            o2_p += (mc == 2u); o3_p += (mc == 3u);
        }
        st->off_p[0] = o0_p; st->off_p[1] = o1_p;
        st->off_p[2] = o2_p; st->off_p[3] = o3_p;
    }

    {
        const uint8_t * restrict rb_src = st->rb_src;
        size_t rbit = st->rbit;
        size_t cpos = st->cur_pos;
        const uint32_t * restrict ltbl = g_len_tbl;
        const uint64_t * restrict otbl = g_off_tbl_txt;

        /* Subpass 3a: Zero-MTF bit-unpack (pure 1-cycle rbit chain -> 2-3 seq/cycle OOO!) */
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t li   = ltbl[ll_p[i]];
            uint32_t mi   = ltbl[mbin_t[i]];
            uint64_t oi   = otbl[osym_t[i]];

            uint32_t lex  = li & 31u;
            uint32_t mex  = mi & 31u;
            uint32_t orb  = (uint32_t)(oi & 31u);

            uint64_t w;
            memcpy(&w, rb_src + (rbit >> 3), 8);
            w >>= (rbit & 7u);

            uint32_t ll    = (li >> 8) + (uint32_t)(w & ((1ULL << lex) - 1ULL));
            w >>= lex;
            uint32_t ml    = (mi >> 8) + 2u + (uint32_t)(w & ((1ULL << mex) - 1ULL));
            uint32_t raw_v;
            if (__builtin_expect(lex + mex + orb <= 56u, 1)) {
                w >>= mex;
                raw_v = (uint32_t)(w & ((1ULL << orb) - 1ULL));
            } else {
                size_t rb2 = rbit + lex + mex;
                uint64_t w2 = 0;
                if ((rb2 >> 3) + 8u <= ((st->rb_limit_bits + 7u) >> 3) + 32u) {
                    memcpy(&w2, rb_src + (rb2 >> 3), 8);
                    w2 >>= (rb2 & 7u);
                }
                raw_v = (uint32_t)(w2 & ((1ULL << orb) - 1ULL));
            }
            rbit += (size_t)(lex + mex + orb);

            cpos += ll;
            tile[i].ll        = ll;
            tile[i].ml        = ml;
            tile[i].dist      = (uint32_t)(oi >> 5) + raw_v + 1u;
            tile[i].match_pos = (uint32_t)cpos;
            cpos += ml;
        }

        /* Subpass 3b: Tiny 100% branchless DCache-10 + 4-Rep MTF resolution! */
        uint32_t rep0 = st->rep0, rep1 = st->rep1, rep2 = st->rep2, rep3 = st->rep3;
        static const int8_t kTxtDelta[16] = {0, 0, 0, 0, -1, 1, -2, 2, -3, 3, 0, 0, 0, 0, 0, 0};
        uint32_t bad_delta = 0u;

        for (uint32_t i = 0; i < cnt; i++) {
            uint8_t  osym   = osym_t[i];
            uint32_t d_new  = tile[i].dist;
            uint32_t d01    = (osym & 1u) ? rep1 : rep0;
            uint32_t d23    = (osym & 1u) ? rep3 : rep2;
            uint32_t d_r4   = (osym & 2u) ? d23 : d01;
            int32_t  delta  = kTxtDelta[osym & 15u];
            uint32_t is_near = (uint32_t)(osym >= 4u) & (uint32_t)(osym < PACA_DCACHE_N);
            bad_delta |= is_near & (uint32_t)(delta < 0) & (uint32_t)(rep0 <= (uint32_t)(-delta));
            uint32_t d_near = rep0 + (uint32_t)delta;
            uint32_t d_dc   = (osym < 4u) ? d_r4 : d_near;
            uint32_t dist   = (osym < PACA_DCACHE_N) ? d_dc : d_new;

            uint32_t nr1 = (osym == 0u) ? rep1 : rep0;
            uint32_t nr2 = (osym <= 1u) ? rep2 : rep1;
            uint32_t nr3 = (osym <= 2u) ? rep3 : rep2;
            rep0 = dist; rep1 = nr1; rep2 = nr2; rep3 = nr3;
            tile[i].dist = dist;
        }

        st->ll_p[0] = ll_p + cnt;
        st->rbit    = rbit;
        st->cur_pos = cpos;
        st->rep0 = rep0; st->rep1 = rep1; st->rep2 = rep2; st->rep3 = rep3;
        return (!bad_delta) && (rbit <= st->rb_limit_bits);
    }
}

/* PB2 Path Stage A: 3-Subpass OOO Fast Path (!pb2_ll4 && !pb2_ml8) + Full PB2 Path */
PACA_NOINLINE
static bool decode_seq_tile_pb2(lz_seq_dec_state_t * restrict st,
                                lz_dec_seq_t * restrict tile, uint32_t cnt,
                                bool pb2_ll4, bool pb2_ml8) {
    const uint8_t * restrict rb_src = st->rb_src;
    const uint8_t *al4_p  = st->al4_p;
    const uint8_t *al2_p  = st->al2_p;
    const uint32_t * restrict ltbl = g_len_tbl;
    const uint64_t * restrict otbl = g_off_tbl_pb2;
    const uint8_t  * restrict cat_tbl = g_ml_cat;
    static const int8_t kBinDelta[16] = {0, 0, 0, 0, -4, 4, -8, 8, -1, 1, 0, 0, 0, 0, 0, 0};

    if (!pb2_ll4 && !pb2_ml8) {
        const uint8_t *ll_p = st->ll_p[0];
        uint8_t mbin_t[256];
        uint8_t osym_t[256];

        {
            const uint8_t *ml0_p = st->ml_p[0], *ml1_p = st->ml_p[1];
            for (uint32_t i = 0; i < cnt; i++) {
                uint32_t is_z = (ll_p[i] == 0u);
                mbin_t[i] = is_z ? *ml1_p : *ml0_p;
                ml1_p += is_z;
                ml0_p += (1u - is_z);
            }
            st->ml_p[0] = ml0_p; st->ml_p[1] = ml1_p;
        }
        {
            const uint8_t *o0 = st->off_p[0], *o1 = st->off_p[1];
            const uint8_t *o2 = st->off_p[2], *o3 = st->off_p[3];
            for (uint32_t i = 0; i < cnt; i++) {
                uint32_t mc = cat_tbl[mbin_t[i]];
                const uint8_t *pa = (mc & 1u) ? o1 : o0;
                const uint8_t *pb = (mc & 1u) ? o3 : o2;
                osym_t[i] = (mc & 2u) ? *pb : *pa;
                o0 += (mc == 0u); o1 += (mc == 1u);
                o2 += (mc == 2u); o3 += (mc == 3u);
            }
            st->off_p[0] = o0; st->off_p[1] = o1;
            st->off_p[2] = o2; st->off_p[3] = o3;
        }
        size_t rbit = st->rbit, cpos = st->cur_pos;
        for (uint32_t i = 0; i < cnt; i++) {
            uint32_t li = ltbl[ll_p[i]];
            uint32_t mi = ltbl[mbin_t[i]];
            uint8_t  osym = osym_t[i];
            uint64_t oi = otbl[osym];
            uint32_t lex = li & 31u, mex = mi & 31u, orb = (uint32_t)(oi & 31u);
            uint64_t w;
            memcpy(&w, rb_src + (rbit >> 3), 8);
            w >>= (rbit & 7u);
            uint32_t ll    = (li >> 8) + (uint32_t)(w & ((1ULL << lex) - 1ULL)); w >>= lex;
            uint32_t ml    = (mi >> 8) + 2u + (uint32_t)(w & ((1ULL << mex) - 1ULL));
            uint32_t raw_v;
            if (__builtin_expect(lex + mex + orb <= 56u, 1)) {
                w >>= mex;
                raw_v = (uint32_t)(w & ((1ULL << orb) - 1ULL));
            } else {
                size_t rb2 = rbit + lex + mex;
                uint64_t w2 = 0;
                if ((rb2 >> 3) + 8u <= ((st->rb_limit_bits + 7u) >> 3) + 32u) {
                    memcpy(&w2, rb_src + (rb2 >> 3), 8);
                    w2 >>= (rb2 & 7u);
                }
                raw_v = (uint32_t)(w2 & ((1ULL << orb) - 1ULL));
            }
            rbit += (size_t)(lex + mex + orb);

            uint32_t ua     = (uint32_t)((oi >> 5) & 3u);
            uint32_t base_d = (uint32_t)(oi >> 7);
            uint32_t a4     = *al4_p;
            uint32_t a2     = *al2_p;
            uint32_t d_n0   = base_d + raw_v + 1u;
            uint32_t d_n1   = base_d + (raw_v << 4) + a4 + 1u;
            uint32_t d_n2   = base_d + (raw_v << 2) + a2 + 1u;
            uint32_t is_new = (uint32_t)(osym >= PACA_DCACHE_N);
            al4_p += is_new & (uint32_t)(ua == 1u);
            al2_p += is_new & (uint32_t)(ua == 2u);

            cpos += ll;
            tile[i].ll        = ll;
            tile[i].ml        = ml;
            tile[i].dist      = (ua == 1u) ? d_n1 : ((ua == 2u) ? d_n2 : d_n0);
            tile[i].match_pos = (uint32_t)cpos;
            cpos += ml;
        }
        uint32_t rep0 = st->rep0, rep1 = st->rep1, rep2 = st->rep2, rep3 = st->rep3;
        uint32_t bad_delta = 0u;
        for (uint32_t i = 0; i < cnt; i++) {
            uint8_t  osym   = osym_t[i];
            uint32_t d_new  = tile[i].dist;
            uint32_t d01    = (osym & 1u) ? rep1 : rep0;
            uint32_t d23    = (osym & 1u) ? rep3 : rep2;
            uint32_t d_r4   = (osym & 2u) ? d23 : d01;
            int32_t  delta  = kBinDelta[osym & 15u];
            uint32_t is_near = (uint32_t)(osym >= 4u) & (uint32_t)(osym < PACA_DCACHE_N);
            bad_delta |= is_near & (uint32_t)(delta < 0) & (uint32_t)(rep0 <= (uint32_t)(-delta));
            uint32_t d_near = rep0 + (uint32_t)delta;
            uint32_t d_dc   = (osym < 4u) ? d_r4 : d_near;
            uint32_t dist   = (osym < PACA_DCACHE_N) ? d_dc : d_new;
            uint32_t nr1 = (osym == 0u) ? rep1 : rep0;
            uint32_t nr2 = (osym <= 1u) ? rep2 : rep1;
            uint32_t nr3 = (osym <= 2u) ? rep3 : rep2;
            rep0 = dist; rep1 = nr1; rep2 = nr2; rep3 = nr3;
            tile[i].dist = dist;
        }
        st->ll_p[0] = ll_p + cnt;
        st->al4_p = al4_p; st->al2_p = al2_p;
        st->rbit = rbit; st->cur_pos = cpos;
        st->rep0 = rep0; st->rep1 = rep1; st->rep2 = rep2; st->rep3 = rep3;
        return (!bad_delta) && (rbit <= st->rb_limit_bits);
    }

    const uint8_t *ll_p[4]  = {st->ll_p[0], st->ll_p[1], st->ll_p[2], st->ll_p[3]};
    const uint8_t *ml_p[8]  = {st->ml_p[0], st->ml_p[1], st->ml_p[2], st->ml_p[3],
                               st->ml_p[4], st->ml_p[5], st->ml_p[6], st->ml_p[7]};
    const uint8_t *off_p[4] = {st->off_p[0], st->off_p[1], st->off_p[2], st->off_p[3]};
    size_t rbit = st->rbit;
    size_t cpos = st->cur_pos;
    uint32_t rep0 = st->rep0, rep1 = st->rep1, rep2 = st->rep2, rep3 = st->rep3;
    uint32_t bad_delta = 0u;
    const uint32_t ll_mask = pb2_ll4 ? 3u : 0u;
    const uint32_t ml_sh   = pb2_ml8 ? 2u : 0u;
    const uint32_t ml_mask = pb2_ml8 ? 3u : 0u;

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t lctx = (uint32_t)cpos & ll_mask;
        uint8_t lbin = *ll_p[lctx]++;
        uint32_t li  = ltbl[lbin];
        uint32_t lex = li & 31u;

        uint64_t w;
        memcpy(&w, rb_src + (rbit >> 3), 8);
        w >>= (rbit & 7u);
        uint32_t ll = (li >> 8) + (uint32_t)(w & ((1ULL << lex) - 1ULL));
        w >>= lex;
        rbit += lex;

        cpos += ll;
        uint32_t lst  = (ll == 0u) ? 1u : 0u;
        uint32_t mctx = (lst << ml_sh) | ((uint32_t)cpos & ml_mask);
        uint8_t mbin  = *ml_p[mctx]++;
        uint32_t mi   = ltbl[mbin];
        uint32_t mex  = mi & 31u;
        uint32_t ml   = (mi >> 8) + 2u + (uint32_t)(w & ((1ULL << mex) - 1ULL));
        w >>= mex;
        rbit += mex;

        uint32_t mc   = cat_tbl[mbin];
        uint8_t  osym = *off_p[mc]++;
        uint64_t oi   = otbl[osym];
        uint32_t orb  = (uint32_t)(oi & 31u);
        uint32_t raw_v;
        if (__builtin_expect(lex + mex + orb <= 56u, 1)) {
            raw_v = (uint32_t)(w & ((1ULL << orb) - 1ULL));
        } else {
            uint64_t w2 = 0;
            if ((rbit >> 3) + 8u <= ((st->rb_limit_bits + 7u) >> 3) + 32u) {
                memcpy(&w2, rb_src + (rbit >> 3), 8);
                w2 >>= (rbit & 7u);
            }
            raw_v = (uint32_t)(w2 & ((1ULL << orb) - 1ULL));
        }
        rbit += orb;

        /* 100% Branchless ALIGN4/2 + DCache-10 + 4-Rep MTF Update! */
        uint32_t ua     = (uint32_t)((oi >> 5) & 3u);
        uint32_t base_d = (uint32_t)(oi >> 7);
        uint32_t a4     = *al4_p;
        uint32_t a2     = *al2_p;
        uint32_t d_n0   = base_d + raw_v + 1u;
        uint32_t d_n1   = base_d + (raw_v << 4) + a4 + 1u;
        uint32_t d_n2   = base_d + (raw_v << 2) + a2 + 1u;
        uint32_t d_new  = (ua == 1u) ? d_n1 : ((ua == 2u) ? d_n2 : d_n0);
        uint32_t is_new = (uint32_t)(osym >= PACA_DCACHE_N);
        al4_p += is_new & (uint32_t)(ua == 1u);
        al2_p += is_new & (uint32_t)(ua == 2u);

        uint32_t d01    = (osym & 1u) ? rep1 : rep0;
        uint32_t d23    = (osym & 1u) ? rep3 : rep2;
        uint32_t d_r4   = (osym & 2u) ? d23 : d01;
        int32_t  delta  = kBinDelta[osym & 15u];
        uint32_t is_near = (uint32_t)(osym >= 4u) & (uint32_t)(osym < PACA_DCACHE_N);
        bad_delta |= is_near & (uint32_t)(delta < 0) & (uint32_t)(rep0 <= (uint32_t)(-delta));
        uint32_t d_near = rep0 + (uint32_t)delta;
        uint32_t d_dc   = (osym < 4u) ? d_r4 : d_near;
        uint32_t dist   = is_new ? d_new : d_dc;

        uint32_t nr1 = (osym == 0u) ? rep1 : rep0;
        uint32_t nr2 = (osym <= 1u) ? rep2 : rep1;
        uint32_t nr3 = (osym <= 2u) ? rep3 : rep2;
        rep0 = dist; rep1 = nr1; rep2 = nr2; rep3 = nr3;

        tile[i].ll        = ll;
        tile[i].ml        = ml;
        tile[i].dist      = dist;
        tile[i].match_pos = (uint32_t)cpos;
        cpos += ml;
    }

    for (int a = 0; a < 4; a++) { st->ll_p[a] = ll_p[a]; st->off_p[a] = off_p[a]; }
    for (int k = 0; k < 8; k++) st->ml_p[k] = ml_p[k];
    st->al4_p   = al4_p;
    st->al2_p   = al2_p;
    st->rbit    = rbit;
    st->cur_pos = cpos;
    st->rep0 = rep0; st->rep1 = rep1; st->rep2 = rep2; st->rep3 = rep3;
    return (!bad_delta) && (rbit <= st->rb_limit_bits);
}

/* Stage B1: Ultra-Fast NEON Executor with 4-Ahead Software Prefetch (Hides 16 MiB L2/DRAM Misses!) */
PACA_NOINLINE
static bool exec_seq_tile_flat(const lz_dec_seq_t *tile, uint32_t cnt,
                               const uint8_t **io_lit_p, const uint8_t *lit_e, uint8_t *out,
                               size_t *io_pos, size_t hist_avail, size_t raw_len) {
    const uint8_t *lit_p = *io_lit_p;
    size_t pos = *io_pos;
#if PACA_USE_NEON
    const size_t fast_lim = (raw_len > 32u) ? (raw_len - 32u) : 0;
#endif

    for (uint32_t i = 0; i < cnt; i++) {
        /* Branchless software prefetch 8 sequences ahead (ZERO mispredicting branch!) */
        if (i + 8u < cnt) {
            uint32_t pf_d = tile[i + 8u].dist;
            uint32_t pf_p = tile[i + 8u].match_pos;
            ptrdiff_t pf_off = (pf_d <= hist_avail + pf_p && pf_p <= raw_len)
                             ? ((ptrdiff_t)pf_p - (ptrdiff_t)pf_d) : 0;
            paca_prefetch(out + pf_off);
        }

        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t dist = tile[i].dist;

        if (__builtin_expect((size_t)ll + (size_t)ml > raw_len - pos || (size_t)(lit_e - lit_p) < ll, 0)) return false;

#if PACA_USE_NEON
        if (__builtin_expect(pos + ll <= fast_lim, 1)) {
            vst1q_u8(out + pos, vld1q_u8(lit_p));
            if (__builtin_expect(ll > 16u, 0)) {
                wildcopy16(out + pos + 16, lit_p + 16, ll - 16u);
            }
        } else if (ll > 0u) {
            memcpy(out + pos, lit_p, ll);
        }
        lit_p += ll;
        pos += ll;
#else
        if (ll > 0u) { memcpy(out + pos, lit_p, ll); lit_p += ll; pos += ll; }
#endif

        if (__builtin_expect(dist == 0u || dist > hist_avail + pos, 0)) return false;
        uint8_t *dst_m = out + pos;
        const uint8_t *src_m = dst_m - dist;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ml <= fast_lim, 1)) {
            /* Branchless NEON TBL for ALL ml <= 16 (~92% of matches): ZERO dist < 16 mispredict! */
            uint32_t tidx = (dist < 16u) ? dist : 16u;
            uint8x16_t pat = vqtbl1q_u8(vld1q_u8(src_m), vld1q_u8(kRepeatTbl[tidx]));
            vst1q_u8(dst_m, pat);
            if (__builtin_expect(ml > 16u, 0)) {
                if (__builtin_expect(dist >= 16u, 1)) {
                    wildcopy16(dst_m + 16, src_m + 16, ml - 16u);
                } else {
                    uint32_t step = kRepeatStep[dist];
                    uint32_t done = step;
                    do {
                        vst1q_u8(dst_m + done, pat);
                        done += step;
                    } while (done < ml);
                }
            }
        } else
#endif
        {
            if (dist == 1u) memset(dst_m, src_m[0], ml);
            else if (dist >= ml) memcpy(dst_m, src_m, ml);
            else for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        }
        pos += ml;
    }

    *io_lit_p = lit_p;
    *io_pos = pos;
    return true;
}

/* Stage B2: Flat Literals + Post-Match Sub-Literal Delta (1-lane or 4-lane pb2) */
PACA_NOINLINE
static bool exec_seq_tile_post(const lz_dec_seq_t *tile, uint32_t cnt, bool pb2_dlt4,
                               const uint8_t **io_lit_p, const uint8_t *lit_e,
                               const uint8_t *post_p[4], const uint8_t * const post_e[4],
                               uint8_t *out, size_t *io_pos, uint32_t *io_prev_dist,
                               size_t hist_avail, size_t raw_len) {
    const uint8_t *lit_p = *io_lit_p;
    size_t pos = *io_pos;
    uint32_t prev_dist = *io_prev_dist;
#if PACA_USE_NEON
    const size_t fast_lim = (raw_len > 32u) ? (raw_len - 32u) : 0;
#endif

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t dist = tile[i].dist;

        if (__builtin_expect((size_t)ll + (size_t)ml > raw_len - pos, 0)) return false;

        if (prev_dist != 0u && ll > 0u) {
            uint32_t dctx = pb2_dlt4 ? (uint32_t)(pos & 3u) : 0u;
            if (__builtin_expect(post_p[dctx] >= post_e[dctx], 0)) return false;
            out[pos] = (uint8_t)(*post_p[dctx]++ + out[(ptrdiff_t)pos - (ptrdiff_t)prev_dist]);
            pos++;
            ll--;
        }

        if (__builtin_expect((size_t)(lit_e - lit_p) < ll, 0)) return false;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ll <= fast_lim, 1)) {
            vst1q_u8(out + pos, vld1q_u8(lit_p));
            if (__builtin_expect(ll > 16u, 0)) wildcopy16(out + pos + 16, lit_p + 16, ll - 16u);
        } else if (ll > 0u) {
            memcpy(out + pos, lit_p, ll);
        }
#else
        if (ll > 0u) memcpy(out + pos, lit_p, ll);
#endif
        lit_p += ll;
        pos += ll;

        if (__builtin_expect(dist == 0u || dist > hist_avail + pos, 0)) return false;
        uint8_t *dst_m = out + pos;
        const uint8_t *src_m = dst_m - dist;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ml <= fast_lim, 1)) {
            uint32_t tidx = (dist < 16u) ? dist : 16u;
            uint8x16_t pat = vqtbl1q_u8(vld1q_u8(src_m), vld1q_u8(kRepeatTbl[tidx]));
            vst1q_u8(dst_m, pat);
            if (__builtin_expect(ml > 16u, 0)) {
                if (__builtin_expect(dist >= 16u, 1)) {
                    wildcopy16(dst_m + 16, src_m + 16, ml - 16u);
                } else {
                    uint32_t step = kRepeatStep[dist];
                    uint32_t done = step;
                    do { vst1q_u8(dst_m + done, pat); done += step; } while (done < ml);
                }
            }
        } else
#endif
        {
            if (dist == 1u) memset(dst_m, src_m[0], ml);
            else if (dist >= ml) memcpy(dst_m, src_m, ml);
            else for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        }
        pos += ml;
        prev_dist = dist;
    }

    *io_lit_p = lit_p;
    *io_pos = pos;
    *io_prev_dist = prev_dist;
    return true;
}

/* Stage B3: Branchless NEON ALIGN4 Executor (supports 1-lane or 4-lane post_dlt!) */
PACA_NOINLINE
static bool exec_seq_tile_a4(const lz_dec_seq_t *tile, uint32_t cnt,
                             bool use_post, bool pb2_dlt4,
                             const uint8_t *post_p[4], const uint8_t * const post_e[4],
                             uint8_t *lane_ptr[4], uint8_t * const lane_end[4],
                             uint8_t *out, size_t *io_pos, uint32_t *io_prev_dist,
                             size_t hist_avail, size_t raw_len) {
    uint8_t *lp0 = lane_ptr[0], *lp1 = lane_ptr[1], *lp2 = lane_ptr[2], *lp3 = lane_ptr[3];
    size_t pos = *io_pos;
    uint32_t prev_dist = *io_prev_dist;
#if PACA_USE_NEON
    const size_t fast_lim = (raw_len > 32u) ? (raw_len - 32u) : 0;
#endif

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t dist = tile[i].dist;

        if (__builtin_expect((size_t)ll + (size_t)ml > raw_len - pos, 0)) return false;

        if (use_post && prev_dist != 0u && ll > 0u) {
            uint32_t dctx = pb2_dlt4 ? (uint32_t)(pos & 3u) : 0u;
            if (__builtin_expect(post_p[dctx] >= post_e[dctx], 0)) return false;
            out[pos] = (uint8_t)(*post_p[dctx]++ + out[(ptrdiff_t)pos - (ptrdiff_t)prev_dist]);
            pos++;
            ll--;
        }

#if PACA_USE_NEON
        if (__builtin_expect(ll <= 16u && pos <= fast_lim, 1)) {
            uint32_t w0, w1, w2, w3;
            memcpy(&w0, lp0, 4); memcpy(&w1, lp1, 4);
            memcpy(&w2, lp2, 4); memcpy(&w3, lp3, 4);
            uint8x8_t a0 = vreinterpret_u8_u32(vdup_n_u32(w0));
            uint8x8_t a1 = vreinterpret_u8_u32(vdup_n_u32(w1));
            uint8x8_t a2 = vreinterpret_u8_u32(vdup_n_u32(w2));
            uint8x8_t a3 = vreinterpret_u8_u32(vdup_n_u32(w3));
            uint16x4_t z01 = vreinterpret_u16_u8(vzip1_u8(a0, a1));
            uint16x4_t z23 = vreinterpret_u16_u8(vzip1_u8(a2, a3));
            uint8x16_t z0123 = vreinterpretq_u8_u16(
                vzip1q_u16(vcombine_u16(z01, z01), vcombine_u16(z23, z23)));
            uint32_t a = (uint32_t)(pos & 3u);
            vst1q_u8(out + pos, vqtbl1q_u8(z0123, vld1q_u8(kAlign4Perm[a])));
            lp0 += (ll + 3u - ((0u - a) & 3u)) >> 2;
            lp1 += (ll + 3u - ((1u - a) & 3u)) >> 2;
            lp2 += (ll + 3u - ((2u - a) & 3u)) >> 2;
            lp3 += (ll + 3u - ((3u - a) & 3u)) >> 2;
            pos += ll;
        } else if (ll > 0u)
#else
        if (ll > 0u)
#endif
        {
            lane_ptr[0] = lp0; lane_ptr[1] = lp1; lane_ptr[2] = lp2; lane_ptr[3] = lp3;
            if (!copy_align4_lits(out, &pos, ll, lane_ptr, lane_end)) return false;
            lp0 = lane_ptr[0]; lp1 = lane_ptr[1]; lp2 = lane_ptr[2]; lp3 = lane_ptr[3];
        }

        if (__builtin_expect(dist == 0u || dist > hist_avail + pos, 0)) return false;
        uint8_t *dst_m = out + pos;
        const uint8_t *src_m = dst_m - dist;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ml <= fast_lim, 1)) {
            uint32_t tidx = (dist < 16u) ? dist : 16u;
            uint8x16_t pat = vqtbl1q_u8(vld1q_u8(src_m), vld1q_u8(kRepeatTbl[tidx]));
            vst1q_u8(dst_m, pat);
            if (__builtin_expect(ml > 16u, 0)) {
                if (__builtin_expect(dist >= 16u, 1)) {
                    wildcopy16(dst_m + 16, src_m + 16, ml - 16u);
                } else {
                    uint32_t step = kRepeatStep[dist];
                    uint32_t done = step;
                    do { vst1q_u8(dst_m + done, pat); done += step; } while (done < ml);
                }
            }
        } else
#endif
        {
            if (dist == 1u) memset(dst_m, src_m[0], ml);
            else if (dist >= ml) memcpy(dst_m, src_m, ml);
            else for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        }
        pos += ml;
        prev_dist = dist;
    }

    if (__builtin_expect(lp0 > lane_end[0] || lp1 > lane_end[1] ||
                         lp2 > lane_end[2] || lp3 > lane_end[3], 0)) {
        return false;
    }
    lane_ptr[0] = lp0; lane_ptr[1] = lp1; lane_ptr[2] = lp2; lane_ptr[3] = lp3;
    *io_pos = pos;
    *io_prev_dist = prev_dist;
    return true;
}

size_t paca_lz_decompress_block_v2(const uint8_t *src, size_t src_len,
                                   uint8_t blk_hdr,
                                   paca_lz_reuse_t *reuse,
                                   uint8_t *out, size_t hist_avail, size_t raw_len) {
    if (src_len < 8u) return PACA_ERROR;
    size_t spos = 0;

    uint8_t lz_flags = src[spos++];
    if ((lz_flags & ~0x7Fu) != 0u) return PACA_ERROR;
    uint8_t lit_mode  = lz_flags & 3u;
    bool use_post_dlt = (blk_hdr & PACA_BLK_FLAG_POST_DLT) != 0u;
    bool is_pb2       = (lz_flags & PACA_LZ_FLAG_PB2) != 0u;
    bool pb2_ll4      = (lz_flags & PACA_LZ_FLAG_PB2_LL4) != 0u;
    bool pb2_ml8      = (lz_flags & PACA_LZ_FLAG_PB2_ML8) != 0u;
    bool pb2_dlt4     = (lz_flags & PACA_LZ_FLAG_PB2_DLT4) != 0u;
    if (!is_pb2 && (pb2_ll4 || pb2_ml8 || pb2_dlt4)) return PACA_ERROR;
    if (!use_post_dlt && pb2_dlt4) return PACA_ERROR;

    #define READ_V(OUT) do { \
        uint64_t _v = 0; \
        size_t _r = paca_uvarint_read(src + spos, src_len - spos, &_v); \
        if (!_r) return PACA_ERROR; \
        spos += _r; \
        (OUT) = _v; \
    } while (0)

    uint64_t v_nseq, v_tail;
    READ_V(v_nseq);
    READ_V(v_tail);
    if (v_nseq > raw_len / 2u + 1u || v_tail > raw_len) return PACA_ERROR;
    uint32_t nseq = (uint32_t)v_nseq;
    uint32_t tail_ll = (uint32_t)v_tail;

    uint32_t n_ll[4] = {0};
    if (pb2_ll4) {
        uint64_t s0, s1, s2;
        READ_V(s0); READ_V(s1); READ_V(s2);
        if (s0 + s1 + s2 > nseq) return PACA_ERROR;
        n_ll[0] = (uint32_t)s0; n_ll[1] = (uint32_t)s1; n_ll[2] = (uint32_t)s2;
        n_ll[3] = nseq - (uint32_t)(s0 + s1 + s2);
    } else {
        n_ll[0] = nseq;
    }

    uint32_t n_ml[8] = {0};
    if (pb2_ml8) {
        uint64_t sum = 0;
        for (int k = 0; k < 7; k++) {
            uint64_t v; READ_V(v);
            if (sum + v > nseq) return PACA_ERROR;
            n_ml[k] = (uint32_t)v;
            sum += v;
        }
        n_ml[7] = nseq - (uint32_t)sum;
    } else {
        uint64_t v1; READ_V(v1);
        if (v1 > nseq) return PACA_ERROR;
        n_ml[1] = (uint32_t)v1;
        n_ml[0] = nseq - (uint32_t)v1;
    }

    uint32_t n_off[4] = {0};
    {
        uint64_t s0, s1, s2;
        READ_V(s0); READ_V(s1); READ_V(s2);
        if (s0 + s1 + s2 > nseq) return PACA_ERROR;
        n_off[0] = (uint32_t)s0; n_off[1] = (uint32_t)s1; n_off[2] = (uint32_t)s2;
        n_off[3] = nseq - (uint32_t)(s0 + s1 + s2);
    }

    uint32_t n_al4 = 0, n_al2 = 0;
    if (is_pb2) {
        uint64_t va4, va2; READ_V(va4); READ_V(va2);
        if (va4 > nseq || va2 > nseq || va4 + va2 > nseq) return PACA_ERROR;
        n_al4 = (uint32_t)va4; n_al2 = (uint32_t)va2;
    }

    uint32_t n_post[4] = {0};
    uint64_t tot_post = 0;
    if (use_post_dlt) {
        int nd = pb2_dlt4 ? 4 : 1;
        for (int a = 0; a < nd; a++) {
            uint64_t vp; READ_V(vp);
            if (tot_post + vp > (uint64_t)nseq + 1u || tot_post + vp > raw_len) return PACA_ERROR;
            n_post[a] = (uint32_t)vp;
            tot_post += vp;
        }
    }

    uint64_t v_rb; READ_V(v_rb);
    if (v_rb > src_len) return PACA_ERROR;
    uint32_t raw_bits_bytes = (uint32_t)v_rb;

    uint32_t n_lits = 0;
    uint32_t lane_len[4] = {0};
    if (lit_mode == PACA_LIT_ALIGN4) {
        uint64_t sum4 = 0;
        for (int a = 0; a < 4; a++) {
            uint64_t l64; READ_V(l64);
            if (l64 > raw_len || sum4 + l64 > raw_len) return PACA_ERROR;
            lane_len[a] = (uint32_t)l64;
            sum4 += l64;
        }
        n_lits = (uint32_t)sum4;
    } else {
        uint64_t nl64; READ_V(nl64);
        if (nl64 > raw_len) return PACA_ERROR;
        n_lits = (uint32_t)nl64;
    }
    #undef READ_V

    if ((uint64_t)n_lits + tot_post > (uint64_t)raw_len) return PACA_ERROR;

    /* Single contiguous L1D-conflict-free scratch layout */
    size_t seq_slot  = ((nseq + 320u) & ~(size_t)63u) + 320u;
    size_t lit_space = (lit_mode == PACA_LIT_ALIGN4) ? (n_lits + 4u * 1280u + 256u) : (n_lits + 320u);
    size_t off = 0;
    size_t off_lit = off; off = ((off + lit_space) & ~(size_t)63u) + 320u;
    size_t off_post[4];
    int nd = (use_post_dlt && pb2_dlt4) ? 4 : 1;
    for (int a = 0; a < 4; a++) { off_post[a] = off; if (a < nd) off += ((n_post[a] + 320u) & ~(size_t)63u) + 320u; }
    size_t off_ll[4];
    int nll_s = pb2_ll4 ? 4 : 1;
    for (int a = 0; a < 4; a++) { off_ll[a] = off; if (a < nll_s) off += ((n_ll[a] + 320u) & ~(size_t)63u) + 320u; }
    size_t off_ml[8];
    int nml_s = pb2_ml8 ? 8 : 2;
    for (int k = 0; k < 8; k++) { off_ml[k] = off; if (k < nml_s) off += ((n_ml[k] + 320u) & ~(size_t)63u) + 320u; }
    size_t off_o[4];
    for (int mc = 0; mc < 4; mc++) { off_o[mc] = off; off += ((n_off[mc] + 320u) & ~(size_t)63u) + 320u; }
    size_t off_al4 = off; if (is_pb2) off += ((n_al4 + 320u) & ~(size_t)63u) + 320u;
    size_t off_al2 = off; if (is_pb2) off += ((n_al2 + 320u) & ~(size_t)63u) + 320u;
    size_t off_rb  = off; off += raw_bits_bytes + 64u;
    (void)seq_slot;

    uint8_t *scratch = get_dec_scratch(off);
    if (!scratch) return PACA_ERROR;

    uint8_t *lit_buf = scratch + off_lit;
    uint8_t *lane_ptr[4] = {NULL}, *lane_end[4] = {NULL};

    /* 1. Decode literals */
    if (lit_mode == PACA_LIT_O0) {
        size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 256,
                                              reuse ? &reuse->lit_o0 : NULL, lit_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
    } else if (lit_mode == PACA_LIT_O1_CLUST) {
        size_t c = paca_tans_decode_o1_cached(src + spos, src_len - spos,
                                              reuse ? &reuse->lit_o1 : NULL, lit_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
    } else if (lit_mode == PACA_LIT_O15_CLUST) {
        size_t c = paca_tans_decode_o15_cached(src + spos, src_len - spos,
                                               reuse ? &reuse->lit_o15 : NULL, lit_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
    } else {
        uint8_t *lp = lit_buf;
        for (int a = 0; a < 4; a++) {
            if (spos >= src_len) return PACA_ERROR;
            uint8_t sub_mode = src[spos++];
            size_t c;
            if (sub_mode == 0u)      c = paca_tans_decode_o0(src + spos, src_len - spos, 256, lp, lane_len[a]);
            else if (sub_mode == 1u) c = paca_tans_decode_o1_clust(src + spos, src_len - spos, lp, lane_len[a]);
            else return PACA_ERROR;
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
            lane_ptr[a] = lp;
            lane_end[a] = lp + lane_len[a];
            lp += ((lane_len[a] + 1088u) & ~(size_t)63u) + 64u;
        }
    }

    /* 2. Decode LIT_POST */
    const uint8_t *post_p[4] = {NULL}, *post_e[4] = {NULL};
    if (use_post_dlt) {
        for (int a = 0; a < nd; a++) {
            uint8_t *pb = scratch + off_post[a];
            size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 256,
                                                  reuse ? &reuse->lit_post[a] : NULL, pb, n_post[a]);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
            post_p[a] = pb;
            post_e[a] = pb + n_post[a];
        }
    }

    /* 3. Decode sequence streams */
    uint8_t *ll_buf[4]  = {NULL}, *ml_buf[8] = {NULL}, *off_buf[4] = {NULL};
    uint8_t *al4_buf = scratch + off_al4;
    uint8_t *al2_buf = scratch + off_al2;
    uint8_t *rb_pad  = scratch + off_rb;

    if (nseq > 0u) {
        for (int a = 0; a < nll_s; a++) {
            ll_buf[a] = scratch + off_ll[a];
            size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_LEN_BINS,
                                                  reuse ? &reuse->ll[a] : NULL, ll_buf[a], n_ll[a]);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
        }
        for (int k = 0; k < nml_s; k++) {
            ml_buf[k] = scratch + off_ml[k];
            size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_LEN_BINS,
                                                  reuse ? &reuse->ml[k] : NULL, ml_buf[k], n_ml[k]);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
        }
        for (int mc = 0; mc < 4; mc++) {
            off_buf[mc] = scratch + off_o[mc];
            size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_OFF_BINS,
                                                  reuse ? &reuse->off[mc] : NULL, off_buf[mc], n_off[mc]);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
        }
        if (is_pb2) {
            size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_ALIGN4_BINS,
                                                  reuse ? &reuse->align4 : NULL, al4_buf, n_al4);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
            c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_ALIGN2_BINS,
                                           reuse ? &reuse->align2 : NULL, al2_buf, n_al2);
            if (c == PACA_ERROR) return PACA_ERROR;
            spos += c;
        }
        if (spos + raw_bits_bytes != src_len) return PACA_ERROR;
        memcpy(rb_pad, src + spos, raw_bits_bytes);
        memset(rb_pad + raw_bits_bytes, 0, 32);
    } else {
        if (raw_bits_bytes != 0u || spos != src_len) return PACA_ERROR;
        memset(rb_pad, 0, 16);
    }

    init_lz_dec_tables();

    const uint8_t *lit_p = lit_buf;
    const uint8_t *lit_e = lit_buf + n_lits;
    const uint8_t *ll_e[4] = {NULL}, *ml_e[8] = {NULL}, *off_e[4] = {NULL};
    lz_seq_dec_state_t dst_st;
    memset(&dst_st, 0, sizeof(dst_st));
    for (int a = 0; a < nll_s; a++) { dst_st.ll_p[a] = ll_buf[a]; ll_e[a] = ll_buf[a] + n_ll[a]; }
    for (int k = 0; k < nml_s; k++) { dst_st.ml_p[k] = ml_buf[k]; ml_e[k] = ml_buf[k] + n_ml[k]; }
    for (int mc = 0; mc < 4; mc++)  { dst_st.off_p[mc] = off_buf[mc]; off_e[mc] = off_buf[mc] + n_off[mc]; }
    dst_st.al4_p = al4_buf;
    dst_st.al2_p = al2_buf;
    const uint8_t *al4_e = al4_buf + n_al4;
    const uint8_t *al2_e = al2_buf + n_al2;
    dst_st.rb_src = rb_pad;
    dst_st.rbit = 0;
    dst_st.rb_limit_bits = (size_t)raw_bits_bytes * 8u;
    dst_st.rep0 = 1u; dst_st.rep1 = 4u; dst_st.rep2 = 8u; dst_st.rep3 = 16u;
    dst_st.cur_pos = 0;

    size_t pos = 0;
    uint32_t prev_dist = 0;
    lz_dec_seq_t tile[256];

    for (uint32_t s = 0; s < nseq; ) {
        uint32_t cnt = nseq - s;
        if (cnt > 256u) cnt = 256u;

        bool dec_ok = is_pb2
            ? decode_seq_tile_pb2(&dst_st, tile, cnt, pb2_ll4, pb2_ml8)
            : decode_seq_tile_txt(&dst_st, tile, cnt);
        if (!dec_ok) return PACA_ERROR;

        for (int a = 0; a < nll_s; a++) if (dst_st.ll_p[a] > ll_e[a]) return PACA_ERROR;
        for (int k = 0; k < nml_s; k++) if (dst_st.ml_p[k] > ml_e[k]) return PACA_ERROR;
        for (int mc = 0; mc < 4; mc++)  if (dst_st.off_p[mc] > off_e[mc]) return PACA_ERROR;
        if (is_pb2 && (dst_st.al4_p > al4_e || dst_st.al2_p > al2_e)) return PACA_ERROR;

        if (lit_mode == PACA_LIT_ALIGN4) {
            if (!exec_seq_tile_a4(tile, cnt, use_post_dlt, pb2_dlt4, post_p, post_e,
                                  lane_ptr, lane_end, out, &pos, &prev_dist, hist_avail, raw_len)) {
                return PACA_ERROR;
            }
        } else if (use_post_dlt) {
            if (!exec_seq_tile_post(tile, cnt, pb2_dlt4, &lit_p, lit_e, post_p, post_e,
                                    out, &pos, &prev_dist, hist_avail, raw_len)) {
                return PACA_ERROR;
            }
        } else {
            if (!exec_seq_tile_flat(tile, cnt, &lit_p, lit_e, out, &pos, hist_avail, raw_len)) {
                return PACA_ERROR;
            }
        }
        s += cnt;
    }

    if (tail_ll > 0u) {
        if (tail_ll > raw_len - pos) return PACA_ERROR;
        uint32_t ll = tail_ll;
        if (use_post_dlt && nseq > 0u) {
            uint32_t dctx = pb2_dlt4 ? (uint32_t)(pos & 3u) : 0u;
            if (post_p[dctx] >= post_e[dctx] || dst_st.rep0 == 0u || dst_st.rep0 > hist_avail + pos) {
                return PACA_ERROR;
            }
            out[pos] = (uint8_t)(*post_p[dctx]++ + out[(ptrdiff_t)pos - (ptrdiff_t)dst_st.rep0]);
            pos++;
            ll--;
        }
        if (ll > 0u) {
            if (lit_mode != PACA_LIT_ALIGN4) {
                if ((size_t)(lit_e - lit_p) < ll) return PACA_ERROR;
                memcpy(out + pos, lit_p, ll);
                lit_p += ll;
                pos += ll;
            } else {
                if (!copy_align4_lits(out, &pos, ll, lane_ptr, lane_end)) return PACA_ERROR;
            }
        }
    }

    /* Strict canonical end-of-stream verification */
    if (pos != raw_len) return PACA_ERROR;
    if (((dst_st.rbit + 7u) >> 3) != raw_bits_bytes) return PACA_ERROR;
    if ((dst_st.rbit & 7u) != 0u && (rb_pad[dst_st.rbit >> 3] >> (dst_st.rbit & 7u)) != 0u) return PACA_ERROR;
    for (int a = 0; a < nll_s; a++) if (dst_st.ll_p[a] != ll_e[a]) return PACA_ERROR;
    for (int k = 0; k < nml_s; k++) if (dst_st.ml_p[k] != ml_e[k]) return PACA_ERROR;
    for (int mc = 0; mc < 4; mc++)  if (dst_st.off_p[mc] != off_e[mc]) return PACA_ERROR;
    if (is_pb2 && (dst_st.al4_p != al4_e || dst_st.al2_p != al2_e)) return PACA_ERROR;
    if (use_post_dlt) {
        for (int a = 0; a < nd; a++) if (post_p[a] != post_e[a]) return PACA_ERROR;
    }
    if (lit_mode != PACA_LIT_ALIGN4) {
        if (lit_p != lit_e) return PACA_ERROR;
    } else {
        for (int a = 0; a < 4; a++) if (lane_ptr[a] != lane_end[a]) return PACA_ERROR;
    }
    return 0;
}

size_t paca_lz_decompress_block(const uint8_t *src, size_t src_len,
                                uint8_t blk_hdr,
                                uint8_t *out, size_t hist_avail, size_t raw_len) {
    return paca_lz_decompress_block_v2(src, src_len, blk_hdr, NULL, out, hist_avail, raw_len);
}

/* ============================================================================
 * Generalized Gram512/1024/2048 uint16_t Token LZ Compress & Decompress
 * ============================================================================ */

static inline void lz_copy_gj_meta(paca_tans_gram_cache_t *d, const paca_tans_gram_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->n_alpha = s->n_alpha;
        d->n_banks = s->n_banks;
        d->kb      = s->kb;
        d->kp      = s->kp;
        memcpy(d->blut, s->blut, 256u);
        memcpy(d->plut, s->plut, (size_t)s->n_banks * 256u);
        memcpy(d->freqs_bk, s->freqs_bk, s->kb * sizeof(uint16_t[8]));
        memcpy(d->freqs_lo, s->freqs_lo, s->kp * sizeof(uint16_t[256]));
    }
}

size_t paca_lz_compress_gram512(paca_mf_u16_ctx_t *mf16,
                                const uint16_t *win_base, size_t hist_len, size_t tok_len,
                                uint32_t n_alpha, const uint8_t *tok_last_byte,
                                int level, const uint8_t *trans_hdr, size_t trans_hdr_len,
                                paca_lz_reuse_t *reuse,
                                uint8_t *dst, size_t dst_cap) {
    if (tok_len == 0 || !mf16 || !tok_last_byte || n_alpha <= 256u || n_alpha > PACA_GRAM_MAX_TOK ||
        !ensure_lz_enc_scr(tok_len)) {
        return PACA_ERROR;
    }
    const uint32_t n_banks = (n_alpha + 255u) >> 8;
    const uint16_t *data = win_base + hist_len;

    paca_mf_seq_t *seqs = g_enc.seqs;
    uint32_t tail_ll = 0;
    size_t nseq = paca_mf_parse_block_u16(mf16, win_base, hist_len, tok_len, n_alpha, level, seqs, &tail_ll);

    paca_bitwriter_t bw;
    paca_bw_init(&bw, g_enc.rb_buf, g_enc.rb_cap);

    uint32_t n_lits = 0, n_bk[8] = {0}, n_ml0 = 0, n_ml1 = 0;
    uint32_t n_off[4] = {0};
    size_t pos = 0;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll;
        uint32_t ev = 0; int ex = 0;
        g_enc.ll_s[0][s] = paca_len_to_bin(ll, &ev, &ex);
        if (ex > 0) paca_bw_put(&bw, ev, ex);

        for (uint32_t k = 0; k < ll; k++) {
            uint16_t prev_t = (pos > 0u) ? data[pos - 1u] : 0u;
            uint16_t tk = data[pos++];
            uint32_t bk = tk >> 8;
            g_enc.g_prev_lb[n_lits] = tok_last_byte[prev_t];
            g_enc.g_u16[n_lits]     = tk;
            g_enc.g_hi[n_lits++]    = (uint8_t)bk;
            g_enc.g_bank[bk][n_bk[bk]++] = (uint8_t)(tk & 255u);
        }

        uint32_t ml = seqs[s].ml;
        uint8_t mbin = paca_len_to_bin(ml - 2u, &ev, &ex);
        if (ll == 0u) g_enc.ml_s[1][n_ml1++] = mbin;
        else          g_enc.ml_s[0][n_ml0++] = mbin;
        if (ex > 0) paca_bw_put(&bw, ev, ex);

        uint8_t osym;
        if (seqs[s].rep_idx >= 0) {
            osym = (uint8_t)seqs[s].rep_idx;
        } else {
            uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
            uint8_t slot = paca_dist_to_slot_v2(seqs[s].dist, false, &rv, &rb, &ua, &asym);
            osym = (uint8_t)(PACA_DCACHE_N + slot);
            if (rb > 0) paca_bw_put(&bw, rv, rb);
        }
        int mc = paca_ml_to_cat(ml);
        g_enc.off_s[mc][n_off[mc]++] = osym;
        pos += ml;
    }

    for (uint32_t k = 0; k < tail_ll; k++) {
        uint16_t prev_t = (pos > 0u) ? data[pos - 1u] : 0u;
        uint16_t tk = data[pos++];
        uint32_t bk = tk >> 8;
        g_enc.g_prev_lb[n_lits] = tok_last_byte[prev_t];
        g_enc.g_u16[n_lits]     = tk;
        g_enc.g_hi[n_lits++]    = (uint8_t)bk;
        g_enc.g_bank[bk][n_bk[bk]++] = (uint8_t)(tk & 255u);
    }

    size_t raw_bits_bytes = paca_bw_finish(&bw);
    if (bw.overflow) return PACA_ERROR;

    /* Compete Literal Coding Modes into g_enc.lit_best / g_enc.lit_try:
     *   - Mode A (gflags = 0x80): Joint Prev-Token 8-Way Striped Static 9-Bit tANS (<=128 KiB L1D, Reuse!)
     *   - Mode B (gflags = 0x40): Multi-Bank Split O0 (n_banks streams, fast at -6 & tiny blocks!)
     *   - Mode C (gflags = 0..15, n_banks==2): Dual-Stream O0/O1 (fast JIT O1 for Gram512!) */
    uint8_t *lit_best = g_enc.lit_best;
    uint8_t *lit_try  = g_enc.lit_try;
    size_t   lit_cap  = g_enc.lit_cap;
    size_t   best_lit_sz = PACA_ERROR;
    uint8_t  best_gflags = 0x40u;

    /* Snapshot caches so losing candidates never mutate reuse! */
    paca_tans_o0_cache_t snap_hi, snap_bk[8];
    paca_tans_o1_cache_t snap_o1[2];
    if (reuse) {
        lz_copy_o0_meta(&snap_hi, &reuse->gram_hi);
        for (uint32_t b = 0; b < n_banks; b++) lz_copy_o0_meta(&snap_bk[b], &reuse->gram_bank_o0[b]);
        if (n_banks == 2u) {
            lz_copy_o1_meta(&snap_o1[0], &reuse->gram_bank_o1[0]);
            lz_copy_o1_meta(&snap_o1[1], &reuse->gram_bank_o1[1]);
        }
    }

    paca_tans_o0_cache_t win_hi, win_bk[8];
    paca_tans_o1_cache_t win_b_o1[2];
    bool win_is_joint = false;
    bool win_is_dual2 = false;

    /* 1. Try Inline Prev-SYM (last_byte) Reuse FIRST at -9 (0 table bytes!) */
    if (level >= 9 && n_lits >= 128u && reuse && reuse->gram_joint.valid && reuse->gram_joint.n_alpha == n_alpha) {
        lz_copy_gj_meta(g_enc.tmp_gj, &reuse->gram_joint);
        size_t sz_j = paca_tans_encode_gram_psym(g_enc.g_u16, g_enc.g_prev_lb, n_lits, n_alpha,
                                                 g_enc.tmp_gj, true, lit_try, lit_cap);
        if (sz_j != PACA_ERROR) {
            best_lit_sz = sz_j;
            best_gflags = 0x80u;
            win_is_joint = true;
            lz_copy_gj_meta(g_enc.win_gj, g_enc.tmp_gj);
            uint8_t *sw = lit_best; lit_best = lit_try; lit_try = sw;
        }
    }

    /* 2. Encode Multi-Bank Split O0 (or 2-Bank Dual-Stream O0/O1) */
    bool need_split = (best_lit_sz == PACA_ERROR) || (level >= 9 && n_lits < 4096u);
    if (need_split) {
        if (n_banks == 2u) {
            paca_tans_o0_cache_t c_hi, c_b0, c_b1;
            paca_tans_o1_cache_t c_o10, c_o11;
            if (reuse) {
                lz_copy_o0_meta(&c_hi, &snap_hi);
                lz_copy_o0_meta(&c_b0, &snap_bk[0]);
                lz_copy_o0_meta(&c_b1, &snap_bk[1]);
                lz_copy_o1_meta(&c_o10, &snap_o1[0]);
                lz_copy_o1_meta(&c_o11, &snap_o1[1]);
            }
            size_t lp = 0;
            size_t w = paca_uvarint_write(lit_try + lp, lit_cap - lp, n_bk[1]);
            bool ok2 = (w > 0);
            if (ok2) lp += w;
            if (ok2) {
                size_t s = paca_tans_encode_o0_cached(g_enc.g_hi, n_lits, 2u, 9,
                                                      reuse ? &c_hi : NULL, lit_try + lp, lit_cap - lp);
                if (s == PACA_ERROR) ok2 = false; else lp += s;
            }
            uint8_t m0 = 0, m1 = 0;
            if (ok2) {
                /* Use O0 or O1 for bank 0 & bank 1 */
                size_t s0 = paca_tans_encode_o0_cached(g_enc.g_bank[0], n_bk[0], 256u, 10,
                                                       reuse ? &c_b0 : NULL, lit_try + lp, lit_cap - lp);
                if (s0 == PACA_ERROR) ok2 = false; else lp += s0;
            }
            if (ok2) {
                size_t s1 = paca_tans_encode_o0_cached(g_enc.g_bank[1], n_bk[1], 256u, 10,
                                                       reuse ? &c_b1 : NULL, lit_try + lp, lit_cap - lp);
                if (s1 == PACA_ERROR) ok2 = false; else lp += s1;
            }
            if (ok2 && lp < best_lit_sz) {
                best_lit_sz = lp;
                best_gflags = (uint8_t)((m0 & 3u) | ((m1 & 3u) << 2));
                win_is_joint = false;
                win_is_dual2 = true;
                if (reuse) {
                    lz_copy_o0_meta(&win_hi, &c_hi);
                    lz_copy_o0_meta(&win_bk[0], &c_b0);
                    lz_copy_o0_meta(&win_bk[1], &c_b1);
                    lz_copy_o1_meta(&win_b_o1[0], &c_o10);
                    lz_copy_o1_meta(&win_b_o1[1], &c_o11);
                }
                uint8_t *sw = lit_best; lit_best = lit_try; lit_try = sw;
            }
        } else {
            paca_tans_o0_cache_t c_hi, c_bk[8];
            if (reuse) {
                lz_copy_o0_meta(&c_hi, &snap_hi);
                for (uint32_t b = 0; b < n_banks; b++) lz_copy_o0_meta(&c_bk[b], &snap_bk[b]);
            }
            size_t lp = 0;
            bool okm = true;
            for (uint32_t b = 0; b + 1u < n_banks && okm; b++) {
                size_t w = paca_uvarint_write(lit_try + lp, lit_cap - lp, n_bk[b]);
                if (!w) okm = false; else lp += w;
            }
            if (okm) {
                size_t s = paca_tans_encode_o0_cached(g_enc.g_hi, n_lits, n_banks, 9,
                                                      reuse ? &c_hi : NULL, lit_try + lp, lit_cap - lp);
                if (s == PACA_ERROR) okm = false; else lp += s;
            }
            for (uint32_t b = 0; b < n_banks && okm; b++) {
                size_t s = paca_tans_encode_o0_cached(g_enc.g_bank[b], n_bk[b], 256u, 10,
                                                      reuse ? &c_bk[b] : NULL, lit_try + lp, lit_cap - lp);
                if (s == PACA_ERROR) okm = false; else lp += s;
            }
            if (okm && lp < best_lit_sz) {
                best_lit_sz = lp;
                best_gflags = 0x40u;
                win_is_joint = false;
                win_is_dual2 = false;
                if (reuse) {
                    lz_copy_o0_meta(&win_hi, &c_hi);
                    for (uint32_t b = 0; b < n_banks; b++) lz_copy_o0_meta(&win_bk[b], &c_bk[b]);
                }
                uint8_t *sw = lit_best; lit_best = lit_try; lit_try = sw;
            }
        }
    }

    /* 3. Train fresh Inline Prev-SYM (last_byte) Joint L1D tANS at -9 (crushes enwik8/webster/dickens!) */
    if (level >= 9 && !win_is_joint && n_lits >= 4096u) {
        g_enc.tmp_gj->valid = false;
        size_t sz_j = paca_tans_encode_gram_psym(g_enc.g_u16, g_enc.g_prev_lb, n_lits, n_alpha,
                                                 g_enc.tmp_gj, false, lit_try, lit_cap);
        if (sz_j != PACA_ERROR && sz_j < best_lit_sz) {
            best_lit_sz = sz_j;
            best_gflags = 0x80u;
            win_is_joint = true;
            lz_copy_gj_meta(g_enc.win_gj, g_enc.tmp_gj);
            uint8_t *sw = lit_best; lit_best = lit_try; lit_try = sw;
        }
    }

    if (best_lit_sz == PACA_ERROR) return PACA_ERROR;

    /* Commit ONLY winning literal mode's cache update */
    if (reuse) {
        if (win_is_joint) {
            lz_copy_gj_meta(&reuse->gram_joint, g_enc.win_gj);
        } else {
            lz_copy_o0_meta(&reuse->gram_hi, &win_hi);
            for (uint32_t b = 0; b < n_banks; b++) lz_copy_o0_meta(&reuse->gram_bank_o0[b], &win_bk[b]);
            if (win_is_dual2) {
                lz_copy_o1_meta(&reuse->gram_bank_o1[0], &win_b_o1[0]);
                lz_copy_o1_meta(&reuse->gram_bank_o1[1], &win_b_o1[1]);
            }
        }
    }

    size_t out_pos = 0;
    if (1u + trans_hdr_len + 128u + best_lit_sz > dst_cap) return PACA_ERROR;

    uint8_t blk_hdr = (uint8_t)(PACA_BLK_LZ | (PACA_TRANS_GRAM512 << 3) |
                                (hist_len > 0 ? PACA_BLK_FLAG_HISTORY : 0u));
    dst[out_pos++] = blk_hdr;
    if (trans_hdr_len > 0) {
        memcpy(dst + out_pos, trans_hdr, trans_hdr_len);
        out_pos += trans_hdr_len;
    }
    dst[out_pos++] = best_gflags;

    uint64_t hv[8] = {nseq, tail_ll, n_ml1, n_off[0], n_off[1], n_off[2], raw_bits_bytes, n_lits};
    for (int k = 0; k < 8; k++) {
        size_t w = paca_uvarint_write(dst + out_pos, dst_cap - out_pos, hv[k]);
        if (!w) return PACA_ERROR;
        out_pos += w;
    }

    if (out_pos + best_lit_sz > dst_cap) return PACA_ERROR;
    memcpy(dst + out_pos, lit_best, best_lit_sz);
    out_pos += best_lit_sz;

    /* 4. Sequence streams */
    if (nseq > 0u) {
        size_t sz;
        sz = paca_tans_encode_o0_cached(g_enc.ll_s[0], nseq, PACA_LEN_BINS, (nseq >= 16384u) ? 10 : 9,
                                        reuse ? &reuse->ll[0] : NULL, dst + out_pos, dst_cap - out_pos);
        if (sz == PACA_ERROR) return PACA_ERROR; out_pos += sz;

        sz = paca_tans_encode_o0_cached(g_enc.ml_s[0], n_ml0, PACA_LEN_BINS, 9,
                                        reuse ? &reuse->ml[0] : NULL, dst + out_pos, dst_cap - out_pos);
        if (sz == PACA_ERROR) return PACA_ERROR; out_pos += sz;

        sz = paca_tans_encode_o0_cached(g_enc.ml_s[1], n_ml1, PACA_LEN_BINS, 9,
                                        reuse ? &reuse->ml[1] : NULL, dst + out_pos, dst_cap - out_pos);
        if (sz == PACA_ERROR) return PACA_ERROR; out_pos += sz;

        for (int mc = 0; mc < 4; mc++) {
            sz = paca_tans_encode_o0_cached(g_enc.off_s[mc], n_off[mc], PACA_OFF_BINS,
                                            (n_off[mc] >= 16384u) ? 10 : 9,
                                            reuse ? &reuse->off[mc] : NULL, dst + out_pos, dst_cap - out_pos);
            if (sz == PACA_ERROR) return PACA_ERROR; out_pos += sz;
        }
        if (out_pos + raw_bits_bytes > dst_cap) return PACA_ERROR;
        memcpy(dst + out_pos, g_enc.rb_buf, raw_bits_bytes);
        out_pos += raw_bits_bytes;
    }

    return out_pos;
}

PACA_NOINLINE
static bool exec_seq_tile_u16(const lz_dec_seq_t *tile, uint32_t cnt,
                              const uint16_t **io_lit_p, const uint16_t *lit_e,
                              uint16_t *out, size_t *io_pos, size_t hist_avail, size_t tok_len) {
    const uint16_t *lit_p = *io_lit_p;
    size_t pos = *io_pos;
#if PACA_USE_NEON
    const size_t fast_lim = (tok_len > 16u) ? (tok_len - 16u) : 0;
#endif

    for (uint32_t i = 0; i < cnt; i++) {
        if (i + 8u < cnt) {
            uint32_t pf_d = tile[i + 8u].dist;
            uint32_t pf_p = tile[i + 8u].match_pos;
            ptrdiff_t pf_off = (pf_d <= hist_avail + pf_p && pf_p <= tok_len)
                             ? ((ptrdiff_t)pf_p - (ptrdiff_t)pf_d) : 0;
            paca_prefetch(out + pf_off);
        }

        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t dist = tile[i].dist;
        if (__builtin_expect((size_t)ll + (size_t)ml > tok_len - pos || (size_t)(lit_e - lit_p) < ll, 0)) return false;

#if PACA_USE_NEON
        if (__builtin_expect(pos + ll <= fast_lim, 1)) {
            vst1q_u8((uint8_t *)(out + pos), vld1q_u8((const uint8_t *)lit_p));
            if (__builtin_expect(ll > 8u, 0)) {
                wildcopy16((uint8_t *)(out + pos + 8), (const uint8_t *)(lit_p + 8), (size_t)(ll - 8u) * 2u);
            }
        } else if (ll > 0u) {
            memcpy(out + pos, lit_p, (size_t)ll * 2u);
        }
#else
        if (ll > 0u) memcpy(out + pos, lit_p, (size_t)ll * 2u);
#endif
        lit_p += ll;
        pos += ll;

        if (__builtin_expect(dist == 0u || dist > hist_avail + pos, 0)) return false;
        uint16_t *dst_m = out + pos;
        const uint16_t *src_m = dst_m - dist;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ml <= fast_lim, 1)) {
            uint8_t *db = (uint8_t *)dst_m;
            const uint8_t *sb = (const uint8_t *)src_m;
            uint32_t bdist = (dist < 8u) ? (dist << 1) : 16u;
            uint8x16_t pat = vqtbl1q_u8(vld1q_u8(sb), vld1q_u8(kRepeatTbl[bdist]));
            vst1q_u8(db, pat);
            if (__builtin_expect(ml > 8u, 0)) {
                size_t b_len = (size_t)ml * 2u;
                if (__builtin_expect(dist >= 8u, 1)) {
                    wildcopy16(db + 16, sb + 16, b_len - 16u);
                } else {
                    uint32_t step = kRepeatStep[bdist];
                    uint32_t done = step;
                    do {
                        vst1q_u8(db + done, pat);
                        done += step;
                    } while (done < b_len);
                }
            }
        } else
#endif
        {
            if (dist >= ml) memcpy(dst_m, src_m, (size_t)ml * 2u);
            else for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        }
        pos += ml;
    }

    *io_lit_p = lit_p;
    *io_pos   = pos;
    return true;
}

static inline bool psym_decode_one_safe(const paca_tans_gram_cache_t *c, uint32_t n_alpha,
                                        uint8_t lb, uint32_t *st, uint64_t *bp, uint64_t end_bp,
                                        const uint8_t *pay_ptr, size_t pay_bytes, uint16_t *out_tk) {
    uint32_t s_idx = ((uint32_t)c->blut[lb] << 9) | *st;
    uint8_t bk = 0, lo = 0;
    if (!paca_tans_dec_step_safe_pub(c->dec_lut_bk, &s_idx, bp, end_bp, pay_ptr, pay_bytes, &bk)) return false;
    if (bk >= c->n_banks) return false;
    s_idx = ((uint32_t)c->plut[((uint32_t)bk << 8) | lb] << 9) | s_idx;
    if (!paca_tans_dec_step_safe_pub(c->dec_lut_lo, &s_idx, bp, end_bp, pay_ptr, pay_bytes, &lo)) return false;
    uint32_t tk = ((uint32_t)bk << 8) | lo;
    if (tk >= n_alpha) return false;
    *st = s_idx;
    *out_tk = (uint16_t)tk;
    return true;
}

static bool exec_seq_tile_u16_psym(const lz_dec_seq_t * restrict tile, uint32_t count,
                                   const paca_tans_gram_cache_t * restrict gc,
                                   const uint8_t * restrict tok_last_byte, uint32_t n_alpha,
                                   uint32_t *io_st, uint64_t *io_bp, uint64_t end_bp,
                                   uint64_t safe_bp, const uint8_t * restrict pay_ptr, size_t pay_bytes,
                                   uint32_t *io_lits_rem,
                                   uint16_t * restrict out, size_t *io_pos,
                                   size_t hist_avail, size_t tok_len) {
    size_t pos = *io_pos;
    uint32_t st = *io_st;
    uint64_t bp = *io_bp;
    uint32_t lrem = *io_lits_rem;
    const uint32_t * restrict lut_bk  = gc->dec_lut_bk;
    const uint32_t * restrict lut_lo  = gc->dec_lut_lo;
    const uint16_t * restrict blut_sh = gc->blut_sh;
    const uint16_t * restrict plut_lb = gc->plut_lb;
#if PACA_USE_NEON
    const size_t fast_lim = (tok_len > 16u) ? (tok_len - 16u) : 0u;
#endif

    /* Pre-sum tile literals so we check safe_bp ONCE per 256-seq tile instead of per literal! */
    uint32_t tile_lits = 0;
    for (uint32_t s = 0; s < count; s++) tile_lits += tile[s].ll;
    if (__builtin_expect(tile_lits > lrem, 0)) return false;
    const bool tile_fast_bp = (bp + (uint64_t)tile_lits * 18ULL <= safe_bp);
    const bool exact_pow256 = ((n_alpha & 255u) == 0u);

#define PSYM_FAST_STEP(LB, OUT_TK) do { \
    uint64_t _w; \
    memcpy(&_w, pay_ptr + (bp >> 3), 8); \
    _w >>= (bp & 7u); \
    const uint16_t *_prow = plut_lb + ((uint32_t)(LB) << 3); \
    uint32_t _eb  = lut_bk[blut_sh[(LB)] | st]; \
    uint32_t _bk  = _eb & 7u; \
    uint32_t _nbb = (_eb >> 8) & 15u; \
    uint32_t _s1  = (uint32_t)(_w & ((1u << _nbb) - 1u)) + (_eb >> 16); \
    _w >>= _nbb; \
    uint32_t _ep  = lut_lo[_prow[_bk] | _s1]; \
    uint32_t _lo  = _ep & 255u; \
    uint32_t _nbp = (_ep >> 8) & 15u; \
    st = (uint32_t)(_w & ((1u << _nbp) - 1u)) + (_ep >> 16); \
    bp += (uint64_t)(_nbb + _nbp); \
    (OUT_TK) = (_bk << 8) | _lo; \
} while (0)

    uint8_t cur_lb = (pos > 0u) ? tok_last_byte[out[pos - 1u]] : tok_last_byte[0];

    for (uint32_t s = 0; s < count; s++) {
        /* 8-ahead branchless PRFM hides L2/DRAM miss latency across 32M-token (64 MiB) history! */
        if (s + 8u < count) {
            uint32_t pf_d = tile[s + 8u].dist;
            uint32_t pf_p = tile[s + 8u].match_pos;
            ptrdiff_t pf_off = (pf_d <= hist_avail + pf_p && pf_p <= tok_len)
                             ? ((ptrdiff_t)pf_p - (ptrdiff_t)pf_d) : 0;
            paca_prefetch(out + pf_off);
        }

        uint32_t ll   = tile[s].ll;
        uint32_t ml   = tile[s].ml;
        uint32_t dist = tile[s].dist;

        if (__builtin_expect((size_t)ll + (size_t)ml > tok_len - pos, 0)) return false;

        if (ll > 0u) {
            uint8_t lb = cur_lb;
            if (__builtin_expect(tile_fast_bp && exact_pow256, 1)) {
                if (__builtin_expect(ll == 1u, 1)) {
                    uint32_t tk;
                    PSYM_FAST_STEP(lb, tk);
                    out[pos++] = (uint16_t)tk;
                } else {
                    for (uint32_t k = 0; k < ll; k++) {
                        uint32_t tk;
                        PSYM_FAST_STEP(lb, tk);
                        out[pos++] = (uint16_t)tk;
                        lb = tok_last_byte[tk];
                    }
                }
            } else {
                uint32_t k = 0;
                while (k < ll && __builtin_expect(bp <= safe_bp, 1)) {
                    uint32_t tk;
                    PSYM_FAST_STEP(lb, tk);
                    if (__builtin_expect(tk >= n_alpha, 0)) return false;
                    out[pos++] = (uint16_t)tk;
                    lb = tok_last_byte[tk];
                    k++;
                }
                for (; k < ll; k++) {
                    uint16_t tk = 0;
                    if (!psym_decode_one_safe(gc, n_alpha, lb, &st, &bp, end_bp, pay_ptr, pay_bytes, &tk)) return false;
                    out[pos++] = tk;
                    lb = tok_last_byte[tk];
                }
            }
        }

        if (__builtin_expect(dist == 0u || dist > hist_avail + pos, 0)) return false;

        uint16_t *dst_m = out + pos;
        const uint16_t *src_m = dst_m - dist;
        /* Read last token from source BEFORE vector store to eliminate M4 vector-to-scalar STLF stall! */
        uint16_t match_last_tok = (__builtin_expect(dist >= ml, 1)) ? src_m[ml - 1u] : 0u;
#if PACA_USE_NEON
        if (__builtin_expect(pos + ml <= fast_lim, 1)) {
            uint8_t *db = (uint8_t *)dst_m;
            const uint8_t *sb = (const uint8_t *)src_m;
            uint32_t bdist = (dist < 8u) ? (dist << 1) : 16u;
            uint8x16_t pat = vqtbl1q_u8(vld1q_u8(sb), vld1q_u8(kRepeatTbl[bdist]));
            vst1q_u8(db, pat);
            if (__builtin_expect(ml > 8u, 0)) {
                size_t b_len = (size_t)ml * 2u;
                if (__builtin_expect(dist >= 8u, 1)) {
                    wildcopy16(db + 16, sb + 16, b_len - 16u);
                } else {
                    uint32_t step = kRepeatStep[bdist];
                    uint32_t done = step;
                    do {
                        vst1q_u8(db + done, pat);
                        done += step;
                    } while (done < b_len);
                }
            }
        } else
#endif
        {
            if (dist >= ml) memcpy(dst_m, src_m, (size_t)ml * 2u);
            else for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        }
        if (__builtin_expect(dist < ml, 0)) match_last_tok = dst_m[ml - 1u];
        cur_lb = tok_last_byte[match_last_tok];
        pos += ml;
    }
#undef PSYM_FAST_STEP

    *io_pos = pos;
    *io_st = st;
    *io_bp = bp;
    *io_lits_rem = lrem - tile_lits;
    return true;
}

size_t paca_lz_decompress_gram512(const uint8_t *src, size_t src_len,
                                  uint8_t blk_hdr, uint32_t n_alpha, const uint8_t *tok_last_byte,
                                  paca_lz_reuse_t *reuse,
                                  uint16_t *out_toks, size_t hist_avail, size_t tok_len) {
    (void)blk_hdr;
    if (src_len < 9u || tok_len == 0u || !tok_last_byte || n_alpha <= 256u || n_alpha > PACA_GRAM_MAX_TOK) {
        return PACA_ERROR;
    }
    const uint32_t n_banks = (n_alpha + 255u) >> 8;
    size_t spos = 0;

    uint8_t gflags = src[spos++];
    bool is_joint  = (gflags == 0x80u);
    bool is_multi  = (gflags == 0x40u);
    bool is_dual2  = (!is_joint && !is_multi && (gflags & ~0x0Fu) == 0u && n_banks == 2u);
    if (!is_joint && !is_multi && !is_dual2) return PACA_ERROR;

    uint64_t hv[8];
    for (int k = 0; k < 8; k++) {
        size_t r = paca_uvarint_read(src + spos, src_len - spos, &hv[k]);
        if (!r) return PACA_ERROR;
        spos += r;
    }
    if (hv[0] > tok_len / 2u + 1u || hv[1] > tok_len || hv[2] > hv[0]) return PACA_ERROR;
    uint32_t nseq = (uint32_t)hv[0];
    uint32_t tail_ll = (uint32_t)hv[1];
    uint32_t n_ml1 = (uint32_t)hv[2];
    uint32_t n_ml0 = nseq - n_ml1;
    uint64_t sum_off = hv[3] + hv[4] + hv[5];
    if (sum_off > nseq) return PACA_ERROR;
    uint32_t n_off[4] = {(uint32_t)hv[3], (uint32_t)hv[4], (uint32_t)hv[5], nseq - (uint32_t)sum_off};
    if (hv[6] > src_len || hv[7] > tok_len) return PACA_ERROR;
    uint32_t raw_bits_bytes = (uint32_t)hv[6];
    uint32_t n_lits = (uint32_t)hv[7];

    uint32_t n_bk[8] = {0};
    if (is_dual2) {
        uint64_t np = 0;
        size_t r = paca_uvarint_read(src + spos, src_len - spos, &np);
        if (!r || np > n_lits) return PACA_ERROR;
        spos += r;
        n_bk[1] = (uint32_t)np;
        n_bk[0] = n_lits - n_bk[1];
    } else if (is_multi) {
        uint64_t sum_b = 0;
        for (uint32_t b = 0; b + 1u < n_banks; b++) {
            uint64_t nb = 0;
            size_t r = paca_uvarint_read(src + spos, src_len - spos, &nb);
            if (!r || sum_b + nb > n_lits) return PACA_ERROR;
            spos += r;
            n_bk[b] = (uint32_t)nb;
            sum_b += nb;
        }
        n_bk[n_banks - 1u] = n_lits - (uint32_t)sum_b;
    }

    size_t off = 0;
    size_t off_hi   = off; if (!is_joint) off += ((n_lits + 320u) & ~(size_t)63u) + 320u;
    size_t off_bk[8] = {0};
    if (!is_joint) {
        for (uint32_t b = 0; b < n_banks; b++) {
            off_bk[b] = off;
            off += ((n_bk[b] + 320u) & ~(size_t)63u) + 320u;
        }
    }
    size_t off_lu16 = off; if (!is_joint) off += (((size_t)n_lits * 2u + 320u) & ~(size_t)63u) + 320u;
    size_t off_ll   = off; off += ((nseq   + 320u) & ~(size_t)63u) + 320u;
    size_t off_ml0  = off; off += ((n_ml0  + 320u) & ~(size_t)63u) + 320u;
    size_t off_ml1  = off; off += ((n_ml1  + 320u) & ~(size_t)63u) + 320u;
    size_t off_o[4];
    for (int mc = 0; mc < 4; mc++) { off_o[mc] = off; off += ((n_off[mc] + 320u) & ~(size_t)63u) + 320u; }
    size_t off_rb   = off; off += raw_bits_bytes + 64u;

    uint8_t *scratch = get_dec_scratch(off);
    if (!scratch) return PACA_ERROR;

    uint16_t *lit_u16    = is_joint ? NULL : (uint16_t *)(scratch + off_lu16);
    uint8_t  *ll_buf     = scratch + off_ll;
    uint8_t  *ml0_buf    = scratch + off_ml0;
    uint8_t  *ml1_buf    = scratch + off_ml1;
    uint8_t  *off_buf[4] = {scratch + off_o[0], scratch + off_o[1], scratch + off_o[2], scratch + off_o[3]};
    uint8_t  *rb_pad     = scratch + off_rb;

    static PACA_THREAD_LOCAL paca_tans_gram_cache_t loc_gj_cache;
    paca_tans_gram_cache_t *gj_c = reuse ? &reuse->gram_joint : &loc_gj_cache;
    uint32_t ps_st = 0;
    uint64_t ps_bp = 0, ps_end_bp = 0, ps_safe_bp = 0;
    const uint8_t *ps_pay_ptr = NULL;
    size_t ps_pay_bytes = 0;

    if (is_joint) {
        size_t c = paca_tans_gram_psym_init(src + spos, src_len - spos, n_alpha, n_lits,
                                            gj_c, &ps_st, &ps_end_bp, &ps_pay_ptr, &ps_pay_bytes);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
        size_t avail = (size_t)((src + src_len) - ps_pay_ptr);
        ps_safe_bp = (avail >= 8u && ps_end_bp > 18ULL) ? ((uint64_t)(avail - 8u) << 3) : 0ULL;
        if (ps_safe_bp > ps_end_bp) ps_safe_bp = (ps_end_bp > 18ULL) ? (ps_end_bp - 18ULL) : 0ULL;
    } else if (is_dual2) {
        uint8_t raw_m = gflags & 3u;
        uint8_t phr_m = (gflags >> 2) & 3u;
        if (raw_m > 1u || phr_m > 1u) return PACA_ERROR;
        uint8_t *hi_buf  = scratch + off_hi;
        uint8_t *raw_buf = scratch + off_bk[0];
        uint8_t *phr_buf = scratch + off_bk[1];

        size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 2u,
                                              reuse ? &reuse->gram_hi : NULL, hi_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        if (raw_m == 0u) c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 256u,
                                                        reuse ? &reuse->gram_bank_o0[0] : NULL, raw_buf, n_bk[0]);
        else             c = paca_tans_decode_o1_cached(src + spos, src_len - spos,
                                                        reuse ? &reuse->gram_bank_o1[0] : NULL, raw_buf, n_bk[0]);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        if (phr_m == 0u) c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 256u,
                                                        reuse ? &reuse->gram_bank_o0[1] : NULL, phr_buf, n_bk[1]);
        else             c = paca_tans_decode_o1_cached(src + spos, src_len - spos,
                                                        reuse ? &reuse->gram_bank_o1[1] : NULL, phr_buf, n_bk[1]);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        const uint8_t *hp = hi_buf;
        const uint8_t *rp = raw_buf, *re = raw_buf + n_bk[0];
        const uint8_t *pp = phr_buf, *pe = phr_buf + n_bk[1];
        uint32_t k = 0;
        for (; k + 4u <= n_lits; k += 4u) {
            uint32_t f0 = hp[k + 0], f1 = hp[k + 1], f2 = hp[k + 2], f3 = hp[k + 3];
            lit_u16[k + 0] = (uint16_t)(f0 ? (256u + pp[0]) : rp[0]); pp += f0; rp += (1u - f0);
            lit_u16[k + 1] = (uint16_t)(f1 ? (256u + pp[0]) : rp[0]); pp += f1; rp += (1u - f1);
            lit_u16[k + 2] = (uint16_t)(f2 ? (256u + pp[0]) : rp[0]); pp += f2; rp += (1u - f2);
            lit_u16[k + 3] = (uint16_t)(f3 ? (256u + pp[0]) : rp[0]); pp += f3; rp += (1u - f3);
            if (__builtin_expect(rp > re || pp > pe, 0)) return PACA_ERROR;
        }
        for (; k < n_lits; k++) {
            if (hp[k]) { if (pp >= pe) return PACA_ERROR; lit_u16[k] = (uint16_t)(256u + *pp++); }
            else       { if (rp >= re) return PACA_ERROR; lit_u16[k] = (uint16_t)(*rp++); }
        }
        if (rp != re || pp != pe) return PACA_ERROR;
    } else {
        uint8_t *hi_buf = scratch + off_hi;
        size_t c = paca_tans_decode_o0_cached(src + spos, src_len - spos, n_banks,
                                              reuse ? &reuse->gram_hi : NULL, hi_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        const uint8_t *bp[8] = {NULL}, *be[8] = {NULL};
        for (uint32_t b = 0; b < n_banks; b++) {
            uint8_t *buf = scratch + off_bk[b];
            c = paca_tans_decode_o0_cached(src + spos, src_len - spos, 256u,
                                           reuse ? &reuse->gram_bank_o0[b] : NULL, buf, n_bk[b]);
            if (c == PACA_ERROR) return PACA_ERROR; spos += c;
            bp[b] = buf;
            be[b] = buf + n_bk[b];
        }
        if (n_banks == 4u && n_alpha == 1024u) {
            const uint8_t *b0 = bp[0], *b1 = bp[1], *b2 = bp[2], *b3 = bp[3];
            const uint8_t *e0 = be[0], *e1 = be[1], *e2 = be[2], *e3 = be[3];
            uint32_t k = 0;
            for (; k + 4u <= n_lits; k += 4u) {
                for (uint32_t j = 0; j < 4u; j++) {
                    uint32_t bk = hi_buf[k + j];
                    uint8_t lo01 = (bk & 1u) ? *b1 : *b0;
                    uint8_t lo23 = (bk & 1u) ? *b3 : *b2;
                    uint8_t lo   = (bk & 2u) ? lo23 : lo01;
                    lit_u16[k + j] = (uint16_t)((bk << 8) | lo);
                    b0 += (bk == 0u); b1 += (bk == 1u); b2 += (bk == 2u); b3 += (bk == 3u);
                }
                if (__builtin_expect(b0 > e0 || b1 > e1 || b2 > e2 || b3 > e3, 0)) return PACA_ERROR;
            }
            for (; k < n_lits; k++) {
                uint32_t bk = hi_buf[k];
                if (__builtin_expect(bk >= 4u, 0)) return PACA_ERROR;
                if (bk == 0u)      { if (b0 >= e0) return PACA_ERROR; lit_u16[k] = *b0++; }
                else if (bk == 1u) { if (b1 >= e1) return PACA_ERROR; lit_u16[k] = (uint16_t)(256u | *b1++); }
                else if (bk == 2u) { if (b2 >= e2) return PACA_ERROR; lit_u16[k] = (uint16_t)(512u | *b2++); }
                else               { if (b3 >= e3) return PACA_ERROR; lit_u16[k] = (uint16_t)(768u | *b3++); }
            }
            if (b0 != e0 || b1 != e1 || b2 != e2 || b3 != e3) return PACA_ERROR;
        } else {
            for (uint32_t k = 0; k < n_lits; k++) {
                uint32_t bk = hi_buf[k];
                if (__builtin_expect(bk >= n_banks || bp[bk] >= be[bk], 0)) return PACA_ERROR;
                uint32_t tk = (bk << 8) | (uint32_t)(*bp[bk]++);
                if (__builtin_expect(tk >= n_alpha, 0)) return PACA_ERROR;
                lit_u16[k] = (uint16_t)tk;
            }
            for (uint32_t b = 0; b < n_banks; b++) if (bp[b] != be[b]) return PACA_ERROR;
        }
    }

    if (nseq > 0u) {
        size_t c;
        c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_LEN_BINS,
                                       reuse ? &reuse->ll[0] : NULL, ll_buf, nseq);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;
        c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_LEN_BINS,
                                       reuse ? &reuse->ml[0] : NULL, ml0_buf, n_ml0);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;
        c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_LEN_BINS,
                                       reuse ? &reuse->ml[1] : NULL, ml1_buf, n_ml1);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;
        for (int mc = 0; mc < 4; mc++) {
            c = paca_tans_decode_o0_cached(src + spos, src_len - spos, PACA_OFF_BINS,
                                           reuse ? &reuse->off[mc] : NULL, off_buf[mc], n_off[mc]);
            if (c == PACA_ERROR) return PACA_ERROR; spos += c;
        }
        if (spos + raw_bits_bytes != src_len) return PACA_ERROR;
        memcpy(rb_pad, src + spos, raw_bits_bytes);
        memset(rb_pad + raw_bits_bytes, 0, 32);
    } else {
        if (raw_bits_bytes != 0u || spos != src_len) return PACA_ERROR;
        memset(rb_pad, 0, 16);
    }

    init_lz_dec_tables();

    const uint16_t *lit_p = lit_u16, *lit_e = lit_u16 + n_lits;

    lz_seq_dec_state_t dst_st;
    memset(&dst_st, 0, sizeof(dst_st));
    dst_st.ll_p[0] = ll_buf;
    dst_st.ml_p[0] = ml0_buf;
    dst_st.ml_p[1] = ml1_buf;
    for (int mc = 0; mc < 4; mc++) dst_st.off_p[mc] = off_buf[mc];
    dst_st.rb_src = rb_pad;
    dst_st.rb_limit_bits = (size_t)raw_bits_bytes * 8u;
    dst_st.rep0 = 1u; dst_st.rep1 = 4u; dst_st.rep2 = 8u; dst_st.rep3 = 16u;

    const uint8_t *ml0_e = ml0_buf + n_ml0;
    const uint8_t *ml1_e = ml1_buf + n_ml1;
    const uint8_t *off_e[4] = {off_buf[0] + n_off[0], off_buf[1] + n_off[1], off_buf[2] + n_off[2], off_buf[3] + n_off[3]};

    size_t pos = 0;
    uint32_t ps_lits_rem = n_lits;
    lz_dec_seq_t tile[256];
    for (uint32_t s = 0; s < nseq; ) {
        uint32_t cnt = nseq - s;
        if (cnt > 256u) cnt = 256u;
        if (!decode_seq_tile_txt(&dst_st, tile, cnt)) return PACA_ERROR;
        if (dst_st.ml_p[0] > ml0_e || dst_st.ml_p[1] > ml1_e ||
            dst_st.off_p[0] > off_e[0] || dst_st.off_p[1] > off_e[1] ||
            dst_st.off_p[2] > off_e[2] || dst_st.off_p[3] > off_e[3]) {
            return PACA_ERROR;
        }
        if (is_joint) {
            if (!exec_seq_tile_u16_psym(tile, cnt, gj_c, tok_last_byte, n_alpha,
                                        &ps_st, &ps_bp, ps_end_bp, ps_safe_bp, ps_pay_ptr, ps_pay_bytes,
                                        &ps_lits_rem, out_toks, &pos, hist_avail, tok_len)) {
                return PACA_ERROR;
            }
        } else {
            if (!exec_seq_tile_u16(tile, cnt, &lit_p, lit_e,
                                   out_toks, &pos, hist_avail, tok_len)) {
                return PACA_ERROR;
            }
        }
        s += cnt;
    }

    if (tail_ll > 0u) {
        if (is_joint) {
            if (tail_ll > tok_len - pos || tail_ll > ps_lits_rem) return PACA_ERROR;
            ps_lits_rem -= tail_ll;
            uint8_t lb = (pos > 0u) ? tok_last_byte[out_toks[pos - 1u]] : tok_last_byte[0];
            for (uint32_t k = 0; k < tail_ll; k++) {
                uint16_t tk = 0;
                if (!psym_decode_one_safe(gj_c, n_alpha, lb, &ps_st, &ps_bp, ps_end_bp,
                                          ps_pay_ptr, ps_pay_bytes, &tk)) {
                    return PACA_ERROR;
                }
                out_toks[pos++] = tk;
                lb = tok_last_byte[tk];
            }
        } else {
            if (tail_ll > tok_len - pos || (size_t)(lit_e - lit_p) < tail_ll) return PACA_ERROR;
            memcpy(out_toks + pos, lit_p, (size_t)tail_ll * 2u);
            lit_p += tail_ll;
            pos += tail_ll;
        }
    }

    if (pos != tok_len) return PACA_ERROR;
    if (((dst_st.rbit + 7u) >> 3) != raw_bits_bytes) return PACA_ERROR;
    if ((dst_st.rbit & 7u) != 0u && (rb_pad[dst_st.rbit >> 3] >> (dst_st.rbit & 7u)) != 0u) return PACA_ERROR;
    if (is_joint) {
        if (ps_lits_rem != 0u || ps_bp != ps_end_bp || ps_st != 0u) return PACA_ERROR;
        if (ps_end_bp > 0ULL && !paca_tans_check_zero_pad_pub(ps_pay_ptr, ps_end_bp)) return PACA_ERROR;
    } else {
        if (lit_p != lit_e) return PACA_ERROR;
    }
    if (dst_st.ml_p[0] != ml0_e || dst_st.ml_p[1] != ml1_e) return PACA_ERROR;
    for (int mc = 0; mc < 4; mc++) if (dst_st.off_p[mc] != off_e[mc]) return PACA_ERROR;
    return 0;
}
