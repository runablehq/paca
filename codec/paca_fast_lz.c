#include "paca_fast.h"
#include "paca_mf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

/* ============================================================================
 * Static Length & 2-Bit Mantissa Offset Info Tables
 * ============================================================================ */

static uint32_t g_pf_len_base[64];
static uint8_t  g_pf_len_ex[64];
static uint32_t g_pf_off_base[128];
static uint8_t  g_pf_off_ex[128];
static bool     g_pf_tbl_ready = false;

static void pf_init_tables(void) {
    if (__builtin_expect(g_pf_tbl_ready, 1)) return;
    for (uint32_t b = 0; b < PACA_LEN_BINS; b++) {
        uint32_t base = 0; int ex = 0;
        paca_bin_to_len_info((uint8_t)b, &base, &ex);
        g_pf_len_base[b] = base;
        g_pf_len_ex[b]   = (uint8_t)ex;
    }
    for (uint32_t s = 0; s < PF_OFF_BINS; s++) {
        if (s < 4u) {
            g_pf_off_base[s] = 0u;
            g_pf_off_ex[s]   = 0u;
        } else {
            uint32_t bd = 0; int rb = 0, ua = 0;
            paca_slot_to_dist_v2((uint8_t)(s - 4u), false, &bd, &rb, &ua);
            g_pf_off_base[s] = bd + 1u;
            g_pf_off_ex[s]   = (uint8_t)rb;
        }
    }
    g_pf_tbl_ready = true;
}

/* Convert 32-bit tANS dec_lut[M] (from paca_tans_read_dec_lut) into pre-baked 64-bit LUT */
static void pf_pack_lut64_len(const uint32_t *lut32, uint32_t M, uint32_t add_base, uint64_t *lut64) {
    pf_init_tables();
    for (uint32_t x = 0; x < M; x++) {
        uint32_t e    = lut32[x];
        uint32_t sym  = e & 0xFFu;
        uint32_t nb   = (e >> 8) & 0xFu;
        uint32_t next = (e >> 16) & 0x3FFu;
        uint32_t ex   = g_pf_len_ex[sym];
        uint32_t base = g_pf_len_base[sym] + add_base;
        lut64[x] = (uint64_t)nb | ((uint64_t)ex << 4) | ((uint64_t)next << 9) | ((uint64_t)base << 32);
    }
}

static void pf_pack_lut64_len_const(uint8_t sym, uint32_t M, uint32_t add_base, uint64_t *lut64) {
    pf_init_tables();
    uint32_t ex   = g_pf_len_ex[sym];
    uint32_t base = g_pf_len_base[sym] + add_base;
    uint64_t val  = ((uint64_t)ex << 4) | ((uint64_t)base << 32);
    for (uint32_t x = 0; x < M; x++) lut64[x] = val;
}

static void pf_pack_lut64_off(const uint32_t *lut32, uint32_t M, uint64_t *lut64) {
    pf_init_tables();
    for (uint32_t x = 0; x < M; x++) {
        uint32_t e    = lut32[x];
        uint32_t sym  = e & 0xFFu;
        uint32_t nb   = (e >> 8) & 0xFu;
        uint32_t next = (e >> 16) & 0x3FFu;
        uint32_t rc   = (sym < 4u) ? sym : 4u;
        uint32_t ex   = g_pf_off_ex[sym];
        uint32_t base = g_pf_off_base[sym];
        lut64[x] = (uint64_t)nb | ((uint64_t)ex << 4) | ((uint64_t)next << 9) |
                   ((uint64_t)rc << 19) | ((uint64_t)base << 32);
    }
}

static void pf_pack_lut64_off_const(uint8_t sym, uint32_t M, uint64_t *lut64) {
    pf_init_tables();
    uint32_t rc   = (sym < 4u) ? sym : 4u;
    uint32_t ex   = g_pf_off_ex[sym];
    uint32_t base = g_pf_off_base[sym];
    uint64_t val  = ((uint64_t)ex << 4) | ((uint64_t)rc << 19) | ((uint64_t)base << 32);
    for (uint32_t x = 0; x < M; x++) lut64[x] = val;
}

/* ============================================================================
 * Reuse Cache Helpers
 * ============================================================================ */

void pf_reuse_reset(pf_reuse_t *r) {
    if (!r) return;
    r->lit_o0.valid = false;
    r->lit_o1.valid = false;
    r->seq_ll.valid = false;
    r->seq_ml.valid = false;
    r->seq_of.valid = false;
    r->img2d.sym_o1.valid = false;
}

static inline void pf_copy_o0(paca_tans_o0_cache_t *d, const paca_tans_o0_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log = s->table_log;
        d->max_sym   = s->max_sym;
        memcpy(d->freqs, s->freqs, s->max_sym * sizeof(uint16_t));
    }
}

static inline void pf_copy_o1(paca_tans_o1_cache_t *d, const paca_tans_o1_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log    = s->table_log;
        d->num_clusters = s->num_clusters;
        memcpy(d->ctx_lut, s->ctx_lut, 256);
        memcpy(d->freqs, s->freqs, s->num_clusters * sizeof(uint16_t[256]));
    }
}

static inline void pf_copy_sq(pf_seq_tans_cache_t *d, const pf_seq_tans_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log = s->table_log;
        d->max_sym   = s->max_sym;
        memcpy(d->freqs, s->freqs, s->max_sym * sizeof(uint16_t));
    }
}

void pf_reuse_copy_enc(pf_reuse_t *dst, const pf_reuse_t *src) {
    pf_copy_o0(&dst->lit_o0, &src->lit_o0);
    pf_copy_o1(&dst->lit_o1, &src->lit_o1);
    pf_copy_sq(&dst->seq_ll, &src->seq_ll);
    pf_copy_sq(&dst->seq_ml, &src->seq_ml);
    pf_copy_sq(&dst->seq_of, &src->seq_of);
    pf_copy_o1(&dst->img2d.sym_o1, &src->img2d.sym_o1);
}

/* ============================================================================
 * Thread-Local Encoder & Decoder Scratch Buffers (Zero Per-Block Malloc!)
 * ============================================================================ */

typedef struct {
    size_t       cap_len;
    pf_mf_seq_t *seqs;
    uint8_t     *lit_buf;
    uint8_t     *lit_best;
    uint8_t     *lit_try;
    size_t       lit_cap;
    uint8_t     *ll_sym;
    uint8_t     *ml_sym;
    uint8_t     *of_sym;
    uint32_t    *ll_ev;
    uint32_t    *ml_ev;
    uint32_t    *of_ev;
    uint8_t     *ll_ex;
    uint8_t     *ml_ex;
    uint8_t     *of_ex;
    uint32_t    *tans_bits;
    uint8_t     *tans_nb;
    uint64_t    *ex_bits;
    uint8_t     *ex_nb;
    uint8_t     *lane_out;
    size_t       lane_cap;
    paca_tans_o0_cache_t *win_o0;
    paca_tans_o1_cache_t *win_o1;
    paca_tans_o1_cache_t *tmp_o1;
} pf_enc_scr_t;

static PACA_THREAD_LOCAL pf_enc_scr_t g_pf_enc;

static bool pf_ensure_enc_scr(size_t len) {
    if (len <= g_pf_enc.cap_len) return true;
    size_t nl = (len < 262144u) ? 262144u : len;
    size_t nseq_cap = nl / 2u + 128u;
    size_t lane_cap = nseq_cap * 12u + 4096u;
    size_t lit_cap  = nl * 2u + 32768u;

    free(g_pf_enc.seqs); free(g_pf_enc.lit_buf);
    free(g_pf_enc.lit_best); free(g_pf_enc.lit_try);
    free(g_pf_enc.ll_sym); free(g_pf_enc.ml_sym); free(g_pf_enc.of_sym);
    free(g_pf_enc.ll_ev);  free(g_pf_enc.ml_ev);  free(g_pf_enc.of_ev);
    free(g_pf_enc.ll_ex);  free(g_pf_enc.ml_ex);  free(g_pf_enc.of_ex);
    free(g_pf_enc.tans_bits); free(g_pf_enc.tans_nb);
    free(g_pf_enc.ex_bits);   free(g_pf_enc.ex_nb);
    free(g_pf_enc.lane_out);
    pf_aligned_free(g_pf_enc.win_o0); pf_aligned_free(g_pf_enc.win_o1); pf_aligned_free(g_pf_enc.tmp_o1);
    memset(&g_pf_enc, 0, sizeof(g_pf_enc));

    g_pf_enc.seqs      = (pf_mf_seq_t *)malloc(nseq_cap * sizeof(pf_mf_seq_t));
    g_pf_enc.lit_buf   = (uint8_t *)malloc(nl + 64u);
    g_pf_enc.lit_best  = (uint8_t *)malloc(lit_cap);
    g_pf_enc.lit_try   = (uint8_t *)malloc(lit_cap);
    g_pf_enc.ll_sym    = (uint8_t *)malloc(nseq_cap);
    g_pf_enc.ml_sym    = (uint8_t *)malloc(nseq_cap);
    g_pf_enc.of_sym    = (uint8_t *)malloc(nseq_cap);
    g_pf_enc.ll_ev     = (uint32_t *)malloc(nseq_cap * sizeof(uint32_t));
    g_pf_enc.ml_ev     = (uint32_t *)malloc(nseq_cap * sizeof(uint32_t));
    g_pf_enc.of_ev     = (uint32_t *)malloc(nseq_cap * sizeof(uint32_t));
    g_pf_enc.ll_ex     = (uint8_t *)malloc(nseq_cap);
    g_pf_enc.ml_ex     = (uint8_t *)malloc(nseq_cap);
    g_pf_enc.of_ex     = (uint8_t *)malloc(nseq_cap);
    size_t max_lane    = (nseq_cap + 3u) / 4u + 16u;
    g_pf_enc.tans_bits = (uint32_t *)malloc(max_lane * sizeof(uint32_t));
    g_pf_enc.tans_nb   = (uint8_t *)malloc(max_lane);
    g_pf_enc.ex_bits   = (uint64_t *)malloc(max_lane * sizeof(uint64_t));
    g_pf_enc.ex_nb     = (uint8_t *)malloc(max_lane);
    g_pf_enc.lane_out  = (uint8_t *)malloc(lane_cap);
    g_pf_enc.win_o0    = (paca_tans_o0_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o0_cache_t));
    g_pf_enc.win_o1    = (paca_tans_o1_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o1_cache_t));
    g_pf_enc.tmp_o1    = (paca_tans_o1_cache_t *)pf_aligned_calloc(64, sizeof(paca_tans_o1_cache_t));

    if (!g_pf_enc.seqs || !g_pf_enc.lit_buf || !g_pf_enc.lit_best || !g_pf_enc.lit_try ||
        !g_pf_enc.ll_sym || !g_pf_enc.ml_sym || !g_pf_enc.of_sym ||
        !g_pf_enc.ll_ev || !g_pf_enc.ml_ev || !g_pf_enc.of_ev ||
        !g_pf_enc.ll_ex || !g_pf_enc.ml_ex || !g_pf_enc.of_ex ||
        !g_pf_enc.tans_bits || !g_pf_enc.tans_nb || !g_pf_enc.ex_bits || !g_pf_enc.ex_nb ||
        !g_pf_enc.lane_out || !g_pf_enc.win_o0 || !g_pf_enc.win_o1 || !g_pf_enc.tmp_o1) {
        return false;
    }
    g_pf_enc.cap_len  = nl;
    g_pf_enc.lit_cap  = lit_cap;
    g_pf_enc.lane_cap = lane_cap;
    return true;
}

static PACA_THREAD_LOCAL uint8_t *g_pf_dec_lit = NULL;
static PACA_THREAD_LOCAL size_t   g_pf_dec_lit_cap = 0;

static uint8_t *pf_get_dec_lit(size_t need) {
    if (need + 64u > g_pf_dec_lit_cap) {
        size_t nc = (need + 65536u);
        uint8_t *p = (uint8_t *)realloc(g_pf_dec_lit, nc);
        if (!p) return NULL;
        g_pf_dec_lit = p;
        g_pf_dec_lit_cap = nc;
    }
    return g_pf_dec_lit;
}

/* ============================================================================
 * Sequence Table Preparation (Mode 0 = Const, Mode 1 = Fresh, Mode 2 = Reuse)
 * ============================================================================ */

typedef struct {
    uint8_t             mode; /* 0=const, 1=fresh, 2=reuse */
    uint8_t             single_sym;
    int                 table_log;
    uint32_t            max_sym;
    uint16_t            freqs[256];
    paca_tans_enc_tbl_t et;
} pf_enc_seq_tbl_t;

static void pf_prep_seq_tbl(const uint32_t *counts, uint32_t max_sym, int table_log,
                            pf_seq_tans_cache_t *cache, pf_enc_seq_tbl_t *out) {
    out->table_log  = table_log;
    out->max_sym    = max_sym;
    out->single_sym = 0;

    uint8_t ssym = 0;
    uint32_t nz = paca_tans_norm_counts(counts, max_sym, table_log, out->freqs, &ssym);
    if (nz <= 1u) {
        out->mode       = 0u;
        out->single_sym = ssym;
        return;
    }

    /* Check if cached table can be reused with <= fresh cost (+64b bonus for 0 decode LUT rebuild!) */
    bool can_reuse = (cache && cache->valid && cache->max_sym == max_sym && cache->table_log == table_log);
    if (can_reuse) {
        for (uint32_t s = 0; s < max_sym; s++) {
            if (counts[s] > 0u && cache->freqs[s] == 0u) { can_reuse = false; break; }
        }
    }
    if (can_reuse) {
        double b_old = 0.0, b_new = 0.0;
        double M = (double)(1u << table_log);
        for (uint32_t s = 0; s < max_sym; s++) {
            if (counts[s]) {
                b_old += (double)counts[s] * log2(M / (double)cache->freqs[s]);
                b_new += (double)counts[s] * log2(M / (double)out->freqs[s]);
            }
        }
        /* Fresh header is ~5 bits/sym + 24 bits overhead */
        double hdr_bits = 24.0 + (double)nz * 5.2 + 64.0;
        if (b_old <= b_new + hdr_bits) {
            out->mode = 2u;
            memcpy(out->freqs, cache->freqs, max_sym * sizeof(uint16_t));
            paca_tans_build_enc_tbl(out->freqs, max_sym, table_log, &out->et);
            return;
        }
    }

    out->mode = 1u;
    paca_tans_build_enc_tbl(out->freqs, max_sym, table_log, &out->et);
    if (cache) {
        cache->valid     = true;
        cache->max_sym   = max_sym;
        cache->table_log = table_log;
        memcpy(cache->freqs, out->freqs, max_sym * sizeof(uint16_t));
    }
}

static size_t pf_write_seq_tbl(const pf_enc_seq_tbl_t *t, uint8_t *dst, size_t cap) {
    if (t->mode == 2u) return 0u; /* Reused: 0 bytes! */
    if (t->mode == 0u) {
        if (cap < 1u) return PACA_ERROR;
        dst[0] = t->single_sym;
        return 1u;
    }
    uint8_t tmp[512];
    paca_bitwriter_t bw;
    paca_bw_init(&bw, tmp, sizeof(tmp));
    paca_tans_write_freq_bits(&bw, t->freqs, t->max_sym, t->table_log);
    size_t tb = paca_bw_finish(&bw);
    if (bw.overflow || 2u + tb > cap) return PACA_ERROR;
    paca_write_le16(dst, (uint16_t)tb);
    memcpy(dst + 2u, tmp, tb);
    return 2u + tb;
}

static size_t pf_read_seq_tbl(const uint8_t *src, size_t src_len,
                              uint8_t mode, uint32_t max_sym, int table_log,
                              int kind, /* 0=LL, 1=ML, 2=OF */
                              pf_seq_tans_cache_t *cache,
                              uint64_t *out_lut64) {
    uint32_t M = 1u << table_log;
    if (mode == 2u) {
        if (!cache || !cache->valid || cache->max_sym != max_sym || cache->table_log != table_log) {
            return PACA_ERROR;
        }
        if (out_lut64 != cache->dec_lut64) memcpy(out_lut64, cache->dec_lut64, M * sizeof(uint64_t));
        return 0u;
    }
    if (mode == 0u) {
        if (src_len < 1u) return PACA_ERROR;
        uint8_t sym = src[0];
        if (sym >= max_sym) return PACA_ERROR;
        if (kind == 0)      pf_pack_lut64_len_const(sym, M, 0u, out_lut64);
        else if (kind == 1) pf_pack_lut64_len_const(sym, M, 2u, out_lut64);
        else                pf_pack_lut64_off_const(sym, M, out_lut64);
        return 1u;
    }
    if (mode != 1u) return PACA_ERROR;
    if (src_len < 2u) return PACA_ERROR;
    uint16_t tb = paca_read_le16(src);
    if (2u + tb > src_len) return PACA_ERROR;

    uint32_t lut32[1024];
    paca_bitreader_t br;
    paca_br_init(&br, src + 2u, tb);
    if (!paca_tans_read_dec_lut(&br, max_sym, table_log, NULL, lut32)) return PACA_ERROR;
    if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;

    if (kind == 0)      pf_pack_lut64_len(lut32, M, 0u, out_lut64);
    else if (kind == 1) pf_pack_lut64_len(lut32, M, 2u, out_lut64);
    else                pf_pack_lut64_off(lut32, M, out_lut64);

    if (cache) {
        cache->valid     = true;
        cache->max_sym   = max_sym;
        cache->table_log = table_log;
        if (out_lut64 != cache->dec_lut64) memcpy(cache->dec_lut64, out_lut64, M * sizeof(uint64_t));
    }
    return 2u + tb;
}

/* ============================================================================
 * Fast Block Compression (PF_BLK_FAST_LZ)
 * ============================================================================ */

static size_t pf_lz_encode_seqs(const uint8_t *data, size_t hist_len,
                                const pf_mf_seq_t *seqs, size_t nseq, uint32_t tail_ll,
                                int level, uint8_t trans_id,
                                const uint8_t *trans_hdr, size_t trans_hdr_len,
                                pf_reuse_t *reuse,
                                uint8_t *dst, size_t dst_cap) {
    /* Extract literals + sequence symbols & extra bits */
    uint32_t c_ll[64] = {0}, c_ml[64] = {0}, c_of[128] = {0};
    uint32_t n_lits = 0;
    size_t pos = 0;

    for (size_t s = 0; s < nseq; s++) {
        uint32_t ll = seqs[s].ll;
        uint32_t ev = 0; int ex = 0;
        uint8_t lb = paca_len_to_bin(ll, &ev, &ex);
        g_pf_enc.ll_sym[s] = lb;
        g_pf_enc.ll_ev[s]  = ev;
        g_pf_enc.ll_ex[s]  = (uint8_t)ex;
        c_ll[lb]++;

        if (ll > 0u) {
            memcpy(g_pf_enc.lit_buf + n_lits, data + pos, ll);
            n_lits += ll;
            pos += ll;
        }

        uint32_t ml = seqs[s].ml;
        uint8_t mb = paca_len_to_bin(ml - 2u, &ev, &ex);
        g_pf_enc.ml_sym[s] = mb;
        g_pf_enc.ml_ev[s]  = ev;
        g_pf_enc.ml_ex[s]  = (uint8_t)ex;
        c_ml[mb]++;

        uint8_t osym;
        if (seqs[s].rep_idx >= 0) {
            osym = (uint8_t)seqs[s].rep_idx;
            g_pf_enc.of_ev[s] = 0u;
            g_pf_enc.of_ex[s] = 0u;
        } else {
            uint32_t rv = 0; int rb = 0, ua = 0; uint8_t asym = 0;
            uint8_t slot = paca_dist_to_slot_v2(seqs[s].dist, false, &rv, &rb, &ua, &asym);
            osym = (uint8_t)(4u + slot);
            g_pf_enc.of_ev[s] = rv;
            g_pf_enc.of_ex[s] = (uint8_t)rb;
        }
        g_pf_enc.of_sym[s] = osym;
        c_of[osym]++;
        pos += ml;
    }

    if (tail_ll > 0u) {
        memcpy(g_pf_enc.lit_buf + n_lits, data + pos, tail_ll);
        n_lits += tail_ll;
    }

    /* Literal coding: O0 (8-way 10-bit, cached) vs fast 16-cluster 9-bit O1 (cached, level >= 6) */
    uint8_t *lit_best_buf = g_pf_enc.lit_best;
    uint8_t *lit_try_buf  = g_pf_enc.lit_try;
    size_t   lit_cap      = g_pf_enc.lit_cap;
    uint8_t  lit_mode     = 0u; /* 0 = O0, 1 = O1 */

    if (reuse) pf_copy_o0(g_pf_enc.win_o0, &reuse->lit_o0);
    int lit_tlog = (level <= 2) ? 9 : 10;
    size_t best_lit_sz = paca_tans_encode_o0_cached(g_pf_enc.lit_buf, n_lits, 256u, lit_tlog,
                                                    reuse ? g_pf_enc.win_o0 : NULL,
                                                    lit_best_buf, lit_cap);
    if (best_lit_sz == PACA_ERROR) return PACA_ERROR;

    /* At level >= 6, use <=32-cluster 9-bit O1 when it beats O0 (with instant cross-block reuse + fast H1 guard!) */
    if (level >= 6 && n_lits >= 2048u) {
        size_t min_gain = (level >= 8) ? 32u : ((n_lits >> 6) + 48u);
        bool o1_reused_won = false;
        if (reuse && reuse->lit_o1.valid) {
            pf_copy_o1(g_pf_enc.tmp_o1, &reuse->lit_o1);
            size_t szr = paca_tans_encode_o1_cached(g_pf_enc.lit_buf, n_lits, 0, 9, NULL,
                                                    g_pf_enc.tmp_o1, true, lit_try_buf, lit_cap);
            if (szr != PACA_ERROR && szr + min_gain < best_lit_sz) {
                best_lit_sz = szr;
                lit_mode = 1u;
                o1_reused_won = true;
                pf_copy_o1(g_pf_enc.win_o1, g_pf_enc.tmp_o1);
                uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
            }
        }
        /* Train fresh O1 ONLY when reuse didn't win AND raw H0-H1 gain justifies K-means! */
        if (!o1_reused_won && n_lits >= 4096u) {
            uint32_t o1_cnt[256][256];
            uint32_t c0[256] = {0};
            memset(o1_cnt, 0, sizeof(o1_cnt));
            size_t slen = n_lits >> 3;
            for (int m = 0; m < 8; m++) {
                uint8_t pv = 0;
                const uint8_t *sp = g_pf_enc.lit_buf + (size_t)m * slen;
                for (size_t k = 0; k < slen; k++) {
                    uint8_t ch = sp[k];
                    o1_cnt[pv][ch]++;
                    c0[ch]++;
                    pv = ch;
                }
            }
            /* Fast ~15 us O1 potential gate: skip K-means if conditional entropy gain < 0.35 bpb/lit */
            double tot_s = (double)(slen * 8u);
            double h0_bits = 0.0, h1_bits = 0.0;
            for (int p = 0; p < 256; p++) {
                if (c0[p]) h0_bits -= (double)c0[p] * log2((double)c0[p] / tot_s);
                uint32_t rsum = 0;
                for (int q = 0; q < 256; q++) rsum += o1_cnt[p][q];
                if (rsum > 1u) {
                    double inv_r = 1.0 / (double)rsum;
                    for (int q = 0; q < 256; q++) {
                        uint32_t v = o1_cnt[p][q];
                        if (v) h1_bits -= (double)v * log2((double)v * inv_r);
                    }
                }
            }
            double h1_thresh = (level >= 8) ? (tot_s * 0.14 + 384.0) : (tot_s * 0.28 + 512.0);
            if (h0_bits - h1_bits > h1_thresh) {
                uint8_t lut[256];
                uint32_t cl[PACA_TANS_MAX_CLUSTERS][256];
                uint32_t nc = (level >= 8) ? ((n_lits >= 24576u) ? 32u : 16u) : ((n_lits >= 24576u) ? 16u : 8u);
                paca_cluster_contexts(o1_cnt, nc, 9, lut, cl);
                if (reuse) pf_copy_o1(g_pf_enc.tmp_o1, &reuse->lit_o1);
                size_t sz1 = paca_tans_encode_o1_cached(g_pf_enc.lit_buf, n_lits, nc, 9, lut,
                                                        reuse ? g_pf_enc.tmp_o1 : NULL, false,
                                                        lit_try_buf, lit_cap);
                if (sz1 != PACA_ERROR && sz1 + min_gain < best_lit_sz) {
                    best_lit_sz = sz1;
                    lit_mode = 1u;
                    if (reuse) pf_copy_o1(g_pf_enc.win_o1, g_pf_enc.tmp_o1);
                    uint8_t *sw = lit_best_buf; lit_best_buf = lit_try_buf; lit_try_buf = sw;
                }
            }
        }
    }

    /* Commit winning literal cache */
    if (reuse) {
        if (lit_mode == 0u) pf_copy_o0(&reuse->lit_o0, g_pf_enc.win_o0);
        else                pf_copy_o1(&reuse->lit_o1, g_pf_enc.win_o1);
    }

    /* Prepare 3 fused sequence tables + encode 4 interleaved lanes */
    pf_enc_seq_tbl_t t_ll, t_ml, t_of;
    uint16_t init_ll[4] = {0}, init_ml[4] = {0}, init_of[4] = {0};
    uint64_t lane_bits[4] = {0};
    size_t   lane_bytes[4] = {0};
    size_t   tot_lane_bytes = 0;

    if (nseq > 0u) {
        pf_prep_seq_tbl(c_ll, PACA_LEN_BINS, PF_LL_LOG, reuse ? &reuse->seq_ll : NULL, &t_ll);
        pf_prep_seq_tbl(c_ml, PACA_LEN_BINS, PF_ML_LOG, reuse ? &reuse->seq_ml : NULL, &t_ml);
        pf_prep_seq_tbl(c_of, PF_OFF_BINS,   PF_OF_LOG, reuse ? &reuse->seq_of : NULL, &t_of);

        uint8_t *lp = g_pf_enc.lane_out;
        size_t lcap = g_pf_enc.lane_cap;

        for (int m = 0; m < 4; m++) {
            size_t cnt = (nseq > (size_t)m) ? ((nseq - (size_t)m + 3u) >> 2) : 0u;
            uint16_t sL = 0, sM = 0, sO = 0;
            for (size_t k = cnt; k-- > 0u; ) {
                size_t idx = (k << 2) + (size_t)m;
                uint16_t bL = 0, bM = 0, bO = 0;
                uint8_t nL = 0, nM = 0, nO = 0;
                if (t_ll.mode != 0u) sL = paca_tans_enc_step_pub(&t_ll.et, PF_LL_LOG, sL, g_pf_enc.ll_sym[idx], &bL, &nL);
                if (t_ml.mode != 0u) sM = paca_tans_enc_step_pub(&t_ml.et, PF_ML_LOG, sM, g_pf_enc.ml_sym[idx], &bM, &nM);
                if (t_of.mode != 0u) sO = paca_tans_enc_step_pub(&t_of.et, PF_OF_LOG, sO, g_pf_enc.of_sym[idx], &bO, &nO);

                g_pf_enc.tans_bits[k] = (uint32_t)bL | ((uint32_t)bM << nL) | ((uint32_t)bO << (nL + nM));
                g_pf_enc.tans_nb[k]   = (uint8_t)(nL + nM + nO);

                uint8_t eL = g_pf_enc.ll_ex[idx], eM = g_pf_enc.ml_ex[idx], eO = g_pf_enc.of_ex[idx];
                g_pf_enc.ex_bits[k] = (uint64_t)g_pf_enc.ll_ev[idx] |
                                      ((uint64_t)g_pf_enc.ml_ev[idx] << eL) |
                                      ((uint64_t)g_pf_enc.of_ev[idx] << (eL + eM));
                g_pf_enc.ex_nb[k]   = (uint8_t)(eL + eM + eO);
            }
            init_ll[m] = sL;
            init_ml[m] = sM;
            init_of[m] = sO;

            paca_bitwriter_t bw;
            paca_bw_init(&bw, lp + tot_lane_bytes, lcap - tot_lane_bytes);
            uint64_t tbits = 0;
            for (size_t k = 0; k < cnt; k++) {
                paca_bw_put(&bw, g_pf_enc.tans_bits[k], g_pf_enc.tans_nb[k]);
                paca_bw_put64(&bw, g_pf_enc.ex_bits[k], g_pf_enc.ex_nb[k]);
                tbits += (uint64_t)g_pf_enc.tans_nb[k] + (uint64_t)g_pf_enc.ex_nb[k];
            }
            size_t lb = paca_bw_finish(&bw);
            if (bw.overflow) return PACA_ERROR;
            lane_bits[m]  = tbits;
            lane_bytes[m] = lb;
            tot_lane_bytes += lb;
        }
    }

    /* Assemble final block payload */
    size_t opos = 0;
    bool allow_hist = (hist_len > 0u && (trans_id == PACA_TRANS_ID ||
                                         trans_id == PACA_TRANS_ARM64_BCJ ||
                                         trans_id == PACA_TRANS_X86_BCJ));
    uint8_t blk_hdr = (uint8_t)(
        PF_BLK_FAST_LZ |
        ((trans_id & 7u) << 3) |
        (allow_hist ? PACA_BLK_FLAG_HISTORY : 0u)
    );
    if (1u + trans_hdr_len + 64u + best_lit_sz + tot_lane_bytes > dst_cap) return PACA_ERROR;

    dst[opos++] = blk_hdr;
    if (trans_hdr_len > 0u) {
        memcpy(dst + opos, trans_hdr, trans_hdr_len);
        opos += trans_hdr_len;
    }

    uint8_t lz_flags = lit_mode;
    if (nseq > 0u) {
        lz_flags |= (uint8_t)((t_ll.mode & 3u) << 2);
        lz_flags |= (uint8_t)((t_ml.mode & 3u) << 4);
        lz_flags |= (uint8_t)((t_of.mode & 3u) << 6);
    }
    dst[opos++] = lz_flags;

    #define W_VAR(V) do { \
        size_t _w = paca_uvarint_write(dst + opos, dst_cap - opos, (uint64_t)(V)); \
        if (!_w) return PACA_ERROR; \
        opos += _w; \
    } while (0)

    W_VAR(nseq);
    W_VAR(tail_ll);
    W_VAR(n_lits);

    if (opos + best_lit_sz > dst_cap) return PACA_ERROR;
    memcpy(dst + opos, lit_best_buf, best_lit_sz);
    opos += best_lit_sz;

    if (nseq > 0u) {
        size_t c = pf_write_seq_tbl(&t_ll, dst + opos, dst_cap - opos);
        if (c == PACA_ERROR) return PACA_ERROR; opos += c;
        c = pf_write_seq_tbl(&t_ml, dst + opos, dst_cap - opos);
        if (c == PACA_ERROR) return PACA_ERROR; opos += c;
        c = pf_write_seq_tbl(&t_of, dst + opos, dst_cap - opos);
        if (c == PACA_ERROR) return PACA_ERROR; opos += c;

        if (opos + 24u > dst_cap) return PACA_ERROR;
        for (int m = 0; m < 4; m++) { paca_write_le16(dst + opos, init_ll[m]); opos += 2u; }
        for (int m = 0; m < 4; m++) { paca_write_le16(dst + opos, init_ml[m]); opos += 2u; }
        for (int m = 0; m < 4; m++) { paca_write_le16(dst + opos, init_of[m]); opos += 2u; }

        for (int m = 0; m < 4; m++) W_VAR(lane_bits[m]);

        if (opos + tot_lane_bytes > dst_cap) return PACA_ERROR;
        memcpy(dst + opos, g_pf_enc.lane_out, tot_lane_bytes);
        opos += tot_lane_bytes;
    }
    #undef W_VAR
    return opos;
}

size_t pf_lz_compress_block(pf_mf_ctx_t *mf,
                            const uint8_t *win_base, size_t hist_len, size_t len,
                            int level, uint8_t trans_id,
                            const uint8_t *trans_hdr, size_t trans_hdr_len,
                            pf_reuse_t *reuse,
                            uint8_t *dst, size_t dst_cap) {
    if (len == 0u || !mf || !pf_ensure_enc_scr(len)) return PACA_ERROR;
    const uint8_t *data = win_base + hist_len;
    uint32_t tail_ll = 0;
    size_t nseq = pf_mf_parse_block(mf, win_base, hist_len, len, level, g_pf_enc.seqs, &tail_ll);
    return pf_lz_encode_seqs(data, hist_len, g_pf_enc.seqs, nseq, tail_ll,
                             level, trans_id, trans_hdr, trans_hdr_len, reuse, dst, dst_cap);
}

size_t pf_lz_compress_block_dp(struct paca_mf_ctx *v3_mf,
                               const uint8_t *win_base, size_t hist_len, size_t len,
                               int level, uint8_t trans_id,
                               const uint8_t *trans_hdr, size_t trans_hdr_len,
                               pf_reuse_t *reuse,
                               uint8_t *dst, size_t dst_cap) {
    if (len == 0u || !v3_mf || !pf_ensure_enc_scr(len)) return PACA_ERROR;
    const uint8_t *data = win_base + hist_len;
    size_t nseq_cap = len / 2u + 128u;
    paca_mf_seq_t *mseqs = (paca_mf_seq_t *)malloc(nseq_cap * sizeof(paca_mf_seq_t));
    if (!mseqs) return PACA_ERROR;
    uint32_t tail_ll = 0;
    int dummy_dlt = 0;
    size_t nseq = paca_mf_parse_block(v3_mf, win_base, hist_len, len, 9, false, mseqs, &tail_ll, &dummy_dlt);
    uint32_t rep[4] = {1u, 4u, 8u, 16u};
    pf_mf_seq_t *seqs = g_pf_enc.seqs;
    for (size_t s = 0; s < nseq; s++) {
        uint32_t d = mseqs[s].dist;
        int8_t ridx = -1;
        for (int r = 0; r < 4; r++) {
            if (rep[r] == d) { ridx = (int8_t)r; break; }
        }
        uint32_t r0 = rep[0], r1 = rep[1], r2 = rep[2];
        if (ridx == 0) {}
        else if (ridx == 1) { rep[0] = r1; rep[1] = r0; }
        else if (ridx == 2) { rep[0] = r2; rep[1] = r0; rep[2] = r1; }
        else { rep[0] = d; rep[1] = r0; rep[2] = r1; rep[3] = r2; }
        seqs[s].ll      = mseqs[s].ll;
        seqs[s].ml      = mseqs[s].ml;
        seqs[s].dist    = d;
        seqs[s].rep_idx = ridx;
    }
    free(mseqs);
    return pf_lz_encode_seqs(data, hist_len, seqs, nseq, tail_ll,
                             level, trans_id, trans_hdr, trans_hdr_len, reuse, dst, dst_cap);
}

/* ============================================================================
 * Upgraded O0 8-Way Literal Decoder (Uses 64-bit STR X ARM64 Micro-JIT!)
 * ============================================================================ */

static size_t pf_decode_o0_lits_fast(const uint8_t *src, size_t src_len,
                                     paca_tans_o0_cache_t *cache,
                                     uint8_t *out, size_t out_len) {
    pf_jit_tans8_o0_fn_t jit_fn = pf_jit_get_tans8_o0();
    if (!jit_fn || out_len < 64u || src_len < 24u) {
        return paca_tans_decode_o0_cached(src, src_len, 256u, cache, out, out_len);
    }
    uint8_t mode = src[0];
    if (mode != 2u && mode != 3u && mode != 4u) {
        return paca_tans_decode_o0_cached(src, src_len, 256u, cache, out, out_len);
    }

    size_t pos = 1u;
    int table_log;
    static PACA_THREAD_LOCAL PACA_ALIGN(64) uint32_t loc_lut[1024];
    uint32_t *lut = cache ? cache->dec_lut : loc_lut;

    if (mode == 4u) {
        if (!cache || !cache->valid || cache->max_sym != 256u) return PACA_ERROR;
        table_log = cache->table_log;
        if (pos + 16u > src_len) return PACA_ERROR;
    } else {
        table_log = (mode == 2u) ? 10 : 9;
        if (src_len < 3u) return PACA_ERROR;
        uint16_t tb = paca_read_le16(src + pos); pos += 2u;
        if (pos + tb + 16u > src_len) return PACA_ERROR;
        paca_bitreader_t br;
        paca_br_init(&br, src + pos, tb);
        if (!paca_tans_read_dec_lut(&br, 256u, table_log, NULL, lut)) return PACA_ERROR;
        if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;
        pos += tb;
        if (cache) {
            cache->valid     = true;
            cache->table_log = table_log;
            cache->max_sym   = 256u;
        }
    }

    uint32_t M = 1u << table_log;
    uint32_t st[8];
    for (int m = 0; m < 8; m++) {
        st[m] = paca_read_le16(src + pos); pos += 2u;
        if (st[m] >= M) return PACA_ERROR;
    }

    uint64_t lane_bits[8], bp[8], end_bp[8];
    size_t tot_pay = 0;
    for (int m = 0; m < 8; m++) {
        size_t r = paca_uvarint_read(src + pos, src_len - pos, &lane_bits[m]);
        if (!r) return PACA_ERROR;
        pos += r;
        if (lane_bits[m] > (uint64_t)(out_len + 8u) * (uint64_t)table_log) return PACA_ERROR;
        size_t lb = (size_t)((lane_bits[m] + 7u) >> 3);
        bp[m] = (uint64_t)tot_pay << 3;
        end_bp[m] = bp[m] + lane_bits[m];
        tot_pay += lb;
        if (pos + tot_pay > src_len) return PACA_ERROR;
    }

    const uint8_t *pay = src + pos;
    pos += tot_pay;

    const size_t avail = (size_t)((src + src_len) - pay);
    const uint64_t safe_lim = (avail >= 4u) ? ((uint64_t)(avail - 4u) << 3) : 0ULL;

    size_t groups = out_len >> 3;
    size_t rem    = out_len & 7u;
    size_t done   = 0;

    while (done < groups) {
        uint64_t max_bp = bp[0];
        for (int m = 1; m < 8; m++) if (bp[m] > max_bp) max_bp = bp[m];
        if (max_bp >= safe_lim) break;
        size_t k = (size_t)((safe_lim - max_bp) / (uint64_t)table_log);
        if (k == 0u) break;
        if (k > groups - done) k = groups - done;
        jit_fn(st, bp, pay, out + done * 8u, k, lut);
        done += k;
    }

    for (; done < groups; done++) {
        uint8_t *op = out + done * 8u;
        for (int m = 0; m < 8; m++) {
            if (!paca_tans_dec_step_safe_pub(lut, &st[m], &bp[m], end_bp[m], pay, tot_pay, &op[m])) {
                return PACA_ERROR;
            }
        }
    }
    for (size_t t = 0; t < rem; t++) {
        if (!paca_tans_dec_step_safe_pub(lut, &st[t], &bp[t], end_bp[t], pay, tot_pay, &out[groups * 8u + t])) {
            return PACA_ERROR;
        }
    }
    for (int m = 0; m < 8; m++) {
        if (bp[m] != end_bp[m] || st[m] != 0u) return PACA_ERROR;
        if (lane_bits[m] > 0u && !paca_tans_check_zero_pad_pub(pay, end_bp[m])) return PACA_ERROR;
    }
    return pos;
}

/* ============================================================================
 * Safe Single-Sequence Step (For Last Few Sequences Near End of Buffer!)
 * ============================================================================ */

static inline bool pf_read_bits_safe(const uint8_t *pay, size_t pay_len,
                                     uint64_t *bp, uint64_t end_bp,
                                     uint32_t nb, uint32_t *out_v) {
    if (nb == 0u) { *out_v = 0u; return true; }
    if (*bp + nb > end_bp) return false;
    uint64_t byte_off = *bp >> 3;
    uint32_t bit_off  = (uint32_t)(*bp & 7u);
    uint64_t w = 0;
    size_t avail = (byte_off < pay_len) ? (pay_len - (size_t)byte_off) : 0u;
    size_t to_cp = (avail >= 8u) ? 8u : avail;
    if (to_cp > 0u) memcpy(&w, pay + byte_off, to_cp);
    w >>= bit_off;
    *out_v = (uint32_t)(w & ((1ULL << nb) - 1ULL));
    *bp += nb;
    return true;
}

static bool pf_seq_step_safe(pf_seq4_ctx_t *ctx, int m, uint64_t end_bp, size_t pay_len,
                             pf_tile_seq_t *out) {
    uint64_t eL = ctx->lut_ll[ctx->s_ll[m]];
    uint64_t eM = ctx->lut_ml[ctx->s_ml[m]];
    uint64_t eO = ctx->lut_of[ctx->s_of[m]];

    uint32_t vL = 0, vM = 0, vO = 0;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)(eL & 15u), &vL)) return false;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)(eM & 15u), &vM)) return false;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)(eO & 15u), &vO)) return false;

    ctx->s_ll[m] = (uint32_t)((eL >> 9) & 1023u) + vL;
    ctx->s_ml[m] = (uint32_t)((eM >> 9) & 1023u) + vM;
    ctx->s_of[m] = (uint32_t)((eO >> 9) & 1023u) + vO;

    uint32_t evL = 0, evM = 0, evO = 0;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)((eL >> 4) & 31u), &evL)) return false;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)((eM >> 4) & 31u), &evM)) return false;
    if (!pf_read_bits_safe(ctx->pay, pay_len, &ctx->bp[m], end_bp, (uint32_t)((eO >> 4) & 31u), &evO)) return false;

    out->ll   = (uint32_t)(eL >> 32) + evL;
    out->ml   = (uint32_t)(eM >> 32) + evM;
    out->dist = (uint32_t)(eO >> 32) + evO;
    out->rc   = (uint32_t)((eO >> 19) & 7u);
    return true;
}

/* ============================================================================
 * Branchless NEON 16-Byte Wildcopy + Short-Distance Repeat Tables
 * ============================================================================ */

#if PACA_USE_NEON
static const PACA_ALIGN(64) uint8_t kPfRepeatTbl[17][16] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1},
    {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0},
    {0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3},
    {0,1,2,3,4,0,1,2,3,4,0,1,2,3,4,0},
    {0,1,2,3,4,5,0,1,2,3,4,5,0,1,2,3},
    {0,1,2,3,4,5,6,0,1,2,3,4,5,6,0,1},
    {0,1,2,3,4,5,6,7,0,1,2,3,4,5,6,7},
    {0,1,2,3,4,5,6,7,8,0,1,2,3,4,5,6},
    {0,1,2,3,4,5,6,7,8,9,0,1,2,3,4,5},
    {0,1,2,3,4,5,6,7,8,9,10,0,1,2,3,4},
    {0,1,2,3,4,5,6,7,8,9,10,11,0,1,2,3},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,0,1,2},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,0,1},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,0},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
};
static const uint8_t kPfRepeatStep[16] = {
    0, 16, 16, 15, 16, 15, 12, 14, 16, 9, 10, 11, 12, 13, 14, 15
};

static inline void pf_wildcopy16(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t i = 0;
    do {
        vst1q_u8(dst + i, vld1q_u8(src + i));
        i += 16u;
    } while (i < len);
}
#endif

/* ============================================================================
 * Fast Pre-Validated Tile Executor (ZERO Per-Sequence Bounds Checks!)
 * ============================================================================ */

PACA_NOINLINE
static bool pf_exec_tile_fast(pf_tile_seq_t * restrict tile, uint32_t cnt,
                              uint32_t rep[4],
                              const uint8_t **io_lit_p, const uint8_t *lit_e,
                              uint8_t * restrict out, size_t *io_pos,
                              size_t hist_avail, size_t raw_len) {
    /* Pass 1: Branchless 4-Rep MTF + match_pos + Whole-Tile Bounds Pre-Validation! */
    uint32_t r0 = rep[0], r1 = rep[1], r2 = rep[2], r3 = rep[3];
    size_t cpos = *io_pos;
    size_t tile_lits = 0;
    uint32_t bad = 0u;

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t rc   = tile[i].rc;
        uint32_t dnew = tile[i].dist;

        uint32_t d01  = (rc & 1u) ? r1 : r0;
        uint32_t d23  = (rc & 1u) ? r3 : r2;
        uint32_t drep = (rc & 2u) ? d23 : d01;
        uint32_t dist = (rc >= 4u) ? dnew : drep;

        uint32_t nr1 = (rc == 0u) ? r1 : r0;
        uint32_t nr2 = (rc <= 1u) ? r2 : r1;
        uint32_t nr3 = (rc <= 2u) ? r3 : r2;
        r0 = dist; r1 = nr1; r2 = nr2; r3 = nr3;

        tile_lits += ll;
        cpos += ll;
        bad |= (uint32_t)(dist == 0u) | (uint32_t)(dist > hist_avail + cpos) | (uint32_t)(cpos > raw_len);
        tile[i].dist = dist;
        tile[i].rc   = (uint32_t)cpos; /* match_pos */
        cpos += ml;
        bad |= (uint32_t)(cpos > raw_len);
    }

    rep[0] = r0; rep[1] = r1; rep[2] = r2; rep[3] = r3;
    const uint8_t *lit_p = *io_lit_p;
    if (__builtin_expect(bad != 0u || tile_lits > (size_t)(lit_e - lit_p), 0)) return false;

    /* Pass 2: Unchecked Fast-Path NEON LZ Execution + 12-Ahead Software Prefetch! */
    size_t pos = *io_pos;

#if PACA_USE_NEON
    const size_t fast_lim = (raw_len > 32u) ? (raw_len - 32u) : 0u;
    if (__builtin_expect(cpos <= fast_lim, 1)) {
        for (uint32_t i = 0; i < cnt; i++) {
            if (i + 12u < cnt) {
                paca_prefetch(out + (ptrdiff_t)tile[i + 12u].rc - (ptrdiff_t)tile[i + 12u].dist);
            }
            uint32_t ll   = tile[i].ll;
            uint32_t ml   = tile[i].ml;
            uint32_t dist = tile[i].dist;

            /* Unconditional 16B literal copy (ZERO ll==0 branch mispredict!) */
            vst1q_u8(out + pos, vld1q_u8(lit_p));
            if (__builtin_expect(ll > 16u, 0)) {
                pf_wildcopy16(out + pos + 16u, lit_p + 16u, ll - 16u);
            }
            lit_p += ll;
            pos   += ll;

            uint8_t *dst_m = out + pos;
            const uint8_t *src_m = dst_m - dist;
            if (__builtin_expect(dist >= 16u, 1)) {
                vst1q_u8(dst_m, vld1q_u8(src_m));
                if (__builtin_expect(ml > 16u, 0)) {
                    pf_wildcopy16(dst_m + 16u, src_m + 16u, ml - 16u);
                }
            } else {
                uint8x16_t pat = vqtbl1q_u8(vld1q_u8(src_m), vld1q_u8(kPfRepeatTbl[dist]));
                vst1q_u8(dst_m, pat);
                if (__builtin_expect(ml > 16u, 0)) {
                    uint32_t step = kPfRepeatStep[dist];
                    uint32_t done = step;
                    do {
                        vst1q_u8(dst_m + done, pat);
                        done += step;
                    } while (done < ml);
                }
            }
            pos += ml;
        }
        *io_lit_p = lit_p;
        *io_pos   = pos;
        return true;
    }
#endif

    /* Tail / safe path (near end of block within last 32 bytes) */
    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t ll   = tile[i].ll;
        uint32_t ml   = tile[i].ml;
        uint32_t dist = tile[i].dist;
        if (ll > 0u) {
            memcpy(out + pos, lit_p, ll);
            lit_p += ll;
            pos   += ll;
        }
        uint8_t *dst_m = out + pos;
        const uint8_t *src_m = dst_m - dist;
        if (dist == 1u)       memset(dst_m, src_m[0], ml);
        else if (dist >= ml)  memcpy(dst_m, src_m, ml);
        else                  for (uint32_t k = 0; k < ml; k++) dst_m[k] = src_m[k];
        pos += ml;
    }
    *io_lit_p = lit_p;
    *io_pos   = pos;
    return true;
}

/* ============================================================================
 * Fast Block Decompression (PF_BLK_FAST_LZ — Register-Fused Micro-JIT!)
 * ============================================================================ */

size_t pf_lz_decompress_block(const uint8_t *src, size_t src_len,
                              uint8_t blk_hdr,
                              pf_reuse_t *reuse,
                              uint8_t *out, size_t hist_avail, size_t raw_len) {
    (void)blk_hdr;
    if (src_len < 4u) return PACA_ERROR;
    size_t spos = 0;

    uint8_t lz_flags = src[spos++];
    uint8_t lit_mode = lz_flags & 3u;
    if (lit_mode > 1u) return PACA_ERROR;
    uint8_t m_ll = (lz_flags >> 2) & 3u;
    uint8_t m_ml = (lz_flags >> 4) & 3u;
    uint8_t m_of = (lz_flags >> 6) & 3u;

    #define R_VAR(OUT) do { \
        uint64_t _v = 0; \
        size_t _r = paca_uvarint_read(src + spos, src_len - spos, &_v); \
        if (!_r) return PACA_ERROR; \
        spos += _r; \
        (OUT) = _v; \
    } while (0)

    uint64_t v_nseq, v_tail, v_nlits;
    R_VAR(v_nseq);
    R_VAR(v_tail);
    R_VAR(v_nlits);
    if (v_nseq > raw_len / 2u + 1u || v_tail > raw_len || v_nlits > raw_len) return PACA_ERROR;
    uint32_t nseq    = (uint32_t)v_nseq;
    uint32_t tail_ll = (uint32_t)v_tail;
    uint32_t n_lits  = (uint32_t)v_nlits;

    uint8_t *lit_buf = pf_get_dec_lit(n_lits + 32u);
    if (!lit_buf) return PACA_ERROR;

    /* 1. Decode literals directly into compact L1/L2 buffer */
    if (lit_mode == 0u) {
        size_t c = pf_decode_o0_lits_fast(src + spos, src_len - spos,
                                          reuse ? &reuse->lit_o0 : NULL, lit_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
    } else {
        size_t c = paca_tans_decode_o1_cached(src + spos, src_len - spos,
                                              reuse ? &reuse->lit_o1 : NULL, lit_buf, n_lits);
        if (c == PACA_ERROR) return PACA_ERROR;
        spos += c;
    }
    /* Pad 16 zero bytes past lit_buf so unconditional 16B NEON loads never read uninitialized memory */
    memset(lit_buf + n_lits, 0, 16u);

    const uint8_t *lit_p = lit_buf;
    const uint8_t *lit_e = lit_buf + n_lits;
    size_t pos = 0;

    if (nseq > 0u) {
        static PACA_THREAD_LOCAL PACA_ALIGN(64) uint64_t loc_ll[512];
        static PACA_THREAD_LOCAL PACA_ALIGN(64) uint64_t loc_ml[512];
        static PACA_THREAD_LOCAL PACA_ALIGN(64) uint64_t loc_of[1024];

        uint64_t *lut_ll = (reuse && m_ll != 0u) ? reuse->seq_ll.dec_lut64 : loc_ll;
        uint64_t *lut_ml = (reuse && m_ml != 0u) ? reuse->seq_ml.dec_lut64 : loc_ml;
        uint64_t *lut_of = (reuse && m_of != 0u) ? reuse->seq_of.dec_lut64 : loc_of;

        size_t c = pf_read_seq_tbl(src + spos, src_len - spos, m_ll, PACA_LEN_BINS, PF_LL_LOG,
                                   0, reuse ? &reuse->seq_ll : NULL, lut_ll);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        c = pf_read_seq_tbl(src + spos, src_len - spos, m_ml, PACA_LEN_BINS, PF_ML_LOG,
                            1, reuse ? &reuse->seq_ml : NULL, lut_ml);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        c = pf_read_seq_tbl(src + spos, src_len - spos, m_of, PF_OFF_BINS, PF_OF_LOG,
                            2, reuse ? &reuse->seq_of : NULL, lut_of);
        if (c == PACA_ERROR) return PACA_ERROR; spos += c;

        if (spos + 24u > src_len) return PACA_ERROR;
        pf_seq4_ctx_t sctx;
        for (int m = 0; m < 4; m++) {
            sctx.s_ll[m] = paca_read_le16(src + spos); spos += 2u;
            if (sctx.s_ll[m] >= (1u << PF_LL_LOG)) return PACA_ERROR;
            if (m_ll == 0u && sctx.s_ll[m] != 0u) return PACA_ERROR;
        }
        for (int m = 0; m < 4; m++) {
            sctx.s_ml[m] = paca_read_le16(src + spos); spos += 2u;
            if (sctx.s_ml[m] >= (1u << PF_ML_LOG)) return PACA_ERROR;
            if (m_ml == 0u && sctx.s_ml[m] != 0u) return PACA_ERROR;
        }
        for (int m = 0; m < 4; m++) {
            sctx.s_of[m] = paca_read_le16(src + spos); spos += 2u;
            if (sctx.s_of[m] >= (1u << PF_OF_LOG)) return PACA_ERROR;
            if (m_of == 0u && sctx.s_of[m] != 0u) return PACA_ERROR;
        }

        uint64_t lane_bits[4], end_bp[4];
        size_t tot_pay = 0;
        for (int m = 0; m < 4; m++) {
            R_VAR(lane_bits[m]);
            size_t cnt_m = (nseq > (size_t)m) ? ((nseq - (size_t)m + 3u) >> 2) : 0u;
            if (lane_bits[m] > (uint64_t)cnt_m * 96ULL) return PACA_ERROR;
            size_t lb = (size_t)((lane_bits[m] + 7u) >> 3);
            sctx.bp[m] = (uint64_t)tot_pay << 3;
            end_bp[m]  = sctx.bp[m] + lane_bits[m];
            tot_pay   += lb;
            if (spos + tot_pay > src_len) return PACA_ERROR;
        }
        if (spos + tot_pay != src_len) return PACA_ERROR;

        sctx.lut_ll = lut_ll;
        sctx.lut_ml = lut_ml;
        sctx.lut_of = lut_of;
        sctx.pay    = src + spos;

        const size_t avail = tot_pay;
        const uint64_t safe_lim = (avail >= 16u) ? ((uint64_t)(avail - 16u) << 3) : 0ULL;

        pf_jit_seq4_fn_t jit_seq4 = pf_jit_get_seq4();
        uint32_t rep[4] = {1u, 4u, 8u, 16u};
        pf_tile_seq_t tile[PF_TILE_SEQS];

        size_t groups = nseq >> 2;
        size_t rem    = nseq & 3u;
        size_t g_done = 0;

        /* 2. L1-Resident 256-Sequence Tiled Fused Decode + NEON LZ Execution! */
        while (g_done < groups) {
            size_t batch = groups - g_done;
            if (batch > (PF_TILE_SEQS >> 2)) batch = (PF_TILE_SEQS >> 2);

            uint64_t max_bp = sctx.bp[0];
            if (sctx.bp[1] > max_bp) max_bp = sctx.bp[1];
            if (sctx.bp[2] > max_bp) max_bp = sctx.bp[2];
            if (sctx.bp[3] > max_bp) max_bp = sctx.bp[3];

            size_t k_jit = 0;
            if (max_bp < safe_lim) {
                k_jit = (size_t)((safe_lim - max_bp) / 88ULL);
                if (k_jit > batch) k_jit = batch;
            }

            if (__builtin_expect(k_jit > 0u, 1)) {
                jit_seq4(&sctx, tile, k_jit);
                /* Check no lane overran its own end_bp (malicious stream guard) */
                if (__builtin_expect(sctx.bp[0] > end_bp[0] || sctx.bp[1] > end_bp[1] ||
                                     sctx.bp[2] > end_bp[2] || sctx.bp[3] > end_bp[3], 0)) {
                    return PACA_ERROR;
                }
                if (!pf_exec_tile_fast(tile, (uint32_t)(k_jit << 2), rep,
                                       &lit_p, lit_e, out, &pos, hist_avail, raw_len)) {
                    return PACA_ERROR;
                }
                g_done += k_jit;
            } else {
                /* Safe scalar decode for the last few groups near EOF */
                uint32_t cnt = 0;
                for (size_t g = 0; g < batch; g++) {
                    for (int m = 0; m < 4; m++) {
                        if (!pf_seq_step_safe(&sctx, m, end_bp[m], tot_pay, &tile[cnt++])) {
                            return PACA_ERROR;
                        }
                    }
                }
                if (!pf_exec_tile_fast(tile, cnt, rep,
                                       &lit_p, lit_e, out, &pos, hist_avail, raw_len)) {
                    return PACA_ERROR;
                }
                g_done += batch;
            }
        }

        if (rem > 0u) {
            for (size_t m = 0; m < rem; m++) {
                if (!pf_seq_step_safe(&sctx, (int)m, end_bp[m], tot_pay, &tile[m])) {
                    return PACA_ERROR;
                }
            }
            if (!pf_exec_tile_fast(tile, (uint32_t)rem, rep,
                                   &lit_p, lit_e, out, &pos, hist_avail, raw_len)) {
                return PACA_ERROR;
            }
        }

        /* Strict canonical EOF check on all 4 lanes & all 12 states */
        for (int m = 0; m < 4; m++) {
            if (sctx.bp[m] != end_bp[m] ||
                sctx.s_ll[m] != 0u || sctx.s_ml[m] != 0u || sctx.s_of[m] != 0u) {
                return PACA_ERROR;
            }
            if (lane_bits[m] > 0u && !paca_tans_check_zero_pad_pub(sctx.pay, end_bp[m])) {
                return PACA_ERROR;
            }
        }
    } else {
        if ((lz_flags & ~3u) != 0u || spos != src_len) return PACA_ERROR;
    }
    #undef R_VAR

    if (tail_ll > 0u) {
        if (tail_ll > raw_len - pos || (size_t)(lit_e - lit_p) < tail_ll) return PACA_ERROR;
        memcpy(out + pos, lit_p, tail_ll);
        lit_p += tail_ll;
        pos   += tail_ll;
    }

    if (pos != raw_len || lit_p != lit_e) return PACA_ERROR;
    return 0u;
}
