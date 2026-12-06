#include "paca_internal.h"

#include <stdlib.h>
#include <string.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

/* ============================================================================
 * PACA v4 Ultra-BWT Engine (Frontier B):
 *   100%-Learned Implicit-Space XWRT + Single-Block Reversed SA-IS BWT
 *   + 16-Chain Parallel Forward-Writing LF + 8-Slice Lockstep Binary-S3 rANS
 *
 * 100% Portable C11 (with optional NEON fast paths), 100% Thread-Safe,
 * 100% Bounds-Checked on every read/write/state!
 * ============================================================================ */

#define UB_PBITS    12u
#define UB_PSCALE   (1u << UB_PBITS)
#define UB_PMASK    (UB_PSCALE - 1u)
#define UB_RANS_L   (1u << 16)

typedef struct { uint16_t pf, ps; } ub_bprob_t;

static inline void ub_bprob_init(ub_bprob_t *bp) {
    bp->pf = 2048u;
    bp->ps = 2048u;
}

typedef struct { uint16_t start, freq; } ub_bsym_t;
typedef struct { ub_bsym_t *buf; size_t len, cap; bool oom; } ub_bvec_t;

static inline void ub_bv_bit(ub_bvec_t *v, ub_bprob_t *bp, uint32_t bit, int rf, int rs) {
    if (__builtin_expect(v->len == v->cap, 0)) {
        size_t ncap = v->cap ? (v->cap * 2u) : 65536u;
        ub_bsym_t *nb = (ub_bsym_t *)realloc(v->buf, ncap * sizeof(ub_bsym_t));
        if (!nb) { v->oom = true; return; }
        v->buf = nb;
        v->cap = ncap;
    }
    uint32_t p1 = ((uint32_t)bp->pf + (uint32_t)bp->ps) >> 1;
    if (p1 < 1u) p1 = 1u;
    if (p1 > 4095u) p1 = 4095u;
    v->buf[v->len].start = bit ? 0u : (uint16_t)p1;
    v->buf[v->len].freq  = bit ? (uint16_t)p1 : (uint16_t)(UB_PSCALE - p1);
    v->len++;
    uint32_t pf = bp->pf, ps = bp->ps;
    bp->pf = (uint16_t)(bit ? (pf + ((4095u - pf) >> rf)) : (pf - ((pf - 1u) >> rf)));
    bp->ps = (uint16_t)(bit ? (ps + ((4095u - ps) >> rs)) : (ps - ((ps - 1u) >> rs)));
}

static size_t ub_bv_flush(const ub_bvec_t *v, uint8_t *dst, size_t dst_cap) {
    if (v->oom) return 0;
    size_t wcap = v->len + 1024u;
    uint16_t *wbuf = (uint16_t *)malloc(wcap * sizeof(uint16_t));
    if (!wbuf) return 0;
    uint16_t *end = wbuf + wcap;
    uint16_t *ptr = end;
    uint32_t st = UB_RANS_L;
    for (ptrdiff_t i = (ptrdiff_t)v->len - 1; i >= 0; i--) {
        uint32_t freq  = v->buf[i].freq;
        uint32_t start = v->buf[i].start;
        uint32_t x_max = ((UB_RANS_L >> UB_PBITS) << 16) * freq;
        if (st >= x_max) {
            *(--ptr) = (uint16_t)(st & 0xFFFFu);
            st >>= 16;
        }
        uint32_t q = st / freq;
        st = (q << UB_PBITS) + (st - q * freq) + start;
    }
    *(--ptr) = (uint16_t)(st & 0xFFFFu);
    *(--ptr) = (uint16_t)(st >> 16);
    size_t nwords = (size_t)(end - ptr);
    size_t nbytes = nwords * 2u;
    size_t h = paca_uvarint_write(dst, dst_cap, (uint64_t)nbytes);
    if (h == 0 || h + nbytes > dst_cap) {
        free(wbuf);
        return 0;
    }
    for (size_t k = 0; k < nwords; k++) {
        paca_write_le16(dst + h + k * 2u, ptr[k]);
    }
    free(wbuf);
    return h + nbytes;
}

static inline uint32_t ub_dec_bit(uint32_t *state, const uint8_t **pp, const uint8_t *pend,
                                  bool *err, ub_bprob_t *bp, int rf, int rs) {
    uint32_t x = *state;
    uint32_t p1 = ((uint32_t)bp->pf + (uint32_t)bp->ps) >> 1;
    if (p1 < 1u) p1 = 1u;
    if (p1 > 4095u) p1 = 4095u;
    uint32_t slot  = x & UB_PMASK;
    uint32_t bit   = (slot < p1) ? 1u : 0u;
    uint32_t freq  = bit ? p1 : (UB_PSCALE - p1);
    uint32_t start = bit ? 0u : p1;
    x = freq * (x >> UB_PBITS) + slot - start;
    if (__builtin_expect(x < UB_RANS_L, 0)) {
        if (__builtin_expect(*pp + 2u > pend, 0)) {
            *err = true;
            return 0u;
        }
        x = (x << 16) | (uint32_t)paca_read_le16(*pp);
        *pp += 2u;
    }
    *state = x;
    uint32_t pf = bp->pf, ps = bp->ps;
    bp->pf = (uint16_t)(bit ? (pf + ((4095u - pf) >> rf)) : (pf - ((pf - 1u) >> rf)));
    bp->ps = (uint16_t)(bit ? (ps + ((4095u - ps) >> rs)) : (ps - ((ps - 1u) >> rs)));
    return bit;
}

/* ============================================================================
 * STAGE 1: XWRT-PACA (Implicit-Space + Cap1/CapAll + 100% Learned Dict)
 * ============================================================================ */

#define UB_XWRT_N1B      64u
#define UB_XWRT_B1_BASE  0xC0u
#define UB_XWRT_B1_CNT   60u
#define UB_XWRT_B2_BASE  0x80u
#define UB_XWRT_B2_SPAN  96u
#define UB_XWRT_MAX_TOKS (UB_XWRT_N1B + UB_XWRT_B1_CNT * UB_XWRT_B2_SPAN)
#define UB_XWRT_MAX_TLEN 24u

typedef struct {
    uint32_t n_toks;
    uint32_t n_1b;
    uint8_t  len[UB_XWRT_MAX_TOKS];
    uint8_t  is_word[UB_XWRT_MAX_TOKS];
    PACA_ALIGN(32) uint8_t str[UB_XWRT_MAX_TOKS][UB_XWRT_MAX_TLEN];
} ub_xwrt_dict_t;

typedef struct { uint64_t hash; uint32_t off, cnt; uint8_t len, is_word; } ub_xent_t;

static inline bool ub_is_lo(uint8_t c)    { return c >= 'a' && c <= 'z'; }
static inline bool ub_is_up(uint8_t c)    { return c >= 'A' && c <= 'Z'; }
static inline bool ub_is_alpha(uint8_t c) { return ub_is_lo(c) || ub_is_up(c); }
static inline bool ub_is_tagc(uint8_t c)  {
    return ub_is_alpha(c) || (c >= '0' && c <= '9') || c == '/' || c == ':' || c == '-' || c == '_';
}

static inline uint64_t ub_fnv1a(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline size_t ub_xscan_token(const uint8_t *buf, size_t len, size_t pos,
                                    uint8_t folded[UB_XWRT_MAX_TLEN],
                                    int *cap_mode, uint8_t *out_is_word) {
    *cap_mode = 0;
    *out_is_word = 0;
    uint8_t c = buf[pos];
    if (ub_is_alpha(c)) {
        size_t j = pos + 1u;
        while (j < len && j - pos < UB_XWRT_MAX_TLEN && ub_is_alpha(buf[j])) j++;
        size_t n = j - pos;
        if (n >= 2u) {
            bool all_lo = true, first_up_rest_lo = ub_is_up(c), all_up = ub_is_up(c);
            for (size_t k = 0; k < n; k++) {
                uint8_t b = buf[pos + k];
                if (ub_is_up(b)) all_lo = false;
                if (ub_is_lo(b)) all_up = false;
                if (k > 0 && ub_is_up(b)) first_up_rest_lo = false;
            }
            if (all_lo) {
                memcpy(folded, buf + pos, n);
                *cap_mode = 0; *out_is_word = 1; return n;
            } else if (first_up_rest_lo) {
                folded[0] = (uint8_t)(buf[pos] + 32u);
                memcpy(folded + 1, buf + pos + 1, n - 1u);
                *cap_mode = 1; *out_is_word = 1; return n;
            } else if (all_up) {
                for (size_t k = 0; k < n; k++) folded[k] = (uint8_t)(buf[pos + k] + 32u);
                *cap_mode = 2; *out_is_word = 1; return n;
            }
            return 0;
        }
        return 0;
    }
    if (c == '<' && pos + 3u < len && ub_is_tagc(buf[pos + 1u])) {
        size_t j = pos + 2u;
        while (j < len && j - pos < UB_XWRT_MAX_TLEN && ub_is_tagc(buf[j])) j++;
        if (j < len && (buf[j] == '>' || buf[j] == ' ') && j + 1u - pos <= UB_XWRT_MAX_TLEN) {
            size_t n = j + 1u - pos;
            memcpy(folded, buf + pos, n);
            return n;
        }
    }
    if (c == '&' && pos + 3u < len && ub_is_alpha(buf[pos + 1u])) {
        size_t j = pos + 2u;
        while (j < len && j - pos < 10u && ub_is_alpha(buf[j])) j++;
        if (j < len && buf[j] == ';') {
            size_t n = j + 1u - pos;
            memcpy(folded, buf + pos, n);
            return n;
        }
    }
    if (c == '[' || c == ']' || c == '{' || c == '}' || c == '=' || c == '\'' || c == '"' || c == '\n') {
        if (pos + 2u <= len && buf[pos + 1u] == c) {
            size_t j = pos + 2u;
            while (j < len && j - pos < 6u && buf[j] == c) j++;
            size_t n = j - pos;
            memcpy(folded, buf + pos, n);
            return n;
        }
        if (c == '"' && pos + 3u <= len && (buf[pos + 1u] == ':' || buf[pos + 1u] == ',') && buf[pos + 2u] == ' ') {
            memcpy(folded, buf + pos, 3u);
            return 3u;
        }
        if (c == '\n' && pos + 2u < len && buf[pos + 1u] == ' ') {
            size_t j = pos + 2u;
            while (j < len && j - pos < 12u && buf[j] == ' ') j++;
            if (j - pos >= 3u) {
                size_t n = j - pos;
                memcpy(folded, buf + pos, n);
                return n;
            }
        }
    }
    return 0;
}

typedef struct { uint32_t idx; int64_t score; } ub_xscored_t;

static int ub_cmp_xscore(const void *a, const void *b) {
    const ub_xscored_t *pa = (const ub_xscored_t *)a;
    const ub_xscored_t *pb = (const ub_xscored_t *)b;
    if (pb->score != pa->score) return (pb->score > pa->score) ? 1 : -1;
    return (pa->idx > pb->idx) - (pa->idx < pb->idx);
}

static bool ub_xwrt_train(const uint8_t *buf, size_t len, ub_xwrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
    if (len < 4096u) return false;
    size_t samp_n = (len < 65536u) ? len : 65536u;
    size_t n_asc = 0;
    for (size_t i = 0; i < samp_n; i++) {
        uint8_t c = buf[i];
        if ((c >= 32u && c < 127u) || c == '\n' || c == '\r' || c == '\t') n_asc++;
    }
    if (n_asc * 100u < samp_n * 75u) return false;

    uint32_t ht_bits = (len < 131072u) ? 16u : 20u;
    uint32_t ht_size = 1u << ht_bits;
    uint32_t ht_mask = ht_size - 1u;

    ub_xent_t *ht = (ub_xent_t *)calloc(ht_size, sizeof(ub_xent_t));
    size_t pool_cap = (len < 8u * 1024u * 1024u) ? (len * 2u + 4096u) : (16u * 1024u * 1024u);
    uint8_t *pool = (uint8_t *)malloc(pool_cap);
    if (!ht || !pool) { free(ht); free(pool); return false; }
    size_t pool_used = 0;
    uint32_t n_uniq = 0;

    size_t n_slices = (len <= 32u * 1024u * 1024u) ? 1u : 8u;
    size_t slice_len = (n_slices == 1u) ? len : (4u * 1024u * 1024u);

    uint8_t folded[UB_XWRT_MAX_TLEN];
    for (size_t sl = 0; sl < n_slices; sl++) {
        size_t s0 = (n_slices == 1u) ? 0u : ((len - slice_len) * sl) / (n_slices - 1u);
        size_t s1 = s0 + slice_len;
        for (size_t i = s0; i < s1; ) {
            int cap_m = 0;
            uint8_t isw = 0;
            size_t tlen = ub_xscan_token(buf, s1, i, folded, &cap_m, &isw);
            if (tlen >= 2u) {
                bool ok = true;
                for (size_t k = 0; k < tlen; k++) if (folded[k] >= 0x80u) { ok = false; break; }
                if (ok) {
                    uint64_t h = ub_fnv1a(folded, tlen);
                    uint32_t slot = (uint32_t)h & ht_mask;
                    while (ht[slot].hash) {
                        if (ht[slot].hash == h && ht[slot].len == tlen && ht[slot].is_word == isw &&
                            memcmp(pool + ht[slot].off, folded, tlen) == 0) {
                            ht[slot].cnt++;
                            goto nxt_tok;
                        }
                        slot = (slot + 1u) & ht_mask;
                    }
                    if (n_uniq < (ht_size / 2u) && pool_used + tlen < pool_cap) {
                        ht[slot].hash = h;
                        ht[slot].off = (uint32_t)pool_used;
                        ht[slot].len = (uint8_t)tlen;
                        ht[slot].is_word = isw;
                        ht[slot].cnt = 1u;
                        memcpy(pool + pool_used, folded, tlen);
                        pool_used += tlen;
                        n_uniq++;
                    }
                }
nxt_tok:
                i += tlen;
            } else {
                i++;
            }
        }
    }

    ub_xscored_t *cands = (ub_xscored_t *)malloc((size_t)(n_uniq + 1u) * sizeof(ub_xscored_t));
    if (!cands) { free(ht); free(pool); return false; }
    size_t nc = 0;
    double scale = (double)len / (double)(n_slices * slice_len);
    for (uint32_t s = 0; s < ht_size; s++) {
        if (!ht[s].hash) continue;
        double ec = (double)ht[s].cnt * scale;
        double eff_len = (double)ht[s].len + (ht[s].is_word ? 0.65 : 0.0);
        int64_t sc2 = (int64_t)(ec * (eff_len - 2.0)) - (int64_t)(ht[s].len + 6u);
        int64_t sc1 = (int64_t)(ec * (eff_len - 1.0)) - (int64_t)(ht[s].len + 6u);
        int64_t sc = (ht[s].len == 2u) ? (sc1 > 2500 ? sc1 : sc2) : sc2;
        if (sc >= 64) {
            cands[nc].idx = s;
            cands[nc].score = sc;
            nc++;
        }
    }
    qsort(cands, nc, sizeof(ub_xscored_t), ub_cmp_xscore);

    uint32_t keep = (nc < UB_XWRT_MAX_TOKS) ? (uint32_t)nc : UB_XWRT_MAX_TOKS;
    if (keep < 32u) { free(ht); free(pool); free(cands); return false; }

    dict->n_1b = (keep < UB_XWRT_N1B) ? keep : UB_XWRT_N1B;
    dict->n_toks = keep;
    for (uint32_t k = 0; k < keep; k++) {
        uint32_t s = cands[k].idx;
        dict->len[k] = ht[s].len;
        dict->is_word[k] = ht[s].is_word;
        memset(dict->str[k], 0, UB_XWRT_MAX_TLEN);
        memcpy(dict->str[k], pool + ht[s].off, ht[s].len);
    }
    free(ht);
    free(pool);
    free(cands);
    return true;
}

typedef struct { uint64_t hash; int32_t id; } ub_xeh_t;

static size_t ub_xwrt_encode(const uint8_t *in, size_t len, const ub_xwrt_dict_t *dict, uint8_t *out) {
    const uint32_t HSIZE = 32768u, HMASK = HSIZE - 1u;
    ub_xeh_t *ht = (ub_xeh_t *)calloc(HSIZE, sizeof(ub_xeh_t));
    if (!ht) return 0;
    for (uint32_t id = 0; id < dict->n_toks; id++) {
        uint64_t h = ub_fnv1a(dict->str[id], dict->len[id]);
        uint32_t sl = (uint32_t)h & HMASK;
        while (ht[sl].hash) sl = (sl + 1u) & HMASK;
        ht[sl].hash = h;
        ht[sl].id = (int32_t)id;
    }

    size_t w = 0;
    bool prev_word = false;
    uint8_t folded[UB_XWRT_MAX_TLEN];

    for (size_t i = 0; i < len; ) {
        if (prev_word && in[i] == ' ' && i + 2u < len && ub_is_alpha(in[i + 1u])) {
            int cap_m = 0;
            uint8_t isw = 0;
            size_t tlen = ub_xscan_token(in, len, i + 1u, folded, &cap_m, &isw);
            if (isw && tlen >= 2u) {
                uint64_t h = ub_fnv1a(folded, tlen);
                uint32_t sl = (uint32_t)h & HMASK;
                int32_t found = -1;
                while (ht[sl].hash) {
                    if (ht[sl].hash == h) {
                        int32_t id = ht[sl].id;
                        if (dict->is_word[id] && dict->len[id] == tlen &&
                            memcmp(dict->str[id], folded, tlen) == 0) {
                            found = id;
                            break;
                        }
                    }
                    sl = (sl + 1u) & HMASK;
                }
                if (found >= 0) {
                    if (cap_m == 1) out[w++] = 0xFDu;
                    else if (cap_m == 2) out[w++] = 0xFEu;
                    if ((uint32_t)found < dict->n_1b) {
                        out[w++] = (uint8_t)(0x80u + (uint32_t)found);
                    } else {
                        uint32_t idx2 = (uint32_t)found - dict->n_1b;
                        out[w++] = (uint8_t)(UB_XWRT_B1_BASE + idx2 / UB_XWRT_B2_SPAN);
                        out[w++] = (uint8_t)(UB_XWRT_B2_BASE + idx2 % UB_XWRT_B2_SPAN);
                    }
                    prev_word = true;
                    i += 1u + tlen;
                    continue;
                }
            }
        }

        int cap_m = 0;
        uint8_t isw = 0;
        size_t tlen = ub_xscan_token(in, len, i, folded, &cap_m, &isw);
        if (tlen >= 2u) {
            uint64_t h = ub_fnv1a(folded, tlen);
            uint32_t sl = (uint32_t)h & HMASK;
            int32_t found = -1;
            while (ht[sl].hash) {
                if (ht[sl].hash == h) {
                    int32_t id = ht[sl].id;
                    if (dict->is_word[id] == isw && dict->len[id] == tlen &&
                        memcmp(dict->str[id], folded, tlen) == 0) {
                        found = id;
                        break;
                    }
                }
                sl = (sl + 1u) & HMASK;
            }
            if (found >= 0) {
                if (isw && prev_word) out[w++] = 0xFCu;
                if (cap_m == 1) out[w++] = 0xFDu;
                else if (cap_m == 2) out[w++] = 0xFEu;
                if ((uint32_t)found < dict->n_1b) {
                    out[w++] = (uint8_t)(0x80u + (uint32_t)found);
                } else {
                    uint32_t idx2 = (uint32_t)found - dict->n_1b;
                    out[w++] = (uint8_t)(UB_XWRT_B1_BASE + idx2 / UB_XWRT_B2_SPAN);
                    out[w++] = (uint8_t)(UB_XWRT_B2_BASE + idx2 % UB_XWRT_B2_SPAN);
                }
                prev_word = (isw != 0);
                i += tlen;
                continue;
            }
        }

        uint8_t c = in[i++];
        if (c >= 0x80u) { out[w++] = 0xFFu; out[w++] = c; }
        else            { out[w++] = c; }
        prev_word = false;
    }
    free(ht);
    return w;
}

static size_t ub_xwrt_decode(const uint8_t *in, size_t len, const ub_xwrt_dict_t *dict,
                             uint8_t *out, size_t out_cap) {
    size_t w = 0;
    bool prev_word = false;
    const uint32_t n1 = dict->n_1b;
    const uint32_t nt = dict->n_toks;
    const uint8_t *dlen = dict->len;
    const uint8_t *disw = dict->is_word;
    const uint8_t (*dstr)[UB_XWRT_MAX_TLEN] = dict->str;

    for (size_t i = 0; i < len; ) {
        uint8_t b = in[i++];
        if (__builtin_expect(b < 0x80u, 1)) {
            if (__builtin_expect(w >= out_cap, 0)) return PACA_ERROR;
            out[w++] = b;
            prev_word = false;
        } else if (__builtin_expect(b < 0xFCu, 1)) {
            uint32_t id;
            if (b < UB_XWRT_B1_BASE) {
                id = (uint32_t)(b - 0x80u);
            } else {
                if (__builtin_expect(i >= len, 0)) return PACA_ERROR;
                uint8_t b2 = in[i++];
                if (__builtin_expect(b2 < UB_XWRT_B2_BASE || b2 >= UB_XWRT_B2_BASE + UB_XWRT_B2_SPAN, 0)) {
                    return PACA_ERROR;
                }
                id = n1 + (uint32_t)(b - UB_XWRT_B1_BASE) * UB_XWRT_B2_SPAN + (uint32_t)(b2 - UB_XWRT_B2_BASE);
            }
            if (__builtin_expect(id >= nt, 0)) return PACA_ERROR;
            uint8_t isw = disw[id];
            uint8_t l = dlen[id];
            size_t sp = (prev_word && isw) ? 1u : 0u;
            if (__builtin_expect(w + sp + l > out_cap, 0)) return PACA_ERROR;
            if (sp) out[w++] = ' ';
#if PACA_USE_NEON
            if (__builtin_expect(w + 24u <= out_cap, 1)) {
                vst1q_u8(out + w, vld1q_u8(dstr[id]));
                uint64_t tail;
                memcpy(&tail, dstr[id] + 16, 8);
                memcpy(out + w + 16, &tail, 8);
            } else {
                memcpy(out + w, dstr[id], l);
            }
#else
            memcpy(out + w, dstr[id], l);
#endif
            w += l;
            prev_word = (isw != 0);
        } else if (b == 0xFCu) {
            prev_word = false;
        } else if (b == 0xFDu || b == 0xFEu) {
            if (__builtin_expect(i >= len, 0)) return PACA_ERROR;
            uint8_t nb = in[i++];
            if (__builtin_expect(nb < 0x80u || nb >= 0xFCu, 0)) return PACA_ERROR;
            uint32_t id;
            if (nb < UB_XWRT_B1_BASE) {
                id = (uint32_t)(nb - 0x80u);
            } else {
                if (__builtin_expect(i >= len, 0)) return PACA_ERROR;
                uint8_t b2 = in[i++];
                if (__builtin_expect(b2 < UB_XWRT_B2_BASE || b2 >= UB_XWRT_B2_BASE + UB_XWRT_B2_SPAN, 0)) {
                    return PACA_ERROR;
                }
                id = n1 + (uint32_t)(nb - UB_XWRT_B1_BASE) * UB_XWRT_B2_SPAN + (uint32_t)(b2 - UB_XWRT_B2_BASE);
            }
            if (__builtin_expect(id >= nt, 0)) return PACA_ERROR;
            uint8_t isw = disw[id];
            uint8_t l = dlen[id];
            size_t sp = (prev_word && isw) ? 1u : 0u;
            if (__builtin_expect(l == 0 || w + sp + l > out_cap, 0)) return PACA_ERROR;
            if (sp) out[w++] = ' ';
            memcpy(out + w, dstr[id], l);
            if (b == 0xFDu) {
                out[w] = (uint8_t)(out[w] - 32u);
            } else {
                for (uint8_t k = 0; k < l; k++) out[w + k] = (uint8_t)(out[w + k] - 32u);
            }
            w += l;
            prev_word = (isw != 0);
        } else {
            if (__builtin_expect(i >= len || w >= out_cap, 0)) return PACA_ERROR;
            out[w++] = in[i++];
            prev_word = false;
        }
    }
    return w;
}

static size_t ub_xwrt_pack_dict(const ub_xwrt_dict_t *dict, uint8_t *dst, size_t dst_cap) {
    uint8_t *raw = (uint8_t *)malloc((size_t)dict->n_toks * (UB_XWRT_MAX_TLEN + 2u) + 64u);
    if (!raw) return 0;
    size_t rlen = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        raw[rlen++] = (uint8_t)((dict->len[i] & 0x7Fu) | (dict->is_word[i] ? 0x80u : 0u));
        memcpy(raw + rlen, dict->str[i], dict->len[i]);
        rlen += dict->len[i];
    }
    ub_bprob_t tree[16][256];
    for (int c = 0; c < 16; c++) for (int j = 0; j < 256; j++) ub_bprob_init(&tree[c][j]);
    ub_bvec_t bv;
    memset(&bv, 0, sizeof(bv));
    uint8_t pv = 0;
    for (size_t i = 0; i < rlen; i++) {
        uint8_t ch = raw[i];
        int pc = (pv < 32u) ? 0 : (pv >= 128u ? 1 : (2 + (int)(pv & 13u)));
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            uint32_t bit = (ch >> b) & 1u;
            ub_bv_bit(&bv, &tree[pc][ctx], bit, 4, 6);
            ctx = (ctx << 1) | (int)bit;
        }
        pv = ch;
    }
    size_t p = 0;
    size_t w1 = paca_uvarint_write(dst + p, dst_cap - p, dict->n_toks); if (!w1) goto fail; p += w1;
    size_t w2 = paca_uvarint_write(dst + p, dst_cap - p, dict->n_1b);   if (!w2) goto fail; p += w2;
    size_t w3 = paca_uvarint_write(dst + p, dst_cap - p, rlen);         if (!w3) goto fail; p += w3;
    size_t wf = ub_bv_flush(&bv, dst + p, dst_cap - p);                 if (!wf) goto fail; p += wf;
    free(bv.buf);
    free(raw);
    return p;
fail:
    free(bv.buf);
    free(raw);
    return 0;
}

static size_t ub_xwrt_unpack_dict(const uint8_t *src, size_t src_len, ub_xwrt_dict_t *dict) {
    memset(dict, 0, sizeof(*dict));
    size_t p = 0;
    uint64_t nt = 0, n1 = 0, rlen = 0, cbytes = 0;
    size_t r;
    r = paca_uvarint_read(src + p, src_len - p, &nt);     if (!r) return PACA_ERROR; p += r;
    r = paca_uvarint_read(src + p, src_len - p, &n1);     if (!r) return PACA_ERROR; p += r;
    r = paca_uvarint_read(src + p, src_len - p, &rlen);   if (!r) return PACA_ERROR; p += r;
    r = paca_uvarint_read(src + p, src_len - p, &cbytes); if (!r) return PACA_ERROR; p += r;

    if (nt == 0 || nt > UB_XWRT_MAX_TOKS || n1 > nt || n1 > UB_XWRT_N1B) return PACA_ERROR;
    if (rlen == 0 || rlen > nt * (uint64_t)(UB_XWRT_MAX_TLEN + 1u)) return PACA_ERROR;
    if (cbytes < 4u || (cbytes & 1u) != 0u || cbytes > src_len - p) return PACA_ERROR;

    dict->n_toks = (uint32_t)nt;
    dict->n_1b   = (uint32_t)n1;

    uint8_t *raw = (uint8_t *)malloc((size_t)rlen + 16u);
    if (!raw) return PACA_ERROR;
    ub_bprob_t tree[16][256];
    for (int c = 0; c < 16; c++) for (int j = 0; j < 256; j++) ub_bprob_init(&tree[c][j]);
    const uint8_t *ptr = src + p;
    const uint8_t *pend = ptr + (size_t)cbytes;
    uint32_t st = ((uint32_t)paca_read_le16(ptr) << 16) | (uint32_t)paca_read_le16(ptr + 2u);
    ptr += 4u;
    bool err = false;
    uint8_t pv = 0;
    for (size_t i = 0; i < (size_t)rlen; i++) {
        int pc = (pv < 32u) ? 0 : (pv >= 128u ? 1 : (2 + (int)(pv & 13u)));
        int ctx = 1;
        for (int b = 7; b >= 0; b--) {
            uint32_t bit = ub_dec_bit(&st, &ptr, pend, &err, &tree[pc][ctx], 4, 6);
            ctx = (ctx << 1) | (int)bit;
        }
        if (err) { free(raw); return PACA_ERROR; }
        uint8_t ch = (uint8_t)(ctx & 255);
        raw[i] = ch;
        pv = ch;
    }
    if (err || ptr != pend || st != UB_RANS_L) { free(raw); return PACA_ERROR; }
    p += (size_t)cbytes;

    size_t rp = 0;
    for (uint32_t i = 0; i < dict->n_toks; i++) {
        if (rp >= (size_t)rlen) { free(raw); return PACA_ERROR; }
        uint8_t h = raw[rp++];
        uint8_t tl = h & 0x7Fu;
        if (tl == 0 || tl > UB_XWRT_MAX_TLEN || rp + tl > (size_t)rlen) { free(raw); return PACA_ERROR; }
        dict->len[i] = tl;
        dict->is_word[i] = (h >> 7) & 1u;
        memset(dict->str[i], 0, UB_XWRT_MAX_TLEN);
        memcpy(dict->str[i], raw + rp, tl);
        rp += tl;
    }
    free(raw);
    if (rp != (size_t)rlen) return PACA_ERROR;
    return p;
}

/* ============================================================================
 * STAGE 2: Single-Block Reversed SA-IS BWT + 16-Chain Parallel LF Inverse
 * ============================================================================ */

#define UB_SAIS_IS_LMS(t, i) ((i) > 0 && (t)[i] && !(t)[(i) - 1])

static void ub_sais_get_buckets(const int32_t *s, int32_t *bkt, int32_t n, int32_t K, bool end) {
    memset(bkt, 0, (size_t)K * sizeof(int32_t));
    for (int32_t i = 0; i < n; i++) bkt[s[i]]++;
    int32_t sum = 0;
    for (int32_t i = 0; i < K; i++) {
        sum += bkt[i];
        bkt[i] = end ? sum : (sum - bkt[i]);
    }
}

static void ub_sais_induce_l(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    ub_sais_get_buckets(s, bkt, n, K, false);
    for (int32_t i = 0; i < n; i++) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && !t[j]) SA[bkt[s[j]]++] = j;
    }
}

static void ub_sais_induce_s(const uint8_t *t, int32_t *SA, const int32_t *s, int32_t *bkt, int32_t n, int32_t K) {
    ub_sais_get_buckets(s, bkt, n, K, true);
    for (int32_t i = n - 1; i >= 0; i--) {
        int32_t j = SA[i] - 1;
        if (j >= 0 && t[j]) SA[--bkt[s[j]]] = j;
    }
}

static bool ub_sais_rec(const int32_t *s, int32_t *SA, int32_t n, int32_t K) {
    uint8_t *t = (uint8_t *)malloc((size_t)n);
    int32_t *bkt = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!t || !bkt) { free(t); free(bkt); return false; }

    t[n - 1] = 1;
    if (n >= 2) t[n - 2] = 0;
    for (int32_t i = n - 3; i >= 0; i--) {
        t[i] = (s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1])) ? 1 : 0;
    }
    ub_sais_get_buckets(s, bkt, n, K, true);
    for (int32_t i = 0; i < n; i++) SA[i] = -1;
    for (int32_t i = 1; i < n; i++) if (UB_SAIS_IS_LMS(t, i)) SA[--bkt[s[i]]] = i;
    ub_sais_induce_l(t, SA, s, bkt, n, K);
    ub_sais_induce_s(t, SA, s, bkt, n, K);

    int32_t n1 = 0;
    for (int32_t i = 0; i < n; i++) if (UB_SAIS_IS_LMS(t, SA[i])) SA[n1++] = SA[i];
    for (int32_t i = n1; i < n; i++) SA[i] = -1;

    int32_t name = 0, prev = -1;
    for (int32_t i = 0; i < n1; i++) {
        int32_t pos = SA[i];
        bool diff = false;
        for (int32_t d = 0; d < n; d++) {
            if (prev == -1 || s[pos + d] != s[prev + d] || t[pos + d] != t[prev + d]) {
                diff = true;
                break;
            } else if (d > 0 && (UB_SAIS_IS_LMS(t, pos + d) || UB_SAIS_IS_LMS(t, prev + d))) {
                break;
            }
        }
        if (diff) { name++; prev = pos; }
        SA[n1 + (pos >> 1)] = name - 1;
    }
    for (int32_t i = n - 1, j = n - 1; i >= n1; i--) if (SA[i] >= 0) SA[j--] = SA[i];
    int32_t *SA1 = SA;
    int32_t *s1  = SA + n - n1;
    if (name < n1) {
        if (!ub_sais_rec(s1, SA1, n1, name)) { free(bkt); free(t); return false; }
    } else {
        for (int32_t i = 0; i < n1; i++) SA1[s1[i]] = i;
    }
    ub_sais_get_buckets(s, bkt, n, K, true);
    int32_t j = 0;
    for (int32_t i = 1; i < n; i++) if (UB_SAIS_IS_LMS(t, i)) s1[j++] = i;
    for (int32_t i = 0; i < n1; i++) SA1[i] = s1[SA1[i]];
    for (int32_t i = n1; i < n; i++) SA[i] = -1;
    for (int32_t i = n1 - 1; i >= 0; i--) {
        int32_t p = SA[i];
        SA[i] = -1;
        SA[--bkt[s[p]]] = p;
    }
    ub_sais_induce_l(t, SA, s, bkt, n, K);
    ub_sais_induce_s(t, SA, s, bkt, n, K);
    free(bkt);
    free(t);
    return true;
}

#define UB_BWT_CHAINS 16u

static bool ub_bwt_forward_rev16(const uint8_t *in, uint32_t N, uint8_t *bwt_out,
                                 uint32_t milestones[UB_BWT_CHAINS]) {
    int32_t *s  = (int32_t *)malloc((size_t)(N + 1u) * sizeof(int32_t));
    int32_t *SA = (int32_t *)malloc((size_t)(N + 1u) * sizeof(int32_t));
    if (!s || !SA) { free(s); free(SA); return false; }
    for (uint32_t i = 0; i < N; i++) s[i] = (int32_t)in[N - 1u - i] + 1;
    s[N] = 0;
    bool ok = ub_sais_rec(s, SA, (int32_t)(N + 1u), 257);
    free(s);
    if (!ok) { free(SA); return false; }

    uint32_t seg_end[UB_BWT_CHAINS];
    for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
        seg_end[k] = (uint32_t)(((uint64_t)(k + 1u) * N) / UB_BWT_CHAINS);
        milestones[k] = 0u;
    }
    uint32_t primary_idx = 0, w = 0;
    for (uint32_t r = 0; r <= N; r++) {
        uint32_t sa = (uint32_t)SA[r];
        if (sa == 0u) primary_idx = r;
        else bwt_out[w++] = in[N - sa];
        for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
            if (sa == seg_end[k]) milestones[k] = r;
        }
    }
    milestones[UB_BWT_CHAINS - 1u] = primary_idx;
    free(SA);
    return true;
}

static bool ub_bwt_inverse_rev16(const uint8_t *bwt, uint32_t N,
                                 const uint32_t milestones[UB_BWT_CHAINS], uint8_t *out) {
    uint32_t primary_idx = milestones[UB_BWT_CHAINS - 1u];
    if (primary_idx > N) return false;
    for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
        if (milestones[k] > N) return false;
    }
    uint32_t cnt[256] = {0};
    for (uint32_t i = 0; i < N; i++) cnt[bwt[i]]++;
    uint32_t C[256], sum = 1u;
    for (int c = 0; c < 256; c++) { C[c] = sum; sum += cnt[c]; }

    uint32_t idx[UB_BWT_CHAINS], pos[UB_BWT_CHAINS], rem[UB_BWT_CHAINS], min_rem = N;
    for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
        uint32_t s0 = (uint32_t)(((uint64_t)k * N) / UB_BWT_CHAINS);
        uint32_t s1 = (uint32_t)(((uint64_t)(k + 1u) * N) / UB_BWT_CHAINS);
        pos[k] = N - s1;
        rem[k] = s1 - s0;
        idx[k] = (k == UB_BWT_CHAINS - 1u) ? 0u : milestones[k];
        if (rem[k] < min_rem) min_rem = rem[k];
    }

    if (N < (1u << 24) - 16u) {
        uint32_t *LF = (uint32_t *)malloc((size_t)(N + 1u) * sizeof(uint32_t));
        if (!LF) return false;
        for (uint32_t r = 0; r < primary_idx; r++) {
            uint8_t ch = bwt[r];
            LF[r] = ((C[ch]++) << 8) | ch;
        }
        LF[primary_idx] = 0u;
        for (uint32_t r = primary_idx; r < N; r++) {
            uint8_t ch = bwt[r];
            LF[r + 1u] = ((C[ch]++) << 8) | ch;
        }
        for (uint32_t step = 0; step < min_rem; step++) {
            uint32_t e0  = LF[idx[0]],  e1  = LF[idx[1]],  e2  = LF[idx[2]],  e3  = LF[idx[3]];
            uint32_t e4  = LF[idx[4]],  e5  = LF[idx[5]],  e6  = LF[idx[6]],  e7  = LF[idx[7]];
            uint32_t e8  = LF[idx[8]],  e9  = LF[idx[9]],  e10 = LF[idx[10]], e11 = LF[idx[11]];
            uint32_t e12 = LF[idx[12]], e13 = LF[idx[13]], e14 = LF[idx[14]], e15 = LF[idx[15]];
            idx[0]=e0>>8;  paca_prefetch(&LF[idx[0]]);  idx[1]=e1>>8;  paca_prefetch(&LF[idx[1]]);
            idx[2]=e2>>8;  paca_prefetch(&LF[idx[2]]);  idx[3]=e3>>8;  paca_prefetch(&LF[idx[3]]);
            idx[4]=e4>>8;  paca_prefetch(&LF[idx[4]]);  idx[5]=e5>>8;  paca_prefetch(&LF[idx[5]]);
            idx[6]=e6>>8;  paca_prefetch(&LF[idx[6]]);  idx[7]=e7>>8;  paca_prefetch(&LF[idx[7]]);
            idx[8]=e8>>8;  paca_prefetch(&LF[idx[8]]);  idx[9]=e9>>8;  paca_prefetch(&LF[idx[9]]);
            idx[10]=e10>>8; paca_prefetch(&LF[idx[10]]); idx[11]=e11>>8; paca_prefetch(&LF[idx[11]]);
            idx[12]=e12>>8; paca_prefetch(&LF[idx[12]]); idx[13]=e13>>8; paca_prefetch(&LF[idx[13]]);
            idx[14]=e14>>8; paca_prefetch(&LF[idx[14]]); idx[15]=e15>>8; paca_prefetch(&LF[idx[15]]);
            out[pos[0]++]=(uint8_t)e0;   out[pos[1]++]=(uint8_t)e1;   out[pos[2]++]=(uint8_t)e2;   out[pos[3]++]=(uint8_t)e3;
            out[pos[4]++]=(uint8_t)e4;   out[pos[5]++]=(uint8_t)e5;   out[pos[6]++]=(uint8_t)e6;   out[pos[7]++]=(uint8_t)e7;
            out[pos[8]++]=(uint8_t)e8;   out[pos[9]++]=(uint8_t)e9;   out[pos[10]++]=(uint8_t)e10; out[pos[11]++]=(uint8_t)e11;
            out[pos[12]++]=(uint8_t)e12; out[pos[13]++]=(uint8_t)e13; out[pos[14]++]=(uint8_t)e14; out[pos[15]++]=(uint8_t)e15;
        }
        for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
            for (uint32_t step = min_rem; step < rem[k]; step++) {
                uint32_t e = LF[idx[k]];
                out[pos[k]++] = (uint8_t)e;
                idx[k] = e >> 8;
            }
        }
        free(LF);
    } else {
        uint64_t *LF = (uint64_t *)malloc((size_t)(N + 1u) * sizeof(uint64_t));
        if (!LF) return false;
        for (uint32_t r = 0; r < primary_idx; r++) {
            uint8_t ch = bwt[r];
            LF[r] = ((uint64_t)(C[ch]++) << 8) | ch;
        }
        LF[primary_idx] = 0ULL;
        for (uint32_t r = primary_idx; r < N; r++) {
            uint8_t ch = bwt[r];
            LF[r + 1u] = ((uint64_t)(C[ch]++) << 8) | ch;
        }
        for (uint32_t step = 0; step < min_rem; step++) {
            uint64_t e0  = LF[idx[0]],  e1  = LF[idx[1]],  e2  = LF[idx[2]],  e3  = LF[idx[3]];
            uint64_t e4  = LF[idx[4]],  e5  = LF[idx[5]],  e6  = LF[idx[6]],  e7  = LF[idx[7]];
            uint64_t e8  = LF[idx[8]],  e9  = LF[idx[9]],  e10 = LF[idx[10]], e11 = LF[idx[11]];
            uint64_t e12 = LF[idx[12]], e13 = LF[idx[13]], e14 = LF[idx[14]], e15 = LF[idx[15]];
            idx[0]=(uint32_t)(e0>>8);   paca_prefetch(&LF[idx[0]]);  idx[1]=(uint32_t)(e1>>8);   paca_prefetch(&LF[idx[1]]);
            idx[2]=(uint32_t)(e2>>8);   paca_prefetch(&LF[idx[2]]);  idx[3]=(uint32_t)(e3>>8);   paca_prefetch(&LF[idx[3]]);
            idx[4]=(uint32_t)(e4>>8);   paca_prefetch(&LF[idx[4]]);  idx[5]=(uint32_t)(e5>>8);   paca_prefetch(&LF[idx[5]]);
            idx[6]=(uint32_t)(e6>>8);   paca_prefetch(&LF[idx[6]]);  idx[7]=(uint32_t)(e7>>8);   paca_prefetch(&LF[idx[7]]);
            idx[8]=(uint32_t)(e8>>8);   paca_prefetch(&LF[idx[8]]);  idx[9]=(uint32_t)(e9>>8);   paca_prefetch(&LF[idx[9]]);
            idx[10]=(uint32_t)(e10>>8); paca_prefetch(&LF[idx[10]]); idx[11]=(uint32_t)(e11>>8); paca_prefetch(&LF[idx[11]]);
            idx[12]=(uint32_t)(e12>>8); paca_prefetch(&LF[idx[12]]); idx[13]=(uint32_t)(e13>>8); paca_prefetch(&LF[idx[13]]);
            idx[14]=(uint32_t)(e14>>8); paca_prefetch(&LF[idx[14]]); idx[15]=(uint32_t)(e15>>8); paca_prefetch(&LF[idx[15]]);
            out[pos[0]++]=(uint8_t)e0;   out[pos[1]++]=(uint8_t)e1;   out[pos[2]++]=(uint8_t)e2;   out[pos[3]++]=(uint8_t)e3;
            out[pos[4]++]=(uint8_t)e4;   out[pos[5]++]=(uint8_t)e5;   out[pos[6]++]=(uint8_t)e6;   out[pos[7]++]=(uint8_t)e7;
            out[pos[8]++]=(uint8_t)e8;   out[pos[9]++]=(uint8_t)e9;   out[pos[10]++]=(uint8_t)e10; out[pos[11]++]=(uint8_t)e11;
            out[pos[12]++]=(uint8_t)e12; out[pos[13]++]=(uint8_t)e13; out[pos[14]++]=(uint8_t)e14; out[pos[15]++]=(uint8_t)e15;
        }
        for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
            for (uint32_t step = min_rem; step < rem[k]; step++) {
                uint64_t e = LF[idx[k]];
                out[pos[k]++] = (uint8_t)e;
                idx[k] = (uint32_t)(e >> 8);
            }
        }
        free(LF);
    }
    return true;
}

/* ============================================================================
 * STAGE 3: 8-Slice Parallel Wheeler RUNA/RUNB + M1FF2 + Dual-Speed Binary rANS
 * ============================================================================ */

#define UB_BWT_SLICES 8u

typedef struct {
    ub_bprob_t p_isrun[64];
    ub_bprob_t p_runb[32];
    ub_bprob_t p_r1[32];
    ub_bprob_t p_bkt[32][8];
    ub_bprob_t p_ex2[2], p_ex3[4], p_ex4[8], p_ex5[16], p_ex6[32], p_ex7[256];
} ub_s3_mod_t;

static void ub_s3_init(ub_s3_mod_t *m) {
    for (int i = 0; i < 64; i++) ub_bprob_init(&m->p_isrun[i]);
    for (int i = 0; i < 32; i++) {
        ub_bprob_init(&m->p_runb[i]);
        ub_bprob_init(&m->p_r1[i]);
        for (int j = 0; j < 8; j++) ub_bprob_init(&m->p_bkt[i][j]);
    }
    for (int i = 0; i < 2; i++)   ub_bprob_init(&m->p_ex2[i]);
    for (int i = 0; i < 4; i++)   ub_bprob_init(&m->p_ex3[i]);
    for (int i = 0; i < 8; i++)   ub_bprob_init(&m->p_ex4[i]);
    for (int i = 0; i < 16; i++)  ub_bprob_init(&m->p_ex5[i]);
    for (int i = 0; i < 32; i++)  ub_bprob_init(&m->p_ex6[i]);
    for (int i = 0; i < 256; i++) ub_bprob_init(&m->p_ex7[i]);
}

static inline void ub_m1ff2_move(uint8_t mtf[256], uint32_t rk, uint8_t ch, bool prev_small) {
    if (rk == 1u) {
        if (prev_small) { mtf[1] = mtf[0]; mtf[0] = ch; }
        return;
    }
    if (__builtin_expect(rk <= 15u, 1)) {
#if PACA_USE_NEON
        uint8x16_t v = vld1q_u8(mtf);
        uint8x16_t sh = vextq_u8(vdupq_n_u8(ch), v, 15);
        static const uint8_t iv[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
        uint8x16_t ivv = vld1q_u8(iv);
        uint8x16_t mask = vandq_u8(vcgtq_u8(ivv, vdupq_n_u8(0)), vcleq_u8(ivv, vdupq_n_u8((uint8_t)rk)));
        uint8x16_t res = vbslq_u8(mask, sh, v);
        res = vsetq_lane_u8(ch, res, 1);
        vst1q_u8(mtf, res);
        return;
#endif
    }
    memmove(mtf + 2, mtf + 1, rk - 1u);
    mtf[1] = ch;
}

static size_t ub_s3_encode_slice(const uint8_t *bwt, size_t n, uint8_t *dst, size_t dst_cap) {
    PACA_ALIGN(16) uint8_t mtf[256];
    for (int i = 0; i < 256; i++) mtf[i] = (uint8_t)i;
    ub_s3_mod_t m;
    ub_s3_init(&m);
    ub_bvec_t bv;
    memset(&bv, 0, sizeof(bv));

    uint32_t prev_rc = 0, ema = 16, last_rd = 0;
    bool prev_small = true;
    size_t i = 0;
    while (i < n) {
        if (bwt[i] == mtf[0]) {
            size_t r = 1;
            while (i + r < n && bwt[i + r] == mtf[0]) r++;
            i += r;
            uint32_t rd = 0, prev_d = 0;
            while (r > 0) {
                uint32_t rc = (rd == 0u)
                    ? ((prev_rc & 7u) | ((ema >> 4) > 3u ? 24u : ((ema >> 4) << 3)))
                    : (32u | ((rd > 7u ? 7u : rd) << 2) | (prev_d << 1) | ((ema >> 5) & 1u));
                ub_bv_bit(&bv, &m.p_isrun[rc], 1u, 3, 6);
                uint32_t d;
                if (r & 1u) { d = 0u; r = (r - 1u) >> 1; }
                else        { d = 1u; r = (r - 2u) >> 1; }
                uint32_t bc = ((rd > 7u ? 7u : rd) << 2) | (prev_d << 1) | ((ema >> 5) & 1u);
                ub_bv_bit(&bv, &m.p_runb[bc], d, 3, 6);
                prev_d = d;
                rd++;
            }
            if (i < n) {
                uint32_t rc = 32u | ((rd > 7u ? 7u : rd) << 2) | (prev_d << 1) | ((ema >> 5) & 1u);
                ub_bv_bit(&bv, &m.p_isrun[rc], 0u, 3, 6);
            }
            last_rd = rd;
            ema = (ema * 12u) >> 4;
            prev_small = true;
            if (i >= n) break;
        } else {
            uint32_t rc = (prev_rc & 7u) | ((ema >> 4) > 3u ? 24u : ((ema >> 4) << 3));
            ub_bv_bit(&bv, &m.p_isrun[rc], 0u, 3, 6);
            last_rd = 0;
        }
        uint8_t ch = bwt[i++];
        uint32_t rk = 1;
        while (mtf[rk] != ch) rk++;
        ub_m1ff2_move(mtf, rk, ch, prev_small);
        prev_small = (rk == 1u);

        uint32_t c1 = ((last_rd > 3u ? 3u : last_rd) << 3) | ((ema >> 4) > 7u ? 7u : (ema >> 4));
        ub_bv_bit(&bv, &m.p_r1[c1], rk == 1u ? 1u : 0u, 3, 6);
        if (rk == 1u) {
            prev_rc = 1u;
            ema = (ema * 15u + 4u) >> 4;
            continue;
        }

        uint32_t bkt, ex_bits = 0, ex_val = 0;
        if (rk == 2u)       { bkt = 0; }
        else if (rk == 3u)  { bkt = 1; }
        else if (rk <= 5u)  { bkt = 2; ex_bits = 1; ex_val = rk - 4u; }
        else if (rk <= 9u)  { bkt = 3; ex_bits = 2; ex_val = rk - 6u; }
        else if (rk <= 17u) { bkt = 4; ex_bits = 3; ex_val = rk - 10u; }
        else if (rk <= 33u) { bkt = 5; ex_bits = 4; ex_val = rk - 18u; }
        else if (rk <= 65u) { bkt = 6; ex_bits = 5; ex_val = rk - 34u; }
        else                { bkt = 7; ex_bits = 8; ex_val = rk - 66u; }

        uint32_t ctx = 1;
        for (int b = 2; b >= 0; b--) {
            uint32_t bit = (bkt >> b) & 1u;
            ub_bv_bit(&bv, &m.p_bkt[c1][ctx], bit, 4, 6);
            ctx = (ctx << 1) | bit;
        }
        if (ex_bits > 0) {
            ub_bprob_t *ep = (bkt == 2) ? m.p_ex2 : (bkt == 3) ? m.p_ex3 :
                             (bkt == 4) ? m.p_ex4 : (bkt == 5) ? m.p_ex5 :
                             (bkt == 6) ? m.p_ex6 : m.p_ex7;
            uint32_t ec = 1;
            for (int b = (int)ex_bits - 1; b >= 0; b--) {
                uint32_t bit = (ex_val >> b) & 1u;
                ub_bv_bit(&bv, &ep[ec], bit, 4, 6);
                ec = (ec << 1) | bit;
            }
        }
        prev_rc = bkt + 2u;
        if (prev_rc > 7u) prev_rc = 7u;
        ema = (ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
    }
    size_t sz = ub_bv_flush(&bv, dst, dst_cap);
    free(bv.buf);
    return sz;
}

typedef struct {
    ub_s3_mod_t    m;
    PACA_ALIGN(16) uint8_t mtf[256];
    uint32_t       st;
    const uint8_t *ptr;
    const uint8_t *pend;
    uint8_t       *out;
    size_t         w, n;
    uint32_t       prev_rc, ema;
    bool           prev_small;
    bool           err;
} ub_s3_lane_t;

static inline bool ub_s3_step(ub_s3_lane_t *L) {
    if (__builtin_expect(L->w >= L->n || L->err, 0)) return false;
    uint32_t rc0 = (L->prev_rc & 7u) | ((L->ema >> 4) > 3u ? 24u : ((L->ema >> 4) << 3));
    uint32_t last_rd = 0;
    if (ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_isrun[rc0], 3, 6)) {
        if (L->err) return false;
        size_t r = 0, pow = 1;
        uint32_t rd = 0, prev_d = 0;
        for (;;) {
            if (rd >= 30u) { L->err = true; return false; }
            uint32_t bc = ((rd > 7u ? 7u : rd) << 2) | (prev_d << 1) | ((L->ema >> 5) & 1u);
            uint32_t d = ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_runb[bc], 3, 6);
            if (L->err) return false;
            size_t add = (size_t)(d + 1u) * pow;
            if (add > L->n - L->w - r) { L->err = true; return false; }
            r += add;
            pow <<= 1;
            prev_d = d;
            rd++;
            if (L->w + r == L->n) {
                memset(L->out + L->w, L->mtf[0], r);
                L->w = L->n;
                return false;
            }
            uint32_t rc = 32u | ((rd > 7u ? 7u : rd) << 2) | (prev_d << 1) | ((L->ema >> 5) & 1u);
            uint32_t cont = ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_isrun[rc], 3, 6);
            if (L->err) return false;
            if (!cont) break;
        }
        memset(L->out + L->w, L->mtf[0], r);
        L->w += r;
        last_rd = rd;
        L->ema = (L->ema * 12u) >> 4;
        L->prev_small = true;
    }
    if (L->err) return false;
    uint32_t c1 = ((last_rd > 3u ? 3u : last_rd) << 3) | ((L->ema >> 4) > 7u ? 7u : (L->ema >> 4));
    if (__builtin_expect(ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_r1[c1], 3, 6), 1)) {
        if (L->err) return false;
        uint8_t ch = L->mtf[1];
        if (L->prev_small) { L->mtf[1] = L->mtf[0]; L->mtf[0] = ch; }
        L->out[L->w++] = ch;
        L->prev_small = true;
        L->prev_rc = 1u;
        L->ema = (L->ema * 15u + 4u) >> 4;
        return L->w < L->n;
    }
    if (L->err) return false;
    uint32_t ctx = 1;
    ctx = (ctx << 1) | ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_bkt[c1][ctx], 4, 6);
    ctx = (ctx << 1) | ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_bkt[c1][ctx], 4, 6);
    ctx = (ctx << 1) | ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &L->m.p_bkt[c1][ctx], 4, 6);
    if (L->err) return false;
    uint32_t bkt = ctx & 7u, rk;
    if (bkt <= 1u) {
        rk = bkt + 2u;
    } else {
        static const uint8_t eb_tbl[8]   = {0, 0, 1, 2, 3, 4, 5, 8};
        static const uint8_t base_tbl[8] = {2, 3, 4, 6, 10, 18, 34, 66};
        ub_bprob_t *ep = (bkt == 2) ? L->m.p_ex2 : (bkt == 3) ? L->m.p_ex3 :
                         (bkt == 4) ? L->m.p_ex4 : (bkt == 5) ? L->m.p_ex5 :
                         (bkt == 6) ? L->m.p_ex6 : L->m.p_ex7;
        uint32_t ec = 1;
        int eb = eb_tbl[bkt];
        for (int b = 0; b < eb; b++) {
            ec = (ec << 1) | ub_dec_bit(&L->st, &L->ptr, L->pend, &L->err, &ep[ec], 4, 6);
        }
        if (L->err) return false;
        rk = (uint32_t)base_tbl[bkt] + (ec & ((1u << eb) - 1u));
        if (__builtin_expect(rk >= 256u, 0)) { L->err = true; return false; }
    }
    uint8_t ch = L->mtf[rk];
    ub_m1ff2_move(L->mtf, rk, ch, L->prev_small);
    L->out[L->w++] = ch;
    L->prev_small = false;
    L->prev_rc = bkt + 2u;
    if (L->prev_rc > 7u) L->prev_rc = 7u;
    L->ema = (L->ema * 15u + (rk > 128u ? 128u : rk)) >> 4;
    return L->w < L->n;
}

static size_t ub_s3_decode_8lockstep(const uint8_t *src, size_t src_len,
                                     uint8_t *bwt_out, uint32_t blen) {
    ub_s3_lane_t *L = (ub_s3_lane_t *)calloc(UB_BWT_SLICES, sizeof(ub_s3_lane_t));
    if (!L) return PACA_ERROR;
    size_t p = 0;
    for (uint32_t k = 0; k < UB_BWT_SLICES; k++) {
        size_t s0 = ((uint64_t)k * blen) / UB_BWT_SLICES;
        size_t s1 = ((uint64_t)(k + 1u) * blen) / UB_BWT_SLICES;
        uint64_t cbytes = 0;
        size_t r = paca_uvarint_read(src + p, src_len - p, &cbytes);
        if (!r || cbytes < 4u || (cbytes & 1u) != 0u || cbytes > src_len - p - r) {
            free(L);
            return PACA_ERROR;
        }
        p += r;
        ub_s3_init(&L[k].m);
        for (int i = 0; i < 256; i++) L[k].mtf[i] = (uint8_t)i;
        L[k].ptr  = src + p;
        L[k].pend = src + p + (size_t)cbytes;
        L[k].st   = ((uint32_t)paca_read_le16(L[k].ptr) << 16) | (uint32_t)paca_read_le16(L[k].ptr + 2u);
        L[k].ptr += 4u;
        L[k].out  = bwt_out + s0;
        L[k].w    = 0;
        L[k].n    = s1 - s0;
        L[k].prev_rc = 0;
        L[k].ema = 16;
        L[k].prev_small = true;
        L[k].err = false;
        p += (size_t)cbytes;
    }
    for (;;) {
        bool a = false;
        a |= ub_s3_step(&L[0]); a |= ub_s3_step(&L[1]); a |= ub_s3_step(&L[2]); a |= ub_s3_step(&L[3]);
        a |= ub_s3_step(&L[4]); a |= ub_s3_step(&L[5]); a |= ub_s3_step(&L[6]); a |= ub_s3_step(&L[7]);
        if (!a) break;
    }
    bool ok = true;
    for (uint32_t k = 0; k < UB_BWT_SLICES; k++) {
        if (L[k].err || L[k].w != L[k].n || L[k].ptr != L[k].pend || L[k].st != UB_RANS_L) {
            ok = false;
            break;
        }
    }
    free(L);
    return ok ? p : PACA_ERROR;
}

/* ============================================================================
 * Public Ultra-BWT Payload Compress & Decompress
 * ============================================================================ */

#define UB_BWT_BLK_MAX (64u * 1024u * 1024u)

size_t paca_ultra_bwt_compress(const uint8_t *src, size_t src_len,
                               uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0 || dst_cap < 32u) return 0;

    ub_xwrt_dict_t *dict = (ub_xwrt_dict_t *)pf_aligned_calloc(32, sizeof(ub_xwrt_dict_t));
    if (!dict) return 0;
    bool use_xwrt = ub_xwrt_train(src, src_len, dict);
    uint8_t *tbuf = NULL;
    size_t tlen = src_len;
    if (use_xwrt) {
        tbuf = (uint8_t *)malloc(src_len * 2u + 64u);
        if (!tbuf) { pf_aligned_free(dict); return 0; }
        tlen = ub_xwrt_encode(src, src_len, dict, tbuf);
        if (tlen == 0 || tlen * 100u >= src_len * 85u) {
            free(tbuf);
            tbuf = NULL;
            tlen = src_len;
            use_xwrt = false;
        }
    }
    const uint8_t *s2_in = use_xwrt ? tbuf : src;

    size_t cpos = 0;
    size_t w1 = paca_uvarint_write(dst + cpos, dst_cap - cpos, (uint64_t)tlen);
    if (!w1 || cpos + w1 + 1u > dst_cap) { free(tbuf); pf_aligned_free(dict); return 0; }
    cpos += w1;
    dst[cpos++] = use_xwrt ? 1u : 0u;
    if (use_xwrt) {
        size_t db = ub_xwrt_pack_dict(dict, dst + cpos, dst_cap - cpos);
        if (db == 0) { free(tbuf); pf_aligned_free(dict); return 0; }
        cpos += db;
    }

    size_t nblk = (tlen + UB_BWT_BLK_MAX - 1u) / UB_BWT_BLK_MAX;
    if (cpos + 4u > dst_cap) { free(tbuf); pf_aligned_free(dict); return 0; }
    paca_write_le32(dst + cpos, (uint32_t)nblk);
    cpos += 4u;

    size_t max_blen = (tlen < UB_BWT_BLK_MAX) ? tlen : UB_BWT_BLK_MAX;
    uint8_t *bwt_buf = (uint8_t *)malloc(max_blen + 64u);
    if (!bwt_buf) { free(tbuf); pf_aligned_free(dict); return 0; }

    for (size_t b = 0; b < nblk; b++) {
        size_t boff = b * UB_BWT_BLK_MAX;
        uint32_t blen = (uint32_t)((tlen - boff < UB_BWT_BLK_MAX) ? (tlen - boff) : UB_BWT_BLK_MAX);
        uint32_t ms[UB_BWT_CHAINS];
        if (!ub_bwt_forward_rev16(s2_in + boff, blen, bwt_buf, ms)) {
            free(bwt_buf); free(tbuf); pf_aligned_free(dict); return 0;
        }
        if (cpos + 4u + UB_BWT_CHAINS * 4u > dst_cap) {
            free(bwt_buf); free(tbuf); pf_aligned_free(dict); return 0;
        }
        paca_write_le32(dst + cpos, blen);
        cpos += 4u;
        for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
            paca_write_le32(dst + cpos, ms[k]);
            cpos += 4u;
        }
        for (uint32_t sl = 0; sl < UB_BWT_SLICES; sl++) {
            size_t s0 = ((uint64_t)sl * blen) / UB_BWT_SLICES;
            size_t s1 = ((uint64_t)(sl + 1u) * blen) / UB_BWT_SLICES;
            size_t sn = ub_s3_encode_slice(bwt_buf + s0, s1 - s0, dst + cpos, dst_cap - cpos);
            if (sn == 0) { free(bwt_buf); free(tbuf); pf_aligned_free(dict); return 0; }
            cpos += sn;
        }
    }

    free(bwt_buf);
    free(tbuf);
    pf_aligned_free(dict);
    return cpos;
}

size_t paca_ultra_bwt_decompress(const uint8_t *src, size_t src_len,
                                 uint8_t *dst, size_t orig_len) {
    if (!src || !dst || orig_len == 0 || src_len < 6u) return PACA_ERROR;
    size_t rp = 0;
    uint64_t r_tlen = 0;
    size_t rv = paca_uvarint_read(src + rp, src_len - rp, &r_tlen);
    if (!rv || r_tlen == 0 || r_tlen > (uint64_t)orig_len * 2u + 64u) return PACA_ERROR;
    rp += rv;
    if (rp >= src_len) return PACA_ERROR;
    uint8_t r_xw = src[rp++];
    if (r_xw > 1u) return PACA_ERROR;
    if (!r_xw && r_tlen != (uint64_t)orig_len) return PACA_ERROR;

    ub_xwrt_dict_t *dd = NULL;
    if (r_xw) {
        dd = (ub_xwrt_dict_t *)pf_aligned_calloc(32, sizeof(ub_xwrt_dict_t));
        if (!dd) return PACA_ERROR;
        size_t dn = ub_xwrt_unpack_dict(src + rp, src_len - rp, dd);
        if (dn == PACA_ERROR) { pf_aligned_free(dd); return PACA_ERROR; }
        rp += dn;
    }

    if (rp + 4u > src_len) { pf_aligned_free(dd); return PACA_ERROR; }
    uint32_t r_nblk = paca_read_le32(src + rp);
    rp += 4u;
    uint64_t exp_nblk = (r_tlen + UB_BWT_BLK_MAX - 1u) / UB_BWT_BLK_MAX;
    if ((uint64_t)r_nblk != exp_nblk) { pf_aligned_free(dd); return PACA_ERROR; }

    uint8_t *t_out = r_xw ? (uint8_t *)malloc((size_t)r_tlen + 64u) : dst;
    size_t max_blen = (r_tlen < UB_BWT_BLK_MAX) ? (size_t)r_tlen : UB_BWT_BLK_MAX;
    uint8_t *b_tmp = (uint8_t *)malloc(max_blen + 64u);
    if (!t_out || !b_tmp) {
        if (r_xw) free(t_out);
        free(b_tmp);
        pf_aligned_free(dd);
        return PACA_ERROR;
    }

    size_t t_pos = 0;
    for (uint32_t b = 0; b < r_nblk; b++) {
        if (rp + 4u + UB_BWT_CHAINS * 4u > src_len) goto fail;
        uint32_t blen = paca_read_le32(src + rp);
        rp += 4u;
        if (blen == 0 || blen > UB_BWT_BLK_MAX || (uint64_t)t_pos + (uint64_t)blen > r_tlen) goto fail;
        uint32_t ms[UB_BWT_CHAINS];
        for (uint32_t k = 0; k < UB_BWT_CHAINS; k++) {
            ms[k] = paca_read_le32(src + rp);
            rp += 4u;
        }
        size_t s3_used = ub_s3_decode_8lockstep(src + rp, src_len - rp, b_tmp, blen);
        if (s3_used == PACA_ERROR) goto fail;
        rp += s3_used;
        if (!ub_bwt_inverse_rev16(b_tmp, blen, ms, t_out + t_pos)) goto fail;
        t_pos += blen;
    }

    free(b_tmp);
    b_tmp = NULL;
    if (t_pos != (size_t)r_tlen || rp != src_len) goto fail;

    if (r_xw) {
        size_t out_n = ub_xwrt_decode(t_out, (size_t)r_tlen, dd, dst, orig_len);
        free(t_out);
        pf_aligned_free(dd);
        if (out_n != orig_len) return PACA_ERROR;
    }
    return orig_len;

fail:
    free(b_tmp);
    if (r_xw) free(t_out);
    pf_aligned_free(dd);
    return PACA_ERROR;
}
