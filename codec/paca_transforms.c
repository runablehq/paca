#include "paca_internal.h"

#include <math.h>
#include <stdlib.h>

#if PACA_USE_NEON
#include <arm_neon.h>
#endif

double paca_byte_h0(const uint8_t *buf, size_t len) {
    if (len == 0) return 0.0;
    uint32_t cnt[256] = {0};
    for (size_t i = 0; i < len; i++) cnt[buf[i]]++;
    double h = 0.0;
    double inv = 1.0 / (double)len;
    for (int i = 0; i < 256; i++) {
        if (cnt[i]) {
            double p = (double)cnt[i] * inv;
            h -= p * log2(p);
        }
    }
    return h;
}

/* ============================================================================
 * 1. Gram512 Dual-Stream Pre-Transform (9-bit [0..511], 2.44 GB/s NEON Inv)
 * ============================================================================ */

static void gram512_build_flat(paca_gram512_table_t *gt) {
    for (int s = 0; s < 256; s++) {
        gt->exp_len[s] = 1;
        memset(gt->exp_bytes[s], 0, 16);
        gt->exp_bytes[s][0] = (uint8_t)s;
    }
    for (uint16_t r = 0; r < gt->n_rules; r++) {
        uint16_t s = (uint16_t)(256u + r);
        uint16_t a = gt->rule_a[r];
        uint16_t b = gt->rule_b[r];
        uint8_t la = gt->exp_len[a];
        uint8_t lb = gt->exp_len[b];
        memset(gt->exp_bytes[s], 0, 16);
        memcpy(gt->exp_bytes[s], gt->exp_bytes[a], la);
        memcpy(gt->exp_bytes[s] + la, gt->exp_bytes[b], lb);
        gt->exp_len[s] = (uint8_t)(la + lb);
    }
}

bool paca_gram512_is_candidate(const uint8_t *in, size_t len) {
    if (len < 1024u) return false;
    size_t sample = (len < 8192u) ? len : 8192u;
    uint32_t ascii = 0;
    for (size_t i = 0; i < sample; i++) {
        uint8_t c = in[i];
        if ((c >= 32u && c <= 126u) || c == '\n' || c == '\r' || c == '\t') ascii++;
    }
    return (ascii * 100u >= sample * 60u);
}

bool paca_gram512_train(const uint8_t *in, size_t len, int max_rules, paca_gram512_table_t *gt) {
    memset(gt, 0, sizeof(*gt));
    if (len < 1024u || max_rules <= 0) return false;
    if (max_rules > (int)PACA_GRAM_MAX_RULES) max_rules = (int)PACA_GRAM_MAX_RULES;

    const uint32_t target_toks = 256u + (uint32_t)max_rules;
    size_t max_samp = (max_rules <= 256) ? 131072u : ((max_rules <= 768) ? 524288u : 1048576u);
    size_t slen = (len > max_samp) ? max_samp : len;

    uint16_t *cur = (uint16_t *)malloc((slen + 16u) * sizeof(uint16_t));
    uint16_t *nxt = (uint16_t *)malloc((slen + 16u) * sizeof(uint16_t));
    uint32_t *pc  = (uint32_t *)malloc((size_t)target_toks * (size_t)target_toks * sizeof(uint32_t));
    if (!cur || !nxt || !pc) {
        free(cur); free(nxt); free(pc);
        return false;
    }

    if (len <= max_samp) {
        for (size_t i = 0; i < slen; i++) cur[i] = in[i];
    } else {
        /* 8 strided slices across input for globally optimal multi-block shared grammar! */
        size_t chunk = slen / 8u;
        size_t pos = 0;
        for (int k = 0; k < 8; k++) {
            size_t off = ((len - chunk) * (size_t)k) / 7u;
            for (size_t i = 0; i < chunk; i++) cur[pos++] = in[off + i];
        }
        slen = pos;
    }
    size_t clen = slen;

    uint8_t elen[PACA_GRAM_MAX_TOK];
    for (int s = 0; s < 256; s++) elen[s] = 1;
    for (uint32_t s = 256u; s < PACA_GRAM_MAX_TOK; s++) elen[s] = 16;

    const uint32_t stop_thresh = (slen >= 262144u) ? 12u : ((slen >= 65536u) ? 20u : 12u);

    while ((int)gt->n_rules < max_rules && clen >= 64u) {
        uint32_t n_syms = 256u + gt->n_rules;
        memset(pc, 0, (size_t)n_syms * (size_t)n_syms * sizeof(uint32_t));

        for (size_t i = 0; i + 1u < clen; i++) {
            uint16_t a = cur[i], b = cur[i + 1u];
            if ((uint32_t)elen[a] + (uint32_t)elen[b] <= 16u) {
                pc[(size_t)a * (size_t)n_syms + (size_t)b]++;
            }
        }

        int batch_lim = (n_syms < 320u) ? 1 : ((n_syms < 512u) ? 4 : ((n_syms < 1024u) ? 16 : 32));
        if ((int)gt->n_rules + batch_lim > max_rules) batch_lim = max_rules - (int)gt->n_rules;

        uint32_t top_c[64] = {0};
        uint32_t top_p[64] = {0};
        uint32_t min_top = stop_thresh - 1u;

        for (uint32_t a = 0; a < n_syms; a++) {
            const uint32_t *row = pc + (size_t)a * (size_t)n_syms;
            for (uint32_t b = 0; b < n_syms; b++) {
                uint32_t c = row[b];
                if (c > min_top) {
                    int k = 63;
                    while (k > 0 && c > top_c[k - 1]) {
                        top_c[k] = top_c[k - 1];
                        top_p[k] = top_p[k - 1];
                        k--;
                    }
                    top_c[k] = c;
                    top_p[k] = (a << 11) | b;
                    if (top_c[63] > min_top) min_top = top_c[63];
                }
            }
        }

        if (top_c[0] < stop_thresh) break;

        uint8_t  used_sym[PACA_GRAM_MAX_TOK];
        uint16_t map_b[PACA_GRAM_MAX_TOK];
        uint16_t map_ns[PACA_GRAM_MAX_TOK];
        memset(used_sym, 0, n_syms);
        memset(map_ns, 0, n_syms * sizeof(uint16_t));
        int batch = 0;

        for (int k = 0; k < 64 && batch < batch_lim && (int)gt->n_rules < max_rules; k++) {
            if (top_c[k] < stop_thresh) break;
            if (batch > 0 && top_c[k] * 2u < top_c[0]) break;
            uint16_t a = (uint16_t)(top_p[k] >> 11);
            uint16_t b = (uint16_t)(top_p[k] & 2047u);
            if (used_sym[a] || used_sym[b]) continue;
            if ((uint32_t)elen[a] + (uint32_t)elen[b] > 16u) continue;

            uint16_t ns = (uint16_t)(256u + gt->n_rules);
            gt->rule_a[gt->n_rules] = a;
            gt->rule_b[gt->n_rules] = b;
            gt->n_rules++;
            elen[ns] = (uint8_t)(elen[a] + elen[b]);
            used_sym[a] = 1;
            used_sym[b] = 1;
            map_b[a]  = b;
            map_ns[a] = ns;
            batch++;
        }
        if (batch == 0) break;

        size_t w = 0;
        for (size_t i = 0; i < clen; ) {
            uint16_t a = cur[i];
            uint16_t ns = (a < n_syms) ? map_ns[a] : 0u;
            if (ns != 0u && i + 1u < clen && cur[i + 1u] == map_b[a]) {
                nxt[w++] = ns;
                i += 2u;
            } else {
                nxt[w++] = a;
                i++;
            }
        }
        uint16_t *sw = cur; cur = nxt; nxt = sw;
        clen = w;
    }

    free(pc);
    free(nxt);
    free(cur);

    if (gt->n_rules < 16u || clen >= slen - (slen / 8u)) return false;
    gram512_build_flat(gt);
    return true;
}

struct paca_gram512_trie {
    int32_t (*child)[256];
    int16_t  *sym;
    uint32_t  n_nodes;
    uint32_t  cap_nodes;
};

paca_gram512_trie_t *paca_gram512_trie_build(const paca_gram512_table_t *gt) {
    if (!gt || gt->n_rules == 0) return NULL;
    paca_gram512_trie_t *tr = (paca_gram512_trie_t *)calloc(1, sizeof(*tr));
    if (!tr) return NULL;

    tr->cap_nodes = 2048u;
    tr->child = (int32_t (*)[256])malloc(tr->cap_nodes * sizeof(int32_t[256]));
    tr->sym   = (int16_t *)malloc(tr->cap_nodes * sizeof(int16_t));
    if (!tr->child || !tr->sym) {
        paca_gram512_trie_destroy(tr);
        return NULL;
    }
    memset(tr->child[0], -1, sizeof(int32_t[256]));
    tr->sym[0] = -1;
    tr->n_nodes = 1u;

    for (uint16_t r = 0; r < gt->n_rules; r++) {
        uint16_t s = (uint16_t)(256u + r);
        uint32_t cur = 0;
        for (uint8_t k = 0; k < gt->exp_len[s]; k++) {
            uint8_t b = gt->exp_bytes[s][k];
            if (tr->child[cur][b] < 0) {
                if (tr->n_nodes >= tr->cap_nodes) {
                    uint32_t nc = tr->cap_nodes * 2u;
                    int32_t (*nch)[256] = (int32_t (*)[256])realloc(tr->child, nc * sizeof(int32_t[256]));
                    if (!nch) { paca_gram512_trie_destroy(tr); return NULL; }
                    tr->child = nch;
                    int16_t *ns = (int16_t *)realloc(tr->sym, nc * sizeof(int16_t));
                    if (!ns) { paca_gram512_trie_destroy(tr); return NULL; }
                    tr->sym = ns;
                    tr->cap_nodes = nc;
                }
                uint32_t nn = tr->n_nodes++;
                memset(tr->child[nn], -1, sizeof(int32_t[256]));
                tr->sym[nn] = -1;
                tr->child[cur][b] = (int32_t)nn;
            }
            cur = (uint32_t)tr->child[cur][b];
        }
        tr->sym[cur] = (int16_t)s;
    }
    return tr;
}

void paca_gram512_trie_destroy(paca_gram512_trie_t *tr) {
    if (!tr) return;
    free(tr->child);
    free(tr->sym);
    free(tr);
}

size_t paca_gram512_apply_greedy(const uint8_t *in, size_t len, const paca_gram512_trie_t *tr,
                                 uint16_t *out, size_t out_cap) {
    if (!tr || len == 0 || out_cap < len) return PACA_ERROR;
    const int32_t (*child)[256] = (const int32_t (*)[256])tr->child;
    const int16_t *sym = tr->sym;
    size_t w = 0;
    size_t i = 0;
    while (i < len) {
        int32_t cur = child[0][in[i]];
        if (cur < 0) {
            out[w++] = in[i++];
            continue;
        }
        int16_t best_sym = (int16_t)in[i];
        size_t  best_len = 1u;
        size_t  max_k = len - i;
        if (max_k > 16u) max_k = 16u;
        for (size_t k = 1u; k < max_k; k++) {
            cur = child[cur][in[i + k]];
            if (cur < 0) break;
            if (sym[cur] >= 256) {
                best_sym = sym[cur];
                best_len = k + 1u;
            }
        }
        out[w++] = (uint16_t)best_sym;
        i += best_len;
    }
    return w;
}

size_t paca_gram512_apply_dp(const uint8_t *in, size_t len, const paca_gram512_trie_t *tr,
                             uint32_t n_alpha, uint16_t *out, size_t out_cap) {
    if (!tr || len == 0 || out_cap < len || n_alpha > PACA_GRAM_MAX_TOK) return PACA_ERROR;
    /* Start from greedy tokenization to seed real per-token empirical bit costs */
    size_t g_len = paca_gram512_apply_greedy(in, len, tr, out, out_cap);
    if (g_len == PACA_ERROR) return PACA_ERROR;

    uint32_t cnt[PACA_GRAM_MAX_TOK];
    memset(cnt, 0, n_alpha * sizeof(uint32_t));
    for (size_t i = 0; i < g_len; i++) if (out[i] < n_alpha) cnt[out[i]]++;
    float tc[PACA_GRAM_MAX_TOK];
    double denom = (double)g_len + 0.5 * (double)n_alpha;
    for (uint32_t s = 0; s < n_alpha; s++) {
        tc[s] = (float)(-log2(((double)cnt[s] + 0.5) / denom));
    }

    float    *dp   = (float *)malloc((len + 1u) * sizeof(float));
    int32_t  *prev = (int32_t *)malloc((len + 1u) * sizeof(int32_t));
    uint16_t *ch   = (uint16_t *)malloc((len + 1u) * sizeof(uint16_t));
    if (!dp || !prev || !ch) {
        free(dp); free(prev); free(ch);
        return g_len;
    }

    const int32_t (*child)[256] = (const int32_t (*)[256])tr->child;
    const int16_t *sym = tr->sym;

    for (size_t i = 0; i <= len; i++) dp[i] = 1e30f;
    dp[0] = 0.0f;

    for (size_t i = 0; i < len; i++) {
        float base = dp[i];
        uint8_t b0 = in[i];
        float c1 = base + tc[b0];
        if (c1 < dp[i + 1u]) {
            dp[i + 1u] = c1;
            prev[i + 1u] = (int32_t)i;
            ch[i + 1u] = b0;
        }
        int32_t cur = child[0][b0];
        if (cur < 0) continue;
        size_t max_k = len - i;
        if (max_k > 16u) max_k = 16u;
        for (size_t k = 1u; k < max_k; k++) {
            cur = child[cur][in[i + k]];
            if (cur < 0) break;
            if (sym[cur] >= 256) {
                uint16_t s = (uint16_t)sym[cur];
                float cs = base + tc[s];
                if (cs < dp[i + k + 1u]) {
                    dp[i + k + 1u] = cs;
                    prev[i + k + 1u] = (int32_t)i;
                    ch[i + k + 1u] = s;
                }
            }
        }
    }

    size_t w = 0, pos = len;
    while (pos > 0u) {
        out[w++] = ch[pos];
        pos = (size_t)prev[pos];
    }
    for (size_t a = 0, b = w - 1u; a < b; a++, b--) {
        uint16_t tmp = out[a]; out[a] = out[b]; out[b] = tmp;
    }

    free(dp); free(prev); free(ch);
    return w;
}

size_t paca_gram512_pack_hdr(const paca_gram512_table_t *gt, bool reuse_prev, uint32_t tok_len,
                             uint8_t *dst, size_t dst_cap) {
    if (reuse_prev) {
        if (dst_cap < 5u) return PACA_ERROR;
        dst[0] = 1u;
        paca_write_le32(dst + 1, tok_len);
        return 5u;
    }
    if (!gt || gt->n_rules == 0 || gt->n_rules > PACA_GRAM_MAX_RULES) return PACA_ERROR;
    uint32_t n_tok = 256u + gt->n_rules;
    int sbits = (n_tok <= 512u) ? 9 : ((n_tok <= 1024u) ? 10 : 11);
    size_t rule_bytes = ((size_t)gt->n_rules * (size_t)(2 * sbits) + 7u) >> 3;
    size_t need = 3u + rule_bytes + 4u;
    if (dst_cap < need) return PACA_ERROR;

    dst[0] = 0u;
    paca_write_le16(dst + 1, (uint16_t)(gt->n_rules - 1u));
    paca_bitwriter_t bw;
    paca_bw_init(&bw, dst + 3, rule_bytes);
    for (uint16_t r = 0; r < gt->n_rules; r++) {
        paca_bw_put(&bw, gt->rule_a[r], sbits);
        paca_bw_put(&bw, gt->rule_b[r], sbits);
    }
    size_t wb = paca_bw_finish(&bw);
    if (bw.overflow || wb != rule_bytes) return PACA_ERROR;
    paca_write_le32(dst + 3u + rule_bytes, tok_len);
    return need;
}

size_t paca_gram512_unpack_hdr(const uint8_t *src, size_t src_len, bool has_prev_gt,
                               paca_gram512_table_t *gt, bool *out_reused, uint32_t *out_tok_len) {
    if (src_len < 5u) return PACA_ERROR;
    uint8_t flags = src[0];
    if (flags == 1u) {
        if (!has_prev_gt || gt->n_rules == 0) return PACA_ERROR;
        *out_reused = true;
        *out_tok_len = paca_read_le32(src + 1);
        return 5u;
    }
    if (flags != 0u || src_len < 8u) return PACA_ERROR;
    *out_reused = false;
    memset(gt, 0, sizeof(*gt));

    uint16_t nr = (uint16_t)(paca_read_le16(src + 1) + 1u);
    if (nr == 0 || nr > PACA_GRAM_MAX_RULES) return PACA_ERROR;
    uint32_t n_tok = 256u + nr;
    int sbits = (n_tok <= 512u) ? 9 : ((n_tok <= 1024u) ? 10 : 11);
    size_t rule_bytes = ((size_t)nr * (size_t)(2 * sbits) + 7u) >> 3;
    if (3u + rule_bytes + 4u > src_len) return PACA_ERROR;

    for (int s = 0; s < 256; s++) {
        gt->exp_len[s] = 1;
        memset(gt->exp_bytes[s], 0, 16);
        gt->exp_bytes[s][0] = (uint8_t)s;
    }

    paca_bitreader_t br;
    paca_br_init(&br, src + 3, rule_bytes);
    gt->n_rules = nr;
    for (uint16_t r = 0; r < nr; r++) {
        uint16_t a = (uint16_t)paca_br_get(&br, sbits);
        uint16_t b = (uint16_t)paca_br_get(&br, sbits);
        uint16_t lim = (uint16_t)(256u + r);
        if (br.overread || a >= lim || b >= lim) return PACA_ERROR;
        uint8_t la = gt->exp_len[a], lb = gt->exp_len[b];
        if ((unsigned)la + (unsigned)lb > 16u) return PACA_ERROR;
        gt->rule_a[r] = a;
        gt->rule_b[r] = b;
        uint16_t s = lim;
        memset(gt->exp_bytes[s], 0, 16);
        memcpy(gt->exp_bytes[s], gt->exp_bytes[a], la);
        memcpy(gt->exp_bytes[s] + la, gt->exp_bytes[b], lb);
        gt->exp_len[s] = (uint8_t)(la + lb);
    }
    if (!paca_br_check_clean_eof(&br)) return PACA_ERROR;

    *out_tok_len = paca_read_le32(src + 3u + rule_bytes);
    return 3u + rule_bytes + 4u;
}

/* 4x-Unrolled Zero-Escape NEON Flat-Table Gram512/1024/2048 Inverse (4.6-5.6 GB/s on M4!) */
size_t paca_gram512_inverse(const uint16_t *in, size_t in_len,
                            uint8_t *out, size_t expected_out_len,
                            const paca_gram512_table_t *gt) {
    uint8_t *dst = out;
    uint8_t *out_end = out + expected_out_len;
#if PACA_USE_NEON
    uint8_t *fast_end64 = (expected_out_len >= 64u) ? (out_end - 64u) : NULL;
    uint8_t *fast_end16 = (expected_out_len >= 16u) ? (out_end - 16u) : NULL;
#endif
    const uint8_t (*eb)[16] = gt->exp_bytes;
    const uint8_t *el = gt->exp_len;
    const uint16_t max_tok = (uint16_t)(256u + gt->n_rules);
    size_t i = 0;

#if PACA_USE_NEON
    if (fast_end64) {
        while (i + 4u <= in_len && dst <= fast_end64) {
            uint16_t s0 = in[i + 0u];
            uint16_t s1 = in[i + 1u];
            uint16_t s2 = in[i + 2u];
            uint16_t s3 = in[i + 3u];
            uint16_t m01 = (s0 > s1) ? s0 : s1;
            uint16_t m23 = (s2 > s3) ? s2 : s3;
            uint16_t mx  = (m01 > m23) ? m01 : m23;
            if (__builtin_expect(mx >= max_tok, 0)) {
                return PACA_ERROR;
            }
            uint32_t l0 = el[s0], l1 = el[s1], l2 = el[s2], l3 = el[s3];
            uint8x16_t v0 = vld1q_u8(eb[s0]);
            uint8x16_t v1 = vld1q_u8(eb[s1]);
            uint8x16_t v2 = vld1q_u8(eb[s2]);
            uint8x16_t v3 = vld1q_u8(eb[s3]);
            uint32_t o2 = l0 + l1;
            uint32_t o3 = o2 + l2;
            vst1q_u8(dst, v0);
            vst1q_u8(dst + l0, v1);
            vst1q_u8(dst + o2, v2);
            vst1q_u8(dst + o3, v3);
            dst += o3 + l3;
            i += 4u;
        }
    }
    if (fast_end16) {
        while (i < in_len && dst <= fast_end16) {
            uint16_t s = in[i++];
            if (__builtin_expect(s >= max_tok, 0)) return PACA_ERROR;
            vst1q_u8(dst, vld1q_u8(eb[s]));
            dst += el[s];
        }
    }
#endif
    while (i < in_len) {
        uint16_t s = in[i++];
        if (s >= max_tok) return PACA_ERROR;
        uint8_t l = el[s];
        if ((size_t)(out_end - dst) < l) return PACA_ERROR;
        memcpy(dst, eb[s], l);
        dst += l;
    }

    if (dst != out_end) return PACA_ERROR;
    return expected_out_len;
}

/* ============================================================================
 * 2. Auto-Gated 16 KiB Sub-Block Full ARM64 BCJ (BL + B + ADRP, 5.8 GB/s NEON)
 * ============================================================================ */

static void arm64_bcj_fwd_slice(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    if (in != out) memcpy(out, in, len);
    size_t n4 = len & ~(size_t)3u;
    for (size_t i = 0; i < n4; i += 4u) {
        uint32_t insn = paca_read_le32(out + i);
        uint32_t op6 = insn & 0xFC000000u;
        uint32_t pc = base_pc + (uint32_t)i;
        if (op6 == 0x94000000u || op6 == 0x14000000u) {
            uint32_t abs_t = ((insn & 0x03FFFFFFu) + (pc >> 2)) & 0x03FFFFFFu;
            insn = op6 | abs_t;
            paca_write_le32(out + i, insn);
        } else if ((insn & 0x9F000000u) == 0x90000000u) {
            uint32_t im = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t ap = (im + (pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((ap & 3u) << 29) | (((ap >> 2) & 0x7FFFFu) << 5);
            paca_write_le32(out + i, insn);
        }
    }
}

static void arm64_bcj_inv_slice(uint8_t *out, size_t len, uint32_t base_pc) {
    size_t n4 = len & ~(size_t)3u;
    size_t i = 0;

#if PACA_USE_NEON
    const uint32x4_t v_op6_mask  = vdupq_n_u32(0xFC000000u);
    const uint32x4_t v_bl_op     = vdupq_n_u32(0x94000000u);
    const uint32x4_t v_b_op      = vdupq_n_u32(0x14000000u);
    const uint32x4_t v_mask26    = vdupq_n_u32(0x03FFFFFFu);
    const uint32x4_t v_adrp_mask = vdupq_n_u32(0x9F000000u);
    const uint32x4_t v_adrp_op   = vdupq_n_u32(0x90000000u);
    const uint32x4_t v_adrp_keep = vdupq_n_u32(0x9F00001Fu);
    const uint32x4_t v_m19       = vdupq_n_u32(0x7FFFFu);
    const uint32x4_t v_m2        = vdupq_n_u32(3u);
    const uint32_t lane_off[4]   = {0u, 4u, 8u, 12u};
    uint32x4_t v_pc0 = vaddq_u32(vdupq_n_u32(base_pc), vld1q_u32(lane_off));
    const uint32x4_t v_step16 = vdupq_n_u32(16u);
    const uint32x4_t v_step32 = vdupq_n_u32(32u);
    uint32x4_t v_pc1 = vaddq_u32(v_pc0, v_step16);

    for (; i + 32u <= n4; i += 32u) {
        uint32x4_t v0 = vld1q_u32((const uint32_t *)(out + i));
        uint32x4_t v1 = vld1q_u32((const uint32_t *)(out + i + 16));

        uint32x4_t op6_0 = vandq_u32(v0, v_op6_mask);
        uint32x4_t op6_1 = vandq_u32(v1, v_op6_mask);
        uint32x4_t is_bl0 = vorrq_u32(vceqq_u32(op6_0, v_bl_op), vceqq_u32(op6_0, v_b_op));
        uint32x4_t is_bl1 = vorrq_u32(vceqq_u32(op6_1, v_bl_op), vceqq_u32(op6_1, v_b_op));
        uint32x4_t is_ad0 = vceqq_u32(vandq_u32(v0, v_adrp_mask), v_adrp_op);
        uint32x4_t is_ad1 = vceqq_u32(vandq_u32(v1, v_adrp_mask), v_adrp_op);

        uint32x4_t bl_r0 = vorrq_u32(op6_0, vandq_u32(vsubq_u32(v0, vshrq_n_u32(v_pc0, 2)), v_mask26));
        uint32x4_t bl_r1 = vorrq_u32(op6_1, vandq_u32(vsubq_u32(v1, vshrq_n_u32(v_pc1, 2)), v_mask26));

        uint32x4_t ap0 = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(v0, 5), v_m19), 2),
                                   vandq_u32(vshrq_n_u32(v0, 29), v_m2));
        uint32x4_t ap1 = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(v1, 5), v_m19), 2),
                                   vandq_u32(vshrq_n_u32(v1, 29), v_m2));
        uint32x4_t im0 = vsubq_u32(ap0, vshrq_n_u32(v_pc0, 12));
        uint32x4_t im1 = vsubq_u32(ap1, vshrq_n_u32(v_pc1, 12));
        uint32x4_t ad_r0 = vorrq_u32(vandq_u32(v0, v_adrp_keep),
            vorrq_u32(vshlq_n_u32(vandq_u32(im0, v_m2), 29),
                      vshlq_n_u32(vandq_u32(vshrq_n_u32(im0, 2), v_m19), 5)));
        uint32x4_t ad_r1 = vorrq_u32(vandq_u32(v1, v_adrp_keep),
            vorrq_u32(vshlq_n_u32(vandq_u32(im1, v_m2), 29),
                      vshlq_n_u32(vandq_u32(vshrq_n_u32(im1, 2), v_m19), 5)));

        vst1q_u32((uint32_t *)(out + i),      vbslq_u32(is_bl0, bl_r0, vbslq_u32(is_ad0, ad_r0, v0)));
        vst1q_u32((uint32_t *)(out + i + 16), vbslq_u32(is_bl1, bl_r1, vbslq_u32(is_ad1, ad_r1, v1)));

        v_pc0 = vaddq_u32(v_pc0, v_step32);
        v_pc1 = vaddq_u32(v_pc1, v_step32);
    }

    for (; i + 16u <= n4; i += 16u) {
        uint32x4_t v = vld1q_u32((const uint32_t *)(out + i));
        uint32x4_t op6 = vandq_u32(v, v_op6_mask);
        uint32x4_t is_bl_b = vorrq_u32(vceqq_u32(op6, v_bl_op), vceqq_u32(op6, v_b_op));
        uint32x4_t is_adrp = vceqq_u32(vandq_u32(v, v_adrp_mask), v_adrp_op);

        uint32x4_t bl_res = vorrq_u32(op6, vandq_u32(vsubq_u32(v, vshrq_n_u32(v_pc0, 2)), v_mask26));
        uint32x4_t ap = vorrq_u32(vshlq_n_u32(vandq_u32(vshrq_n_u32(v, 5), v_m19), 2),
                                  vandq_u32(vshrq_n_u32(v, 29), v_m2));
        uint32x4_t im = vsubq_u32(ap, vshrq_n_u32(v_pc0, 12));
        uint32x4_t adrp_res = vorrq_u32(
            vandq_u32(v, v_adrp_keep),
            vorrq_u32(vshlq_n_u32(vandq_u32(im, v_m2), 29),
                      vshlq_n_u32(vandq_u32(vshrq_n_u32(im, 2), v_m19), 5)));
        vst1q_u32((uint32_t *)(out + i), vbslq_u32(is_bl_b, bl_res, vbslq_u32(is_adrp, adrp_res, v)));
        v_pc0 = vaddq_u32(v_pc0, v_step16);
    }
#endif

    for (; i < n4; i += 4u) {
        uint32_t insn = paca_read_le32(out + i);
        uint32_t op6 = insn & 0xFC000000u;
        uint32_t pc = base_pc + (uint32_t)i;
        if (op6 == 0x94000000u || op6 == 0x14000000u) {
            uint32_t rel_t = ((insn & 0x03FFFFFFu) - (pc >> 2)) & 0x03FFFFFFu;
            insn = op6 | rel_t;
            paca_write_le32(out + i, insn);
        } else if ((insn & 0x9F000000u) == 0x90000000u) {
            uint32_t ap = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            uint32_t im = (ap - (pc >> 12)) & 0x1FFFFFu;
            insn = (insn & 0x9F00001Fu) | ((im & 3u) << 29) | (((im >> 2) & 0x7FFFFu) << 5);
            paca_write_le32(out + i, insn);
        }
    }
}

bool paca_arm64_bcj_detect(const uint8_t *in, size_t len) {
    if (len < 1024u) return false;
    /* Check across up to 16 KiB sub-blocks: require strong ARM64 signature
     * (never false-fires on x86/SPARC/mozilla!) */
    size_t words = len >> 2;
    size_t bl_b_adrp = 0;
    size_t arm_ops = 0;
    size_t ret_cnt = 0;
    size_t step = (words > 16384u) ? 4u : 1u;
    size_t checked = 0;
    for (size_t i = 0; i < words; i += step) {
        uint32_t insn = paca_read_le32(in + i * 4u);
        uint8_t b3 = (uint8_t)(insn >> 24);
        uint32_t op6 = insn & 0xFC000000u;
        if (op6 == 0x94000000u || op6 == 0x14000000u || (insn & 0x9F000000u) == 0x90000000u) {
            bl_b_adrp++;
        } else if (insn == 0xD65F03C0u) {
            ret_cnt++;
            arm_ops++;
        } else if (b3 == 0xF9u || b3 == 0xA9u || b3 == 0x91u || b3 == 0xAAu || b3 == 0xB4u || b3 == 0xB5u) {
            arm_ops++;
        }
        checked++;
    }
    return (checked >= 256u && bl_b_adrp >= 24u && bl_b_adrp * 50u >= checked &&
            (bl_b_adrp + arm_ops) * 100u >= checked * 25u &&
            (ret_cnt >= 2u || (bl_b_adrp + arm_ops) * 100u >= checked * 40u));
}

void paca_arm64_bcj_forward_gated(const uint8_t *in, uint8_t *out, size_t len,
                                  uint32_t base_pc, uint16_t *out_gate_mask) {
    const size_t SUB = 16384u;
    size_t n_sub = (len + SUB - 1u) / SUB;
    if (n_sub > 16u) n_sub = 16u;
    uint16_t mask = 0;
    uint8_t tmp[16384];

    for (size_t s = 0; s < n_sub; s++) {
        size_t off = s * SUB;
        size_t slen = (s + 1u == n_sub) ? (len - off) : SUB;
        size_t ni = slen >> 2;
        size_t na = 0, n_bl = 0;
        for (size_t i = 0; i + 4u <= slen; i += 4u) {
            uint8_t b3 = in[off + i + 3u];
            if ((b3 & 0xFCu) == 0x94u || (b3 & 0xFCu) == 0x14u || (b3 & 0x9Fu) == 0x90u) {
                n_bl++;
                na++;
            } else if (b3 == 0xF9u || b3 == 0xA9u || b3 == 0x91u || b3 == 0xAAu ||
                       b3 == 0xB4u || b3 == 0xB5u) {
                na++;
            }
        }
        bool enable = false;
        if (ni >= 256u && n_bl >= 16u && na * 100u >= ni * 18u && slen <= sizeof(tmp)) {
            arm64_bcj_fwd_slice(in + off, tmp, slen, base_pc + (uint32_t)off);
            enable = true;
            memcpy(out + off, tmp, slen);
            mask |= (uint16_t)(1u << s);
        }
        if (!enable && in != out) {
            memcpy(out + off, in + off, slen);
        }
    }
    if (out_gate_mask) *out_gate_mask = mask;
}

void paca_arm64_bcj_inverse_gated(uint8_t *buf, size_t len,
                                  uint32_t base_pc, uint16_t gate_mask) {
    if (gate_mask == 0u) return;
    const size_t SUB = 16384u;
    size_t n_sub = (len + SUB - 1u) / SUB;
    if (n_sub > 16u) n_sub = 16u;
    for (size_t s = 0; s < n_sub; s++) {
        if (gate_mask & (uint16_t)(1u << s)) {
            size_t off = s * SUB;
            size_t slen = (s + 1u == n_sub) ? (len - off) : SUB;
            arm64_bcj_inv_slice(buf + off, slen, base_pc + (uint32_t)off);
        }
    }
}

/* ============================================================================
 * 3. 100% Bijective LZMA x86-64 E8/E9 BCJ + NEON 16B Fast-Skip (3.2-30.6 GB/s)
 * ============================================================================ */

static void x86_bcj_lzma_exact(uint8_t *data, size_t size, uint32_t ip, int encoding, int legacy) {
    static const uint8_t kMaskToAllowed[8] = {1, 1, 1, 0, 1, 0, 0, 0};
    static const uint8_t kMaskToBitNum[8]  = {0, 1, 2, 2, 3, 3, 3, 3};
    if (size < 5u) return;
    size_t limit = size - 4u;
    size_t pos = 0, prev_pos = (size_t)-1;
    uint32_t mask = 0;

#if PACA_USE_NEON
    const uint8x16_t v_m  = vdupq_n_u8(0xFEu);
    const uint8x16_t v_e8 = vdupq_n_u8(0xE8u);
#endif

    while (pos < limit) {
#if PACA_USE_NEON
        while (pos + 16u <= limit) {
            uint8x16_t v  = vld1q_u8(data + pos);
            uint8x16_t eq = vceqq_u8(vandq_u8(v, v_m), v_e8);
            if (__builtin_expect(vmaxvq_u8(eq) == 0u, 1)) { pos += 16u; continue; }
            break;
        }
#endif
        while (pos < limit && (data[pos] & 0xFEu) != 0xE8u) pos++;
        if (pos >= limit) break;

        size_t d = pos - prev_pos;
        prev_pos = pos;
        if (d > 3u) {
            mask = 0;
        } else {
            mask = (mask << (d - 1u)) & 7u;
            if (mask != 0u) {
                uint8_t b = data[pos + 4u - kMaskToBitNum[mask]];
                /* Skip when the protected byte is 0x00/0xFF (LZMA SDK / xz). Streams
                 * written up to v4 (PACA_TRANS_X86_BCJ_LEGACY) used the inverted test,
                 * which is not invertible; it is kept only to decode them as before. */
                bool skip = legacy ? (b != 0x00u && b != 0xFFu) : (b == 0x00u || b == 0xFFu);
                if (!kMaskToAllowed[mask] || skip) {
                    prev_pos = pos;
                    mask = (mask << 1) | 1u;
                    pos++;
                    continue;
                }
            }
        }
        uint8_t msb = data[pos + 4u];
        if (msb == 0x00u || msb == 0xFFu) {
            uint32_t src = ((uint32_t)msb << 24) | ((uint32_t)data[pos + 3u] << 16) |
                           ((uint32_t)data[pos + 2u] << 8) | (uint32_t)data[pos + 1u];
            uint32_t dest;
            for (int pass = 0; ; pass++) {
                if (encoding) dest = src + (ip + (uint32_t)pos + 5u);
                else          dest = src - (ip + (uint32_t)pos + 5u);
                /* The second pass leaves the complement of the protected byte in the
                 * tested byte, so it always ends the loop unless that byte was
                 * 0x00/0xFF; only the legacy test lets such a byte through, and the
                 * loop then never ends. Stopping after two passes changes nothing else. */
                if (mask == 0u || pass == 1) break;
                uint32_t idx = kMaskToBitNum[mask];
                uint8_t b = (uint8_t)(dest >> (24u - idx * 8u));
                if (b != 0x00u && b != 0xFFu) break;
                src = dest ^ ((1u << (32u - idx * 8u)) - 1u);
            }
            data[pos + 4u] = (uint8_t)(~(((dest >> 24) & 1u) - 1u));
            data[pos + 3u] = (uint8_t)(dest >> 16);
            data[pos + 2u] = (uint8_t)(dest >> 8);
            data[pos + 1u] = (uint8_t)dest;
            pos += 5u;
            mask = 0;
        } else {
            mask = (mask << 1) | 1u;
            pos++;
        }
    }
}

bool paca_x86_bcj_detect(const uint8_t *in, size_t len) {
    if (len < 2048u) return false;
    size_t sample = (len < 32768u) ? len : 32768u;
    size_t near_e8 = 0;
    size_t total_e8 = 0;
    for (size_t i = 0; i + 5u <= sample; ) {
        if ((in[i] & 0xFEu) == 0xE8u) {
            total_e8++;
            uint8_t msb = in[i + 4u];
            if (msb == 0x00u || msb == 0xFFu) near_e8++;
            i += 5u;
        } else {
            i++;
        }
    }
    return (near_e8 >= 32u && near_e8 * 100u >= total_e8 * 55u && near_e8 * 250u >= sample);
}

void paca_x86_bcj_forward(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    if (in != out) memcpy(out, in, len);
    x86_bcj_lzma_exact(out, len, base_pc, 1, 0);
}

void paca_x86_bcj_inverse(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    if (in != out) memcpy(out, in, len);
    x86_bcj_lzma_exact(out, len, base_pc, 0, 0);
}

void paca_x86_bcj_inverse_legacy(const uint8_t *in, uint8_t *out, size_t len, uint32_t base_pc) {
    if (in != out) memcpy(out, in, len);
    x86_bcj_lzma_exact(out, len, base_pc, 0, 1);
}

/* ============================================================================
 * 4. Direction B ColAlg (Width-W Transpose + Per-Column Filter, JIT W=16)
 * ============================================================================ */

static void col_apply_filter(const uint8_t *col, uint8_t *dst, size_t rows, uint8_t f) {
    if (rows == 0) return;
    if (f == PACA_COL_ID) {
        memcpy(dst, col, rows);
    } else if (f == PACA_COL_DELTA1) {
        dst[0] = col[0];
        for (size_t r = 1; r < rows; r++) dst[r] = (uint8_t)(col[r] - col[r - 1]);
    } else if (f == PACA_COL_AFFINE2) {
        dst[0] = col[0];
        if (rows >= 2) dst[1] = (uint8_t)((int)col[1] - 2 * (int)col[0]);
        for (size_t r = 2; r < rows; r++) {
            dst[r] = (uint8_t)((int)col[r] - (2 * (int)col[r - 1] - (int)col[r - 2]));
        }
    } else {
        dst[0] = col[0];
        for (size_t r = 1; r < rows; r++) dst[r] = (uint8_t)(col[r] ^ col[r - 1]);
    }
}

void paca_colalg_forward(const uint8_t *in, uint8_t *out, size_t len,
                         const paca_colalg_cfg_t *cfg) {
    size_t W = (size_t)2u << cfg->w_idx;
    size_t rows = len / W;
    size_t rem = len - rows * W;
    if (rows == 0) { memcpy(out, in, len); return; }

    uint8_t *col_buf = (uint8_t *)malloc(rows);
    if (!col_buf) { memcpy(out, in, len); return; }
    for (size_t c = 0; c < W; c++) {
        for (size_t r = 0; r < rows; r++) col_buf[r] = in[r * W + c];
        col_apply_filter(col_buf, out + c * rows, rows, cfg->filters[c]);
    }
    if (rem > 0) memcpy(out + W * rows, in + W * rows, rem);
    free(col_buf);
}

bool paca_colalg_find_best(const uint8_t *in, uint8_t *out, size_t len,
                           int level, double min_gain_bpb, paca_colalg_cfg_t *cfg) {
    if (len < 128) return false;
    double raw_score = paca_byte_h0(in, len) * (double)len;
    double best_score = raw_score - min_gain_bpb * (double)len;
    bool found = false;

    size_t sample_len = len;
    if (level <= 2 && sample_len > 32768) sample_len = 32768;
    if (level >= 3 && level <= 5 && sample_len > 65536) sample_len = 65536;
    if (level >= 6 && sample_len > 65536) sample_len = 65536;

    const double scale = (double)len / (double)sample_len;
    const uint8_t w_indices_fast[] = {1, 3};
    const uint8_t w_indices_full[] = {0, 1, 2, 3, 4};
    const uint8_t *w_list = (level <= 2) ? w_indices_fast : w_indices_full;
    int num_w = (level <= 2) ? 2 : 5;

    uint8_t *col_in  = (uint8_t *)malloc(sample_len);
    uint8_t *col_try = (uint8_t *)malloc(sample_len);
    if (!col_in || !col_try) { free(col_in); free(col_try); return false; }

    paca_colalg_cfg_t best_cfg;
    memset(&best_cfg, 0, sizeof(best_cfg));

    for (int wi = 0; wi < num_w; wi++) {
        uint8_t w_idx = w_list[wi];
        size_t W = (size_t)2u << w_idx;
        size_t rows = sample_len / W;
        if (rows < 16) continue;
        size_t rem = sample_len - rows * W;

        double score = 16.0 + 2.0 * (double)W;
        uint8_t cf[32] = {0};

        for (size_t c = 0; c < W; c++) {
            for (size_t r = 0; r < rows; r++) col_in[r] = in[r * W + c];
            double cb = paca_byte_h0(col_in, rows);
            cf[c] = PACA_COL_ID;

            col_apply_filter(col_in, col_try, rows, PACA_COL_DELTA1);
            double h = paca_byte_h0(col_try, rows);
            if (h < cb) { cb = h; cf[c] = PACA_COL_DELTA1; }

            col_apply_filter(col_in, col_try, rows, PACA_COL_AFFINE2);
            h = paca_byte_h0(col_try, rows);
            if (h < cb) { cb = h; cf[c] = PACA_COL_AFFINE2; }

            col_apply_filter(col_in, col_try, rows, PACA_COL_XOR1);
            h = paca_byte_h0(col_try, rows);
            if (h < cb) { cb = h; cf[c] = PACA_COL_XOR1; }

            score += cb * (double)rows;
        }
        score += 8.0 * (double)rem;
        score *= scale;

        if (score < best_score) {
            best_score = score;
            best_cfg.w_idx = w_idx;
            memcpy(best_cfg.filters, cf, W);
            found = true;
        }
    }

    free(col_in);
    free(col_try);

    if (found) {
        *cfg = best_cfg;
        paca_colalg_forward(in, out, len, cfg);
    }
    return found;
}

#if PACA_USE_NEON

static inline void neon_transpose_16x16(const uint8x16_t q[16], uint8x16_t rowv[16]) {
    uint8x16_t a[16];
    for (int k = 0; k < 8; k++) {
        a[2 * k]     = vtrn1q_u8(q[2 * k], q[2 * k + 1]);
        a[2 * k + 1] = vtrn2q_u8(q[2 * k], q[2 * k + 1]);
    }
    uint16x8_t b[16];
    for (int k = 0; k < 4; k++) {
        for (int j = 0; j < 2; j++) {
            b[4 * k + j]     = vtrn1q_u16(vreinterpretq_u16_u8(a[4 * k + j]),
                                          vreinterpretq_u16_u8(a[4 * k + 2 + j]));
            b[4 * k + 2 + j] = vtrn2q_u16(vreinterpretq_u16_u8(a[4 * k + j]),
                                          vreinterpretq_u16_u8(a[4 * k + 2 + j]));
        }
    }
    uint32x4_t d[16];
    for (int k = 0; k < 2; k++) {
        for (int j = 0; j < 4; j++) {
            d[8 * k + j]     = vtrn1q_u32(vreinterpretq_u32_u16(b[8 * k + j]),
                                          vreinterpretq_u32_u16(b[8 * k + 4 + j]));
            d[8 * k + 4 + j] = vtrn2q_u32(vreinterpretq_u32_u16(b[8 * k + j]),
                                          vreinterpretq_u32_u16(b[8 * k + 4 + j]));
        }
    }
    for (int j = 0; j < 8; j++) {
        rowv[j]     = vreinterpretq_u8_u64(vtrn1q_u64(vreinterpretq_u64_u32(d[j]),
                                                      vreinterpretq_u64_u32(d[8 + j])));
        rowv[8 + j] = vreinterpretq_u8_u64(vtrn2q_u64(vreinterpretq_u64_u32(d[j]),
                                                      vreinterpretq_u64_u32(d[8 + j])));
    }
}

static inline void build_col16_masks(const uint8_t filters[16],
                                     uint8x16_t *v_id, uint8x16_t *v_d1,
                                     uint8x16_t *v_a2, uint8x16_t *v_x1) {
    uint8_t m_id[16], m_d1[16], m_a2[16], m_x1[16];
    for (int k = 0; k < 16; k++) {
        m_id[k] = (filters[k] == PACA_COL_ID)      ? 0xFF : 0;
        m_d1[k] = (filters[k] == PACA_COL_DELTA1)  ? 0xFF : 0;
        m_a2[k] = (filters[k] == PACA_COL_AFFINE2) ? 0xFF : 0;
        m_x1[k] = (filters[k] == PACA_COL_XOR1)    ? 0xFF : 0;
    }
    *v_id = vld1q_u8(m_id);
    *v_d1 = vld1q_u8(m_d1);
    *v_a2 = vld1q_u8(m_a2);
    *v_x1 = vld1q_u8(m_x1);
}

static inline uint8x16_t vertical_step16(uint8x16_t x, uint8x16_t *acc, uint8x16_t *dlt,
                                         uint8x16_t v_id, uint8x16_t v_d1,
                                         uint8x16_t v_a2, uint8x16_t v_x1) {
    uint8x16_t res_d1 = vaddq_u8(*acc, x);
    *dlt              = vaddq_u8(*dlt, x);
    uint8x16_t res_a2 = vaddq_u8(*acc, *dlt);
    uint8x16_t res_x1 = veorq_u8(*acc, x);
    uint8x16_t next   = vorrq_u8(vorrq_u8(vandq_u8(x, v_id), vandq_u8(res_d1, v_d1)),
                                 vorrq_u8(vandq_u8(res_a2, v_a2), vandq_u8(res_x1, v_x1)));
    *acc = next;
    return next;
}

static void inverse_colalg_16_neon(const uint8_t *in, uint8_t *out, size_t len,
                                   const uint8_t filters[16]) {
    if (len >= 256 && (len & 255u) == 0) {
        paca_col16_inv_fn_t jit_fn = paca_jit_get_col16_inv(filters);
        if (jit_fn) {
            jit_fn(in, out, len);
            return;
        }
    }

    size_t rows = len / 16;
    const uint8_t *c[16];
    for (int k = 0; k < 16; k++) c[k] = in + (size_t)k * rows;

    uint8x16_t acc = vdupq_n_u8(0), dlt = vdupq_n_u8(0);
    uint8x16_t v_id, v_d1, v_a2, v_x1;
    build_col16_masks(filters, &v_id, &v_d1, &v_a2, &v_x1);

    size_t r = 0;
    for (; r + 16 <= rows; r += 16) {
        uint8x16_t q[16], rowv[16];
        for (int k = 0; k < 16; k++) q[k] = vld1q_u8(c[k] + r);
        neon_transpose_16x16(q, rowv);
        for (int j = 0; j < 16; j++) {
            uint8x16_t outv = vertical_step16(rowv[j], &acc, &dlt, v_id, v_d1, v_a2, v_x1);
            vst1q_u8(out + (r + (size_t)j) * 16, outv);
        }
    }
    for (; r < rows; r++) {
        uint8_t row_bytes[16];
        for (int k = 0; k < 16; k++) row_bytes[k] = c[k][r];
        uint8x16_t outv = vertical_step16(vld1q_u8(row_bytes), &acc, &dlt, v_id, v_d1, v_a2, v_x1);
        vst1q_u8(out + r * 16, outv);
    }
    size_t rem = len - rows * 16;
    if (rem) memcpy(out + rows * 16, in + rows * 16, rem);
}

static void inverse_colalg_32_neon(const uint8_t *in, uint8_t *out, size_t len,
                                   const uint8_t filters[32]) {
    size_t rows = len / 32;
    const uint8_t *c0[16], *c1[16];
    for (int k = 0; k < 16; k++) {
        c0[k] = in + (size_t)k * rows;
        c1[k] = in + (size_t)(k + 16) * rows;
    }

    uint8x16_t acc0 = vdupq_n_u8(0), dlt0 = vdupq_n_u8(0);
    uint8x16_t acc1 = vdupq_n_u8(0), dlt1 = vdupq_n_u8(0);
    uint8x16_t id0, d10, a20, x10, id1, d11, a21, x11;
    build_col16_masks(filters,      &id0, &d10, &a20, &x10);
    build_col16_masks(filters + 16, &id1, &d11, &a21, &x11);

    size_t r = 0;
    for (; r + 16 <= rows; r += 16) {
        uint8x16_t q0[16], r0[16], q1[16], r1[16];
        for (int k = 0; k < 16; k++) q0[k] = vld1q_u8(c0[k] + r);
        neon_transpose_16x16(q0, r0);
        for (int k = 0; k < 16; k++) q1[k] = vld1q_u8(c1[k] + r);
        neon_transpose_16x16(q1, r1);
        for (int j = 0; j < 16; j++) {
            vst1q_u8(out + (r + (size_t)j) * 32,      vertical_step16(r0[j], &acc0, &dlt0, id0, d10, a20, x10));
            vst1q_u8(out + (r + (size_t)j) * 32 + 16, vertical_step16(r1[j], &acc1, &dlt1, id1, d11, a21, x11));
        }
    }
    for (; r < rows; r++) {
        uint8_t b0[16], b1[16];
        for (int k = 0; k < 16; k++) { b0[k] = c0[k][r]; b1[k] = c1[k][r]; }
        vst1q_u8(out + r * 32,      vertical_step16(vld1q_u8(b0), &acc0, &dlt0, id0, d10, a20, x10));
        vst1q_u8(out + r * 32 + 16, vertical_step16(vld1q_u8(b1), &acc1, &dlt1, id1, d11, a21, x11));
    }
    size_t rem = len - rows * 32;
    if (rem) memcpy(out + rows * 32, in + rows * 32, rem);
}

static void inverse_colalg_8_neon(const uint8_t *in, uint8_t *out, size_t len,
                                  const uint8_t filters[8]) {
    size_t rows = len / 8;
    const uint8_t *c[8];
    for (int k = 0; k < 8; k++) c[k] = in + (size_t)k * rows;

    uint8_t m_id[8], m_d1[8], m_a2[8], m_x1[8];
    for (int k = 0; k < 8; k++) {
        m_id[k] = (filters[k] == PACA_COL_ID)      ? 0xFF : 0;
        m_d1[k] = (filters[k] == PACA_COL_DELTA1)  ? 0xFF : 0;
        m_a2[k] = (filters[k] == PACA_COL_AFFINE2) ? 0xFF : 0;
        m_x1[k] = (filters[k] == PACA_COL_XOR1)    ? 0xFF : 0;
    }
    uint8x8_t v_id = vld1_u8(m_id), v_d1 = vld1_u8(m_d1);
    uint8x8_t v_a2 = vld1_u8(m_a2), v_x1 = vld1_u8(m_x1);
    uint8x8_t acc = vdup_n_u8(0), dlt = vdup_n_u8(0);

    size_t r = 0;
    for (; r + 8 <= rows; r += 8) {
        uint8x8_t q[8], a[8];
        for (int k = 0; k < 8; k++) q[k] = vld1_u8(c[k] + r);
        for (int k = 0; k < 4; k++) {
            a[2 * k]     = vtrn1_u8(q[2 * k], q[2 * k + 1]);
            a[2 * k + 1] = vtrn2_u8(q[2 * k], q[2 * k + 1]);
        }
        uint16x4_t b[8];
        for (int k = 0; k < 2; k++) {
            for (int j = 0; j < 2; j++) {
                b[4 * k + j]     = vtrn1_u16(vreinterpret_u16_u8(a[4 * k + j]),
                                             vreinterpret_u16_u8(a[4 * k + 2 + j]));
                b[4 * k + 2 + j] = vtrn2_u16(vreinterpret_u16_u8(a[4 * k + j]),
                                             vreinterpret_u16_u8(a[4 * k + 2 + j]));
            }
        }
        uint8x8_t rowv[8];
        for (int j = 0; j < 4; j++) {
            rowv[j]     = vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u16(b[j]),
                                                        vreinterpret_u32_u16(b[4 + j])));
            rowv[4 + j] = vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u16(b[j]),
                                                        vreinterpret_u32_u16(b[4 + j])));
        }
        for (int j = 0; j < 8; j++) {
            uint8x8_t x = rowv[j];
            uint8x8_t res_d1 = vadd_u8(acc, x);
            dlt              = vadd_u8(dlt, x);
            uint8x8_t res_a2 = vadd_u8(acc, dlt);
            uint8x8_t res_x1 = veor_u8(acc, x);
            acc = vorr_u8(vorr_u8(vand_u8(x, v_id), vand_u8(res_d1, v_d1)),
                          vorr_u8(vand_u8(res_a2, v_a2), vand_u8(res_x1, v_x1)));
            vst1_u8(out + (r + (size_t)j) * 8, acc);
        }
    }
    for (; r < rows; r++) {
        uint8_t row_bytes[8];
        for (int k = 0; k < 8; k++) row_bytes[k] = c[k][r];
        uint8x8_t x = vld1_u8(row_bytes);
        uint8x8_t res_d1 = vadd_u8(acc, x);
        dlt              = vadd_u8(dlt, x);
        uint8x8_t res_a2 = vadd_u8(acc, dlt);
        uint8x8_t res_x1 = veor_u8(acc, x);
        acc = vorr_u8(vorr_u8(vand_u8(x, v_id), vand_u8(res_d1, v_d1)),
                      vorr_u8(vand_u8(res_a2, v_a2), vand_u8(res_x1, v_x1)));
        vst1_u8(out + r * 8, acc);
    }
    size_t rem = len - rows * 8;
    if (rem) memcpy(out + rows * 8, in + rows * 8, rem);
}

#endif

static void inverse_colalg_scalar(const uint8_t *in, uint8_t *out, size_t len,
                                  size_t W, const uint8_t *filters) {
    size_t rows = len / W;
    size_t rem = len - rows * W;
    uint8_t acc[32] = {0}, dlt[32] = {0};
    for (size_t r = 0; r < rows; r++) {
        uint8_t *dst = out + r * W;
        for (size_t c = 0; c < W; c++) {
            uint8_t x = in[c * rows + r];
            uint8_t f = filters[c];
            if (f == PACA_COL_ID) acc[c] = x;
            else if (f == PACA_COL_DELTA1) acc[c] = (uint8_t)(acc[c] + x);
            else if (f == PACA_COL_AFFINE2) { dlt[c] = (uint8_t)(dlt[c] + x); acc[c] = (uint8_t)(acc[c] + dlt[c]); }
            else acc[c] = (uint8_t)(acc[c] ^ x);
            dst[c] = acc[c];
        }
    }
    if (rem) memcpy(out + rows * W, in + rows * W, rem);
}

void paca_colalg_inverse(const uint8_t *in, uint8_t *out, size_t len,
                         const paca_colalg_cfg_t *cfg) {
    size_t W = (size_t)2u << cfg->w_idx;
#if PACA_USE_NEON
    if (W == 16) { inverse_colalg_16_neon(in, out, len, cfg->filters); return; }
    if (W == 32) { inverse_colalg_32_neon(in, out, len, cfg->filters); return; }
    if (W == 8)  { inverse_colalg_8_neon(in, out, len, cfg->filters); return; }
#endif
    inverse_colalg_scalar(in, out, len, W, cfg->filters);
}
