#include "paca_internal.h"
#include "paca_mf.h"
#include "paca_fast.h"

#include <stdlib.h>

/* ============================================================================
 * 3-Tier Bit-Exact CRC32C (ARMv8 / SSE4.2 4-Way Parallel + Portable Slicing-by-8)
 * ============================================================================ */

static uint32_t g_crc32c_sb8[8][256];
static bool     g_crc32c_sb8_ready = false;

static void init_crc32c_sb8(void) {
    if (__builtin_expect(g_crc32c_sb8_ready, 1)) return;
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0x82F63B78u & (uint32_t)-(int32_t)(c & 1u));
        }
        g_crc32c_sb8[0][i] = c;
    }
    for (int t = 1; t < 8; t++) {
        for (uint32_t i = 0; i < 256u; i++) {
            uint32_t c = g_crc32c_sb8[t - 1][i];
            g_crc32c_sb8[t][i] = (c >> 8) ^ g_crc32c_sb8[0][c & 0xFFu];
        }
    }
    g_crc32c_sb8_ready = true;
}

uint32_t paca_crc32c_sw_sb8(uint32_t crc, const uint8_t *data, size_t len) {
    init_crc32c_sb8();
    size_t i = 0;
    while (i + 8u <= len) {
        uint32_t lo = paca_read_le32(data + i) ^ crc;
        uint32_t hi = paca_read_le32(data + i + 4u);
        crc = g_crc32c_sb8[7][ lo        & 0xFFu] ^
              g_crc32c_sb8[6][(lo >>  8) & 0xFFu] ^
              g_crc32c_sb8[5][(lo >> 16) & 0xFFu] ^
              g_crc32c_sb8[4][(lo >> 24) & 0xFFu] ^
              g_crc32c_sb8[3][ hi        & 0xFFu] ^
              g_crc32c_sb8[2][(hi >>  8) & 0xFFu] ^
              g_crc32c_sb8[1][(hi >> 16) & 0xFFu] ^
              g_crc32c_sb8[0][(hi >> 24) & 0xFFu];
        i += 8u;
    }
    while (i < len) {
        crc = (crc >> 8) ^ g_crc32c_sb8[0][(crc ^ data[i]) & 0xFFu];
        i++;
    }
    return crc;
}

#if PACA_USE_ARM64_CRC32 || PACA_USE_SSE42_CRC32

static uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0;
    int idx = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[idx];
        vec >>= 1;
        idx++;
    }
    return sum;
}

static void gf2_mat_sq(uint32_t dst[32], const uint32_t src[32]) {
    for (int n = 0; n < 32; n++) dst[n] = gf2_mat_vec(src, src[n]);
}

static uint32_t g_crc_mat4096[32];
static bool     g_crc_mat_ready = false;

static void init_crc_mat4096(void) {
    if (__builtin_expect(g_crc_mat_ready, 1)) return;
    uint32_t odd[32], even[32];
    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; n++) { odd[n] = row; row <<= 1; }
    gf2_mat_sq(even, odd);
    gf2_mat_sq(odd, even);
    gf2_mat_sq(even, odd);
    for (int k = 0; k < 6; k++) {
        gf2_mat_sq(odd, even);
        gf2_mat_sq(even, odd);
    }
    memcpy(g_crc_mat4096, even, sizeof(g_crc_mat4096));
    g_crc_mat_ready = true;
}

#endif

uint32_t paca_crc32c_update_parallel(uint32_t crc, const uint8_t *data, size_t len) {
#if PACA_USE_ARM64_CRC32
    if (len >= 16384u) {
        init_crc_mat4096();
        while (len >= 16384u) {
            uint32_t c0 = crc, c1 = 0, c2 = 0, c3 = 0;
            const uint8_t *p0 = data;
            const uint8_t *p1 = data + 4096;
            const uint8_t *p2 = data + 8192;
            const uint8_t *p3 = data + 12288;
            for (size_t i = 0; i < 4096; i += 16) {
                uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
                memcpy(&a0, p0 + i, 8);     memcpy(&a1, p1 + i, 8);
                memcpy(&a2, p2 + i, 8);     memcpy(&a3, p3 + i, 8);
                c0 = __crc32cd(c0, a0);     c1 = __crc32cd(c1, a1);
                c2 = __crc32cd(c2, a2);     c3 = __crc32cd(c3, a3);
                memcpy(&b0, p0 + i + 8, 8); memcpy(&b1, p1 + i + 8, 8);
                memcpy(&b2, p2 + i + 8, 8); memcpy(&b3, p3 + i + 8, 8);
                c0 = __crc32cd(c0, b0);     c1 = __crc32cd(c1, b1);
                c2 = __crc32cd(c2, b2);     c3 = __crc32cd(c3, b3);
            }
            crc = gf2_mat_vec(g_crc_mat4096, c0) ^ c1;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c2;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ c3;
            data += 16384;
            len  -= 16384;
        }
    }
#elif PACA_USE_SSE42_CRC32
    if (len >= 16384u) {
        init_crc_mat4096();
        while (len >= 16384u) {
            uint64_t c0 = (uint64_t)crc, c1 = 0, c2 = 0, c3 = 0;
            const uint8_t *p0 = data;
            const uint8_t *p1 = data + 4096;
            const uint8_t *p2 = data + 8192;
            const uint8_t *p3 = data + 12288;
            for (size_t i = 0; i < 4096; i += 16) {
                uint64_t a0, a1, a2, a3, b0, b1, b2, b3;
                memcpy(&a0, p0 + i, 8);     memcpy(&a1, p1 + i, 8);
                memcpy(&a2, p2 + i, 8);     memcpy(&a3, p3 + i, 8);
                c0 = _mm_crc32_u64(c0, a0); c1 = _mm_crc32_u64(c1, a1);
                c2 = _mm_crc32_u64(c2, a2); c3 = _mm_crc32_u64(c3, a3);
                memcpy(&b0, p0 + i + 8, 8); memcpy(&b1, p1 + i + 8, 8);
                memcpy(&b2, p2 + i + 8, 8); memcpy(&b3, p3 + i + 8, 8);
                c0 = _mm_crc32_u64(c0, b0); c1 = _mm_crc32_u64(c1, b1);
                c2 = _mm_crc32_u64(c2, b2); c3 = _mm_crc32_u64(c3, b3);
            }
            crc = gf2_mat_vec(g_crc_mat4096, (uint32_t)c0) ^ (uint32_t)c1;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ (uint32_t)c2;
            crc = gf2_mat_vec(g_crc_mat4096, crc) ^ (uint32_t)c3;
            data += 16384;
            len  -= 16384;
        }
    }
#endif
    return paca_crc32c_hw(crc, data, len);
}

uint32_t paca_crc32c_parallel(const uint8_t *data, size_t len) {
    return ~paca_crc32c_update_parallel(0xFFFFFFFFu, data, len);
}

uint32_t paca_crc32c(const uint8_t *data, size_t len) {
    return paca_crc32c_parallel(data, len);
}

/* ============================================================================
 * Helpers: Constant Block, ColAlg Header, Reuse Cache Copy/Reset
 * ============================================================================ */

static inline bool is_block_constant(const uint8_t *buf, size_t len) {
    if (len == 0) return false;
    uint8_t c = buf[0];
    uint64_t pat = (uint64_t)c * 0x0101010101010101ULL;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, buf + i, 8);
        if (v != pat) return false;
        i += 8;
    }
    while (i < len) {
        if (buf[i] != c) return false;
        i++;
    }
    return true;
}

static size_t pack_colalg_hdr(const paca_colalg_cfg_t *cfg, uint8_t out_hdr[16]) {
    size_t W = (size_t)2u << cfg->w_idx;
    size_t fbytes = (W + 3u) >> 2;
    out_hdr[0] = cfg->w_idx;
    memset(out_hdr + 1, 0, fbytes);
    for (size_t c = 0; c < W; c++) {
        out_hdr[1 + (c >> 2)] |= (uint8_t)((cfg->filters[c] & 3u) << ((c & 3u) * 2u));
    }
    return 1 + fbytes;
}

static size_t unpack_colalg_hdr(const uint8_t *src, size_t src_len, paca_colalg_cfg_t *cfg) {
    if (src_len < 2) return PACA_ERROR;
    uint8_t w_idx = src[0];
    if (w_idx > 4u) return PACA_ERROR;
    size_t W = (size_t)2u << w_idx;
    size_t fbytes = (W + 3u) >> 2;
    if (src_len < 1 + fbytes) return PACA_ERROR;
    if (w_idx == 0u && (src[1] & 0xF0u) != 0u) return PACA_ERROR;

    memset(cfg, 0, sizeof(*cfg));
    cfg->w_idx = w_idx;
    for (size_t c = 0; c < W; c++) {
        cfg->filters[c] = (uint8_t)((src[1 + (c >> 2)] >> ((c & 3u) * 2u)) & 3u);
    }
    return 1 + fbytes;
}

static void reuse_reset_valid(paca_lz_reuse_t *r) {
    r->lit_o0.valid = false;
    for (int i = 0; i < 4; i++) r->lit_post[i].valid = false;
    for (int i = 0; i < 4; i++) r->ll[i].valid = false;
    for (int i = 0; i < 8; i++) r->ml[i].valid = false;
    for (int i = 0; i < 4; i++) r->off[i].valid = false;
    r->align4.valid      = false;
    r->align2.valid      = false;
    r->gram_hi.valid     = false;
    for (int b = 0; b < 8; b++) r->gram_bank_o0[b].valid = false;
    for (int b = 0; b < 2; b++) r->gram_bank_o1[b].valid = false;
    r->gram_joint.valid  = false;
    r->lit_o1.valid      = false;
    r->lit_o15.valid      = false;
    r->img2d.sym_o1.valid = false;
}

static inline void copy_o0_enc(paca_tans_o0_cache_t *d, const paca_tans_o0_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log = s->table_log;
        d->max_sym   = s->max_sym;
        memcpy(d->freqs, s->freqs, s->max_sym * sizeof(uint16_t));
    }
}

static inline void copy_o1_enc(paca_tans_o1_cache_t *d, const paca_tans_o1_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log    = s->table_log;
        d->num_clusters = s->num_clusters;
        memcpy(d->ctx_lut, s->ctx_lut, 256);
        memcpy(d->freqs, s->freqs, s->num_clusters * sizeof(uint16_t[256]));
    }
}

static inline void copy_o15_enc(paca_tans_o15_cache_t *d, const paca_tans_o15_cache_t *s) {
    d->valid = s->valid;
    if (s->valid) {
        d->table_log    = s->table_log;
        d->num_clusters = s->num_clusters;
        memcpy(d->p2_cls, s->p2_cls, 256);
        memcpy(d->ctx_lut, s->ctx_lut, 1024);
        memcpy(d->freqs, s->freqs, s->num_clusters * sizeof(uint16_t[256]));
    }
}

static inline void copy_gj_enc(paca_tans_gram_cache_t *d, const paca_tans_gram_cache_t *s) {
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

static inline void gram_fill_last_byte(const paca_gram512_table_t *gt, uint8_t out_lb[PACA_GRAM_MAX_TOK]) {
    for (uint32_t t = 0; t < 256u; t++) out_lb[t] = (uint8_t)t;
    for (uint32_t r = 0; r < gt->n_rules; r++) out_lb[256u + r] = out_lb[gt->rule_b[r]];
}

static void reuse_copy_enc(paca_lz_reuse_t *d, const paca_lz_reuse_t *s) {
    copy_o0_enc(&d->lit_o0, &s->lit_o0);
    for (int i = 0; i < 4; i++) copy_o0_enc(&d->lit_post[i], &s->lit_post[i]);
    for (int i = 0; i < 4; i++) copy_o0_enc(&d->ll[i], &s->ll[i]);
    for (int i = 0; i < 8; i++) copy_o0_enc(&d->ml[i], &s->ml[i]);
    for (int i = 0; i < 4; i++) copy_o0_enc(&d->off[i], &s->off[i]);
    copy_o0_enc(&d->align4, &s->align4);
    copy_o0_enc(&d->align2, &s->align2);
    copy_o0_enc(&d->gram_hi, &s->gram_hi);
    for (int b = 0; b < 8; b++) copy_o0_enc(&d->gram_bank_o0[b], &s->gram_bank_o0[b]);
    for (int b = 0; b < 2; b++) copy_o1_enc(&d->gram_bank_o1[b], &s->gram_bank_o1[b]);
    copy_gj_enc(&d->gram_joint, &s->gram_joint);
    copy_o1_enc(&d->lit_o1, &s->lit_o1);
    copy_o15_enc(&d->lit_o15, &s->lit_o15);
    copy_o1_enc(&d->img2d.sym_o1, &s->img2d.sym_o1);
}

static uint32_t fast_lz4_hit_pct(const uint8_t *in, size_t len) {
    size_t n = (len < 4096u) ? len : 4096u;
    if (n < 16u) return 0u;
    uint32_t ht[1024];
    memset(ht, 0, sizeof(ht));
    uint32_t hits = 0;
    for (size_t i = 0; i + 4u <= n; i++) {
        uint32_t v = paca_read_le32(in + i);
        uint32_t h = (v * 2654435761u) >> 22;
        if (ht[h] == (v | 1u)) hits++;
        else ht[h] = v | 1u;
    }
    return (hits * 100u) / (uint32_t)(n - 3u);
}

/* ============================================================================
 * Public API: Size Bounds & Header Validation
 * ============================================================================ */

size_t paca_max_compressed_size(size_t src_len) {
    size_t blk_cap = PACA_DEFAULT_BLK_SIZE;
    size_t num_blocks = (src_len == 0) ? 0 : ((src_len + blk_cap - 1) / blk_cap);
    size_t v3_max = PACA_HEADER_SIZE + num_blocks * 5u + src_len + 128u;
    size_t tb_max = paca_turbo_max_compressed_size(src_len);
    return (tb_max > v3_max) ? tb_max : v3_max;
}

static inline bool is_turbo_magic(const uint8_t *src, size_t src_len) {
    return src && src_len >= 4u &&
           src[0] == 'P' && src[1] == 'T' && src[2] == 'B' && src[3] == '5';
}

typedef struct {
    uint8_t  version;
    uint8_t  blk_log2; /* version 3: block log2; version 4: ultra_mode */
    uint64_t orig_size;
    uint32_t orig_crc32;
    uint32_t comp_crc32;
    uint32_t num_blocks;
    size_t   blk_cap;
} paca_frame_hdr_t;

static bool parse_and_validate_frame(const uint8_t *src, size_t src_len, paca_frame_hdr_t *hdr) {
    if (!src || src_len < PACA_HEADER_SIZE) return false;

    uint32_t stored_hcrc = paca_read_le32(src + 28);
    if (stored_hcrc != paca_crc32c(src, 28)) return false;

    if (src[0] != PACA_MAGIC_0 || src[1] != PACA_MAGIC_1 ||
        src[2] != PACA_MAGIC_2 || src[3] != PACA_MAGIC_3) {
        return false;
    }
    uint8_t version = src[4];
    if (version != PACA_FORMAT_VERSION && version != PACA_FORMAT_VERSION_ULTRA) return false;
    if (src[5] != PACA_FLAG_CRC32C) return false;
    uint8_t field6 = src[6];
    if (src[7] != 0u) return false;

    uint64_t orig_size  = paca_read_le64(src + 8);
    uint32_t orig_crc32 = paca_read_le32(src + 16);
    uint32_t num_blocks = paca_read_le32(src + 20);
    uint32_t comp_crc32 = paca_read_le32(src + 24);
    size_t   blk_cap    = 0;

    if (version == PACA_FORMAT_VERSION_ULTRA) {
        if (field6 != PACA_ULTRA_MODE_BWT && field6 != PACA_ULTRA_MODE_LZ) return false;
        if (orig_size == 0 || orig_size > (uint64_t)SIZE_MAX) return false;
        if (num_blocks != 0u || src_len <= PACA_HEADER_SIZE) return false;
        if (paca_crc32c(src + PACA_HEADER_SIZE, src_len - PACA_HEADER_SIZE) != comp_crc32) {
            return false;
        }
    } else {
        if (field6 < PACA_MIN_BLK_LOG2 || field6 > PACA_MAX_BLK_LOG2) return false;
        blk_cap = (size_t)1u << field6;
        if (orig_size == 0) {
            if (num_blocks != 0 || orig_crc32 != 0 || comp_crc32 != 0 || src_len != PACA_HEADER_SIZE) {
                return false;
            }
        } else {
            if (orig_size > (uint64_t)SIZE_MAX) return false;
            uint64_t exp_blocks = (orig_size - 1u) / (uint64_t)blk_cap + 1u;
            if (exp_blocks != (uint64_t)num_blocks) return false;

            size_t table_bytes = (size_t)num_blocks * 4u;
            if ((uint64_t)num_blocks > (uint64_t)(src_len - PACA_HEADER_SIZE) / 4u) return false;
            size_t payload_off = PACA_HEADER_SIZE + table_bytes;

            size_t sum_comp = 0;
            for (uint32_t b = 0; b < num_blocks; b++) {
                uint32_t csz = paca_read_le32(src + PACA_HEADER_SIZE + (size_t)b * 4u);
                if (csz < 1u) return false;
                if (csz > src_len - payload_off - sum_comp) return false;
                sum_comp += csz;
            }
            if (payload_off + sum_comp != src_len) return false;

            if (paca_crc32c(src + PACA_HEADER_SIZE, src_len - PACA_HEADER_SIZE) != comp_crc32) {
                return false;
            }
        }
    }

    hdr->version    = version;
    hdr->blk_log2   = field6;
    hdr->orig_size  = orig_size;
    hdr->orig_crc32 = orig_crc32;
    hdr->comp_crc32 = comp_crc32;
    hdr->num_blocks = num_blocks;
    hdr->blk_cap    = blk_cap;
    return true;
}

size_t paca_decompressed_size(const uint8_t *src, size_t src_len) {
    if (is_turbo_magic(src, src_len)) {
        return paca_turbo_decompressed_size(src, src_len);
    }
    paca_frame_hdr_t hdr;
    if (!parse_and_validate_frame(src, src_len, &hdr)) return PACA_ERROR;
    return (size_t)hdr.orig_size;
}

/* ============================================================================
 * Thread-Local Persistent Encoder State (Fast -1/-3/-6 Zero-Alloc Reuse!)
 * ============================================================================ */

static PACA_THREAD_LOCAL paca_mf_ctx_t   *g_tls_mf_fast = NULL; /* level 1..6 persistent ctx */
static PACA_THREAD_LOCAL paca_lz_reuse_t *g_tls_enc_cur = NULL;
static PACA_THREAD_LOCAL paca_lz_reuse_t *g_tls_enc_try = NULL;
static PACA_THREAD_LOCAL paca_lz_reuse_t *g_tls_enc_win = NULL;

static bool ensure_enc_reuse_bufs(void) {
    if (!g_tls_enc_cur) g_tls_enc_cur = (paca_lz_reuse_t *)calloc(1, sizeof(paca_lz_reuse_t));
    if (!g_tls_enc_try) g_tls_enc_try = (paca_lz_reuse_t *)calloc(1, sizeof(paca_lz_reuse_t));
    if (!g_tls_enc_win) g_tls_enc_win = (paca_lz_reuse_t *)calloc(1, sizeof(paca_lz_reuse_t));
    return (g_tls_enc_cur && g_tls_enc_try && g_tls_enc_win);
}

/* ============================================================================
 * Fast Mid-Tier Encoder (Levels 2..6: PF_BLK_FAST_LZ + Specialized Modes)
 * ============================================================================ */

static PACA_THREAD_LOCAL pf_mf_ctx_t *g_tls_pf_mf_id  = NULL;
static PACA_THREAD_LOCAL pf_mf_ctx_t *g_tls_pf_mf_bcj = NULL;
static PACA_THREAD_LOCAL pf_reuse_t  *g_tls_pf_cur    = NULL;
static PACA_THREAD_LOCAL pf_reuse_t  *g_tls_pf_try    = NULL;
static PACA_THREAD_LOCAL pf_reuse_t  *g_tls_pf_win    = NULL;

static bool ensure_pf_enc_tls(int level) {
    if (!g_tls_pf_cur)   g_tls_pf_cur   = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (!g_tls_pf_try)   g_tls_pf_try   = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (!g_tls_pf_win)   g_tls_pf_win   = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
    if (level <= 6 && !g_tls_pf_mf_id) g_tls_pf_mf_id = pf_mf_create(level, 16u * 1024u * 1024u);
    return g_tls_pf_cur && g_tls_pf_try && g_tls_pf_win && (level > 6 || g_tls_pf_mf_id);
}

static size_t paca_compress_fast(const uint8_t *src, size_t src_len,
                                 uint8_t *dst, size_t dst_cap, int level) {
    bool use_dp = (level >= 8);
    uint8_t blk_log2 = PACA_DEFAULT_BLK_LOG2;
    if (use_dp && src_len >= 4u * 1024u * 1024u) {
        bool is_tar = (src_len >= 512u && memcmp(src + 257, "ustar", 5) == 0);
        blk_log2 = is_tar ? 19u : 20u; /* 1 MiB on homogeneous, 512 KiB on heterogeneous tar */
    } else if (level >= 6 && src_len >= 2u * 1024u * 1024u) {
        blk_log2 = 19u;
    }
    size_t  blk_cap  = (size_t)1u << blk_log2;

    if (src_len == 0u) {
        if (dst_cap < PACA_HEADER_SIZE) return 0;
        dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
        dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
        dst[4] = PACA_FORMAT_VERSION;
        dst[5] = PACA_FLAG_CRC32C;
        dst[6] = blk_log2;
        dst[7] = 0;
        paca_write_le64(dst + 8, 0);
        paca_write_le32(dst + 16, 0);
        paca_write_le32(dst + 20, 0);
        paca_write_le32(dst + 24, 0);
        paca_write_le32(dst + 28, paca_crc32c(dst, 28));
        return PACA_HEADER_SIZE;
    }

    uint32_t num_blocks = (uint32_t)((src_len + blk_cap - 1u) / blk_cap);
    size_t header_and_table = PACA_HEADER_SIZE + (size_t)num_blocks * 4u;
    if (dst_cap < header_and_table) return 0;

    uint32_t orig_crc = paca_crc32c(src, src_len);

    dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
    dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
    dst[4] = PACA_FORMAT_VERSION;
    dst[5] = PACA_FLAG_CRC32C;
    dst[6] = blk_log2;
    dst[7] = 0;
    paca_write_le64(dst + 8, (uint64_t)src_len);
    paca_write_le32(dst + 16, orig_crc);
    paca_write_le32(dst + 20, num_blocks);
    paca_write_le32(dst + 24, 0);
    paca_write_le32(dst + 28, 0);

    if (!ensure_pf_enc_tls(level)) return 0;
    pf_mf_ctx_t *mf_id = NULL;
    paca_mf_ctx_t *v3_mf_id  = NULL;
    paca_mf_ctx_t *v3_mf_bcj = NULL;
    if (use_dp) {
        size_t dp_win = (src_len < PACA_MAX_WINDOW) ? src_len : PACA_MAX_WINDOW;
        if (dp_win < blk_cap) dp_win = blk_cap;
        v3_mf_id = paca_mf_create(9, blk_cap, dp_win);
        if (!v3_mf_id) return 0;
    } else {
        mf_id = g_tls_pf_mf_id;
        pf_mf_reset(mf_id);
    }

    pf_reuse_t *reuse_cur = g_tls_pf_cur;
    pf_reuse_t *reuse_try = g_tls_pf_try;
    pf_reuse_t *reuse_win = g_tls_pf_win;
    pf_reuse_reset(reuse_cur);

    size_t max_win;
    if (use_dp)          max_win = PACA_LDM_MAX_WINDOW;
    else if (level <= 2) max_win = 4u * 1024u * 1024u;
    else if (level <= 5) max_win = 8u * 1024u * 1024u;
    else                 max_win = 16u * 1024u * 1024u;

    size_t cand_cap = blk_cap + 65536u;
    uint8_t *best_buf = (uint8_t *)malloc(cand_cap);
    uint8_t *try_buf  = (uint8_t *)malloc(cand_cap);
    if (!best_buf || !try_buf) {
        free(best_buf); free(try_buf);
        paca_mf_destroy(v3_mf_id);
        return 0;
    }

    uint8_t *bcj_win = NULL;
    size_t   bcj_win_cap = 0;
    size_t   bcj_used = 0;
    uint8_t  prev_bcj_type = 0;

    paca_img2d_geom_t img2d_hint;
    memset(&img2d_hint, 0, sizeof(img2d_hint));
    int struct_hint_W = 0;

    size_t out_pos = header_and_table;

    for (uint32_t b = 0; b < num_blocks; b++) {
        size_t blk_off = (size_t)b * blk_cap;
        size_t raw_len = (blk_off + blk_cap <= src_len) ? blk_cap : (src_len - blk_off);
        const uint8_t *blk_src = src + blk_off;

        size_t best_sz = 1u + raw_len;
        bool have_best = false;
        int win_kind = 0;
        bool winner_is_lz = false;
        paca_img2d_geom_t cur_img2d_geom;
        memset(&cur_img2d_geom, 0, sizeof(cur_img2d_geom));
        int cur_struct_W = 0;

        if (is_block_constant(blk_src, raw_len)) {
            best_buf[0] = PACA_BLK_RLE_CONST;
            best_buf[1] = blk_src[0];
            best_sz = 2u;
            have_best = true;
        } else {
            bool strong_specialized = false;

            if (level >= 2 && raw_len >= 512u) {
                size_t sz_col = paca_columnar_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                if (sz_col != PACA_ERROR && sz_col < best_sz) {
                    best_sz = sz_col;
                    have_best = true;
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                    if (sz_col * 8u < raw_len * 3u) strong_specialized = true;
                }
            }

            bool img2d_won = false;
            if (level >= 3 && !strong_specialized && raw_len >= 16384u) {
                paca_img2d_geom_t g2d;
                bool have_g = false;
                if (img2d_hint.triggered && raw_len >= (size_t)img2d_hint.align + 16u * (size_t)img2d_hint.row_px) {
                    g2d = img2d_hint;
                    have_g = true;
                } else {
                    have_g = paca_img2d_detect(blk_src, raw_len, &g2d);
                }
                if (have_g) {
                    copy_o1_enc(&reuse_try->img2d.sym_o1, &reuse_cur->img2d.sym_o1);
                    size_t sz_2d = paca_img2d_compress_block(blk_src, raw_len, &g2d, level, &reuse_try->img2d, try_buf, cand_cap);
                    if (sz_2d != PACA_ERROR && sz_2d < best_sz) {
                        best_sz = sz_2d;
                        have_best = true;
                        win_kind = 5;
                        cur_img2d_geom = g2d;
                        img2d_won = true;
                        copy_o1_enc(&reuse_win->img2d.sym_o1, &reuse_try->img2d.sym_o1);
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        if (sz_2d * 8u < raw_len * 5u) strong_specialized = true;
                    }
                }
            }

            bool det_arm64 = !strong_specialized && (level >= 3) && paca_arm64_bcj_detect(blk_src, raw_len);
            bool det_x86   = !strong_specialized && (level >= 3) && !det_arm64 && paca_x86_bcj_detect(blk_src, raw_len);

            bool struct_won = false;
            if (level >= 3 && !strong_specialized && !img2d_won && !det_arm64 && !det_x86 && raw_len >= 4096u &&
                (struct_hint_W >= 2 || fast_lz4_hit_pct(blk_src, raw_len) < 18u)) {
                int W = (struct_hint_W >= 2) ? struct_hint_W : paca_struct_detect(blk_src, raw_len);
                if (W >= 2 && W <= 64) {
                    int phase = (struct_hint_W == W) ? (int)(((size_t)W - (blk_off % (size_t)W)) % (size_t)W) : 0;
                    size_t sz_st = paca_struct_compress_block(blk_src, raw_len, W, phase, level, try_buf, cand_cap);
                    if (sz_st != PACA_ERROR && sz_st < best_sz) {
                        best_sz = sz_st;
                        have_best = true;
                        win_kind = 6;
                        cur_struct_W = W;
                        struct_won = true;
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        if (sz_st * 8u < raw_len * 5u && fast_lz4_hit_pct(blk_src, raw_len) < 18u) {
                            strong_specialized = true;
                        }
                    }
                }
            }

            bool tensor_low_lz = false;
            if (level >= 2 && !strong_specialized && !img2d_won && !struct_won && !det_arm64 && !det_x86 &&
                raw_len >= 1024u && paca_tensor_is_candidate(blk_src, raw_len, &tensor_low_lz) && tensor_low_lz) {
                size_t sz_ten = paca_tensor_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                if (sz_ten != PACA_ERROR && sz_ten < best_sz) {
                    best_sz = sz_ten;
                    have_best = true;
                    win_kind = 0;
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                    if (sz_ten * 8u < raw_len * 6u) strong_specialized = true;
                }
            }

            if (det_arm64 || det_x86) {
                uint8_t bcj_tid = det_arm64 ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
                size_t bcj_max_win = use_dp ? PACA_MAX_WINDOW : max_win;
                if (!bcj_win) {
                    bcj_win_cap = bcj_max_win + 2u * 1024u * 1024u + blk_cap;
                    bcj_win = (uint8_t *)malloc(bcj_win_cap);
                }
                if (use_dp) {
                    if (!v3_mf_bcj) v3_mf_bcj = paca_mf_create(9, blk_cap, bcj_max_win);
                } else {
                    if (!g_tls_pf_mf_bcj) g_tls_pf_mf_bcj = pf_mf_create(level, 16u * 1024u * 1024u);
                }
                if (bcj_win && (use_dp ? (v3_mf_bcj != NULL) : (g_tls_pf_mf_bcj != NULL))) {
                    if (prev_bcj_type != bcj_tid) {
                        bcj_used = 0;
                        if (use_dp) paca_mf_reset(v3_mf_bcj);
                        else        pf_mf_reset(g_tls_pf_mf_bcj);
                    } else if (bcj_used + raw_len > bcj_win_cap) {
                        size_t keep = (bcj_used > bcj_max_win) ? bcj_max_win : bcj_used;
                        memmove(bcj_win, bcj_win + (bcj_used - keep), keep);
                        bcj_used = keep;
                    }
                    size_t use_hist = (bcj_used > bcj_max_win) ? bcj_max_win : bcj_used;
                    const uint8_t *wbase = bcj_win + bcj_used - use_hist;
                    uint8_t bcj_hdr[4];
                    size_t  bcj_hdr_len = 0;
                    bool    bcj_ok = true;
                    if (det_arm64) {
                        uint16_t gmask = 0;
                        paca_arm64_bcj_forward_gated(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off, &gmask);
                        if (gmask == 0u) bcj_ok = false;
                        paca_write_le16(bcj_hdr, gmask);
                        bcj_hdr_len = 2u;
                    } else {
                        paca_x86_bcj_forward(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off);
                        bcj_hdr_len = 0u;
                    }
                    if (bcj_ok) {
                        pf_reuse_copy_enc(reuse_try, reuse_cur);
                        size_t sz_bcj = use_dp
                            ? pf_lz_compress_block_dp(v3_mf_bcj, wbase, use_hist, raw_len,
                                                      level, bcj_tid, bcj_hdr, bcj_hdr_len,
                                                      reuse_try, try_buf, cand_cap)
                            : pf_lz_compress_block(g_tls_pf_mf_bcj, wbase, use_hist, raw_len,
                                                   level, bcj_tid, bcj_hdr, bcj_hdr_len,
                                                   reuse_try, try_buf, cand_cap);
                        if (sz_bcj != PACA_ERROR && sz_bcj < best_sz) {
                            best_sz = sz_bcj;
                            have_best = true;
                            win_kind = det_arm64 ? 1 : 2;
                            winner_is_lz = true;
                            pf_reuse_copy_enc(reuse_win, reuse_try);
                            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                            if (sz_bcj * 8u < raw_len * 5u) strong_specialized = true;
                        }
                    }
                }
            }

            if (!strong_specialized) {
                size_t hist_len = (blk_off > max_win) ? max_win : blk_off;
                pf_reuse_copy_enc(reuse_try, reuse_cur);
                size_t sz_id = use_dp
                    ? pf_lz_compress_block_dp(v3_mf_id, src + blk_off - hist_len, hist_len, raw_len,
                                              level, PACA_TRANS_ID, NULL, 0,
                                              reuse_try, try_buf, cand_cap)
                    : pf_lz_compress_block(mf_id, src + blk_off - hist_len, hist_len, raw_len,
                                           level, PACA_TRANS_ID, NULL, 0,
                                           reuse_try, try_buf, cand_cap);
                if (sz_id != PACA_ERROR && sz_id < best_sz) {
                    best_sz = sz_id;
                    have_best = true;
                    win_kind = 0;
                    winner_is_lz = true;
                    pf_reuse_copy_enc(reuse_win, reuse_try);
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                }
            }
        }

        if (!have_best) {
            best_buf[0] = PACA_BLK_RAW;
            memcpy(best_buf + 1, blk_src, raw_len);
            best_sz = 1u + raw_len;
        }

        if (winner_is_lz) pf_reuse_copy_enc(reuse_cur, reuse_win);
        if (win_kind == 5) {
            copy_o1_enc(&reuse_cur->img2d.sym_o1, &reuse_win->img2d.sym_o1);
            img2d_hint = cur_img2d_geom;
        } else {
            img2d_hint.triggered = false;
        }
        struct_hint_W = (win_kind == 6) ? cur_struct_W : 0;

        if (win_kind == 1 || win_kind == 2) {
            prev_bcj_type = (win_kind == 1) ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
            bcj_used += raw_len;
        } else {
            prev_bcj_type = 0;
            bcj_used = 0;
        }

        if (out_pos + best_sz > dst_cap) {
            free(best_buf); free(try_buf); free(bcj_win);
            paca_mf_destroy(v3_mf_id); paca_mf_destroy(v3_mf_bcj);
            return 0;
        }
        paca_write_le32(dst + PACA_HEADER_SIZE + (size_t)b * 4u, (uint32_t)best_sz);
        memcpy(dst + out_pos, best_buf, best_sz);
        out_pos += best_sz;
    }

    free(best_buf);
    free(try_buf);
    free(bcj_win);
    paca_mf_destroy(v3_mf_id);
    paca_mf_destroy(v3_mf_bcj);

    uint32_t comp_crc = paca_crc32c(dst + PACA_HEADER_SIZE, out_pos - PACA_HEADER_SIZE);
    paca_write_le32(dst + 24, comp_crc);
    paca_write_le32(dst + 28, paca_crc32c(dst, 28));
    return out_pos;
}

/* ============================================================================
 * PACA v3 Archival Encoder (Levels 7..9: Gram2048 + Prev-SYM + Viterbi + 64M LDM)
 * ============================================================================ */

static size_t paca_compress_v3(const uint8_t *src, size_t src_len,
                               uint8_t *dst, size_t dst_cap, int level) {

    uint8_t blk_log2 = PACA_DEFAULT_BLK_LOG2;
    /* General mathematical homogeneity check for 1 MiB outer blocks on large homogeneous streams (>=4 MiB at -9):
     * keeps heterogeneous tar/exe archives (e.g. mozilla) at 256 KiB for agile per-block mode switching! */
    if (level >= 9 && src_len >= 4u * 1024u * 1024u) {
        int text_ok = 0;
        for (int k = 0; k < 8; k++) {
            size_t soff = ((src_len - 8192u) * (size_t)k) / 7u;
            if (paca_gram512_is_candidate(src + soff, 8192u)) text_ok++;
        }
        if (text_ok == 8) {
            blk_log2 = 20u; /* Homogeneous text -> 1 MiB blocks (4x richer stats + 4x fewer headers!) */
        } else {
            paca_img2d_geom_t g_hom;
            size_t probe2d = (src_len < 524288u) ? src_len : 524288u;
            if (paca_img2d_detect(src, probe2d, &g_hom)) {
                blk_log2 = 20u; /* Homogeneous 2D grid/image -> 1 MiB blocks! */
            } else if (fast_lz4_hit_pct(src, 4096u) < 20u) {
                int w0 = paca_struct_detect(src, 262144u);
                if (w0 >= 2 && w0 <= 64) {
                    int w1 = paca_struct_detect(src + (src_len / 2u), 262144u);
                    if (w1 == w0) blk_log2 = 20u; /* Homogeneous fixed-stride binary records -> 1 MiB blocks! */
                }
            }
        }
    }
    size_t  blk_cap  = (size_t)1u << blk_log2;

    if (src_len == 0) {
        if (dst_cap < PACA_HEADER_SIZE) return 0;
        dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
        dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
        dst[4] = PACA_FORMAT_VERSION;
        dst[5] = PACA_FLAG_CRC32C;
        dst[6] = blk_log2;
        dst[7] = 0;
        paca_write_le64(dst + 8, 0);
        paca_write_le32(dst + 16, 0);
        paca_write_le32(dst + 20, 0);
        paca_write_le32(dst + 24, 0);
        paca_write_le32(dst + 28, paca_crc32c(dst, 28));
        return PACA_HEADER_SIZE;
    }

    uint32_t num_blocks = (uint32_t)((src_len + blk_cap - 1u) / blk_cap);
    size_t header_and_table = PACA_HEADER_SIZE + (size_t)num_blocks * 4u;
    if (dst_cap < header_and_table) return 0;

    uint32_t orig_crc = paca_crc32c(src, src_len);

    dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
    dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
    dst[4] = PACA_FORMAT_VERSION;
    dst[5] = PACA_FLAG_CRC32C;
    dst[6] = blk_log2;
    dst[7] = 0;
    paca_write_le64(dst + 8, (uint64_t)src_len);
    paca_write_le32(dst + 16, orig_crc);
    paca_write_le32(dst + 20, num_blocks);
    paca_write_le32(dst + 24, 0);
    paca_write_le32(dst + 28, 0);

    if (!ensure_enc_reuse_bufs()) return 0;
    paca_lz_reuse_t *reuse_cur = g_tls_enc_cur;
    paca_lz_reuse_t *reuse_try = g_tls_enc_try;
    paca_lz_reuse_t *reuse_win = g_tls_enc_win;
    reuse_reset_valid(reuse_cur);

    /* Level-tuned sliding window: 2 MiB (-1), 4 MiB (-3), 8 MiB (-6), up to 16 MiB (-9) */
    size_t max_win;
    if (level <= 2)      max_win = 2u * 1024u * 1024u;
    else if (level <= 5) max_win = 4u * 1024u * 1024u;
    else if (level == 6) max_win = 8u * 1024u * 1024u;
    else                 max_win = (src_len < PACA_MAX_WINDOW) ? src_len : PACA_MAX_WINDOW;
    if (max_win < blk_cap) max_win = blk_cap;

    paca_mf_ctx_t *mf_id = NULL;
    bool own_mf_id = false;
    if (level <= 6) {
        if (!g_tls_mf_fast) g_tls_mf_fast = paca_mf_create(level, blk_cap, 8u * 1024u * 1024u);
        mf_id = g_tls_mf_fast;
        if (mf_id) paca_mf_reset(mf_id);
    }
    if (!mf_id) {
        mf_id = paca_mf_create(level, blk_cap, max_win);
        own_mf_id = true;
    }
    if (!mf_id) return 0;

    paca_mf_ctx_t     *mf_bcj  = NULL;
    paca_mf_ctx_t     *mf_tr   = NULL;
    paca_mf_u16_ctx_t *mf_gram = NULL;

    size_t cand_cap = blk_cap + 65536u;
    uint8_t *best_buf  = (uint8_t *)malloc(cand_cap);
    uint8_t *try_buf   = (uint8_t *)malloc(cand_cap);
    uint8_t *trans_buf = (uint8_t *)malloc(blk_cap + 64u);
    if (!best_buf || !try_buf || !trans_buf) {
        free(best_buf); free(try_buf); free(trans_buf);
        if (own_mf_id) paca_mf_destroy(mf_id);
        return 0;
    }

    /* Lazily allocated slack-buffered rolling windows for BCJ & Gram512 (zero per-blk memmove!) */
    uint8_t *bcj_win = NULL;
    size_t   bcj_win_cap = 0;
    size_t   bcj_used = 0;
    uint8_t  prev_bcj_type = 0;

    uint16_t            *gram_win = NULL;
    size_t               gram_win_cap = 0;
    size_t               gram_used = 0;
    bool                 gram_has_prev = false;
    paca_gram512_table_t gram_prev_tbl;
    paca_gram512_trie_t *gram_prev_trie = NULL;
    uint16_t            *gram_fresh_toks = NULL;
    memset(&gram_prev_tbl, 0, sizeof(gram_prev_tbl));
    uint8_t              gram_prev_lb[PACA_GRAM_MAX_TOK];
    memset(gram_prev_lb, 0, sizeof(gram_prev_lb));

    /* Cross-block geometry hints for Mode 5 (2D Image) & Mode 6 (Arbitrary-Stride Struct) */
    paca_img2d_geom_t img2d_hint;
    memset(&img2d_hint, 0, sizeof(img2d_hint));
    int struct_hint_W = 0;

    size_t out_pos = header_and_table;

    for (uint32_t b = 0; b < num_blocks; b++) {
        size_t blk_off = (size_t)b * blk_cap;
        size_t raw_len = (blk_off + blk_cap <= src_len) ? blk_cap : (src_len - blk_off);
        const uint8_t *blk_src = src + blk_off;

        size_t best_sz = 1u + raw_len;
        bool have_best = false;
        int win_kind = 0; /* 0=other/ID, 1=ARM64_BCJ, 2=X86_BCJ, 3=GRAM_REUSE, 4=GRAM_FRESH, 5=IMG2D, 6=STRUCT */
        bool winner_is_lz = false;
        size_t win_gram_len = 0;
        paca_img2d_geom_t cur_img2d_geom;
        memset(&cur_img2d_geom, 0, sizeof(cur_img2d_geom));
        int cur_struct_W = 0;
        paca_gram512_table_t fresh_gt;
        paca_gram512_trie_t *fresh_trie = NULL;
        memset(&fresh_gt, 0, sizeof(fresh_gt));

        if (is_block_constant(blk_src, raw_len)) {
            best_buf[0] = PACA_BLK_RLE_CONST;
            best_buf[1] = blk_src[0];
            best_sz = 2u;
            have_best = true;
        } else {
            bool strong_specialized = false;

            /* 1. Mode 3: Zero-Schema Delimiter-Columnar CSV (levels >= 2, <2 us pre-filter!) */
            if (level >= 2 && raw_len >= 512u) {
                size_t sz_col = paca_columnar_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                if (sz_col != PACA_ERROR && sz_col < best_sz) {
                    best_sz = sz_col;
                    have_best = true;
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                    if (sz_col * 8u < raw_len * 3u) strong_specialized = true;
                }
            }

            /* 2. Mode 5 (PACA v3): Zero-Header 2D Grid/Image Codec (levels >= 3, ~5 us early-exit!) */
            bool img2d_won = false;
            if (level >= 3 && !strong_specialized && raw_len >= 16384u) {
                paca_img2d_geom_t g2d;
                bool have_g = false;
                if (img2d_hint.triggered && raw_len >= (size_t)img2d_hint.align + 16u * (size_t)img2d_hint.row_px) {
                    g2d = img2d_hint;
                    have_g = true;
                } else {
                    have_g = paca_img2d_detect(blk_src, raw_len, &g2d);
                }
                if (have_g) {
                    copy_o1_enc(&reuse_try->img2d.sym_o1, &reuse_cur->img2d.sym_o1);
                    size_t sz_2d = paca_img2d_compress_block(blk_src, raw_len, &g2d, level, &reuse_try->img2d, try_buf, cand_cap);
                    if (sz_2d != PACA_ERROR && sz_2d < best_sz) {
                        best_sz = sz_2d;
                        have_best = true;
                        win_kind = 5;
                        cur_img2d_geom = g2d;
                        img2d_won = true;
                        copy_o1_enc(&reuse_win->img2d.sym_o1, &reuse_try->img2d.sym_o1);
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        if (sz_2d * 8u < raw_len * 5u) strong_specialized = true;
                    }
                }
            }

            /* 3. Detect ARM64 / x86 executable code (levels >= 3) */
            bool det_arm64 = !strong_specialized && (level >= 3) && paca_arm64_bcj_detect(blk_src, raw_len);
            bool det_x86   = !strong_specialized && (level >= 3) && !det_arm64 && paca_x86_bcj_detect(blk_src, raw_len);

            /* 4. Mode 6 (PACA v3): Guarded Arbitrary-Stride Mixed-Type Struct Codec (levels >= 3, ~2 us LZ4 pre-filter!) */
            bool struct_won = false;
            if (level >= 3 && !strong_specialized && !img2d_won && !det_arm64 && !det_x86 && raw_len >= 4096u &&
                (struct_hint_W >= 2 || fast_lz4_hit_pct(blk_src, raw_len) < 28u)) {
                int W = (struct_hint_W >= 2) ? struct_hint_W : paca_struct_detect(blk_src, raw_len);
                if (W >= 2 && W <= 64) {
                    int phase = (struct_hint_W == W) ? (int)(((size_t)W - (blk_off % (size_t)W)) % (size_t)W) : 0;
                    size_t sz_st = paca_struct_compress_block(blk_src, raw_len, W, phase, level, try_buf, cand_cap);
                    if (sz_st != PACA_ERROR && sz_st < best_sz) {
                        best_sz = sz_st;
                        have_best = true;
                        win_kind = 6;
                        cur_struct_W = W;
                        struct_won = true;
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        /* Skip redundant Tensor/LZ ONLY on confirmed low-LZ binary struct tables (e.g. sao!) */
                        if (sz_st * 8u < raw_len * 5u && fast_lz4_hit_pct(blk_src, raw_len) < 20u) {
                            strong_specialized = true;
                        }
                    }
                }
            }

            /* 5. Mode 2: IEEE-754 Tensor Codec (levels >= 2, Strict FP32/BF16 + low-LZ probe — NEVER hijacks mozilla!) */
            bool tensor_won = false;
            bool tensor_low_lz = false;
            if (level >= 2 && !strong_specialized && !img2d_won && !det_arm64 && !det_x86 &&
                raw_len >= 1024u && paca_tensor_is_candidate(blk_src, raw_len, &tensor_low_lz)) {
                /* At levels <= 5, ONLY run Tensor on genuinely low-LZ float/image blocks! */
                if (level >= 6 || tensor_low_lz) {
                    size_t sz_ten = paca_tensor_compress_block(blk_src, raw_len, level, try_buf, cand_cap);
                    if (sz_ten != PACA_ERROR && sz_ten < best_sz) {
                        best_sz = sz_ten;
                        have_best = true;
                        win_kind = 0;
                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        tensor_won = true;
                        /* Skip LZ+ColAlg on confirmed low-LZ IEEE-754 float blocks (tensors.bin -> 48 MB/s at -6/-9!) */
                        if (tensor_low_lz && sz_ten * 8u < raw_len * 6u) {
                            strong_specialized = true;
                        }
                    }
                }
            }

            /* 6. Mode 4/5: Auto-Gated 16 KiB ARM64 BCJ or Exact LZMA x86-64 BCJ (+ pb=2 + History!) */
            if (det_arm64 || det_x86) {
                uint8_t bcj_tid = det_arm64 ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
                if (!bcj_win) {
                    bcj_win_cap = max_win + 2u * 1024u * 1024u + blk_cap;
                    bcj_win = (uint8_t *)malloc(bcj_win_cap);
                }
                if (!mf_bcj) mf_bcj = paca_mf_create(level, blk_cap, max_win);

                if (bcj_win && mf_bcj) {
                    if (prev_bcj_type != bcj_tid) {
                        bcj_used = 0;
                        paca_mf_reset(mf_bcj);
                    } else if (bcj_used + raw_len > bcj_win_cap) {
                        size_t keep = (bcj_used > max_win) ? max_win : bcj_used;
                        memmove(bcj_win, bcj_win + (bcj_used - keep), keep);
                        bcj_used = keep;
                    }
                    size_t use_hist = (bcj_used > max_win) ? max_win : bcj_used;
                    const uint8_t *wbase = bcj_win + bcj_used - use_hist;
                    uint8_t bcj_hdr[4];
                    size_t  bcj_hdr_len = 0;
                    bool    bcj_ok = true;

                    if (det_arm64) {
                        uint16_t gmask = 0;
                        paca_arm64_bcj_forward_gated(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off, &gmask);
                        if (gmask == 0u) bcj_ok = false;
                        paca_write_le16(bcj_hdr, gmask);
                        bcj_hdr_len = 2u;
                    } else {
                        paca_x86_bcj_forward(blk_src, bcj_win + bcj_used, raw_len, (uint32_t)blk_off);
                        bcj_hdr_len = 0u;
                    }

                    if (bcj_ok) {
                        reuse_copy_enc(reuse_try, reuse_cur);
                        size_t sz_bcj = paca_lz_compress_block_v2(mf_bcj, wbase, use_hist, raw_len,
                                                                  level, bcj_tid, true,
                                                                  bcj_hdr, bcj_hdr_len,
                                                                  reuse_try, try_buf, cand_cap);
                        if (sz_bcj != PACA_ERROR && sz_bcj < best_sz) {
                            best_sz = sz_bcj;
                            have_best = true;
                            win_kind = det_arm64 ? 1 : 2;
                            winner_is_lz = true;
                            reuse_copy_enc(reuse_win, reuse_try);
                            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        }
                    }
                }
            }

            /* 7. Mode 1: Multi-Block Shared Gram512/1024/2048 + Joint Prev-Token tANS + 32M-Token Window! */
            bool gram_tried_won = false;
            bool gram_strong_skip_id = false;
            if (!strong_specialized && !det_arm64 && !det_x86 && !tensor_won && !img2d_won && !struct_won &&
                level >= 6 && paca_gram512_is_candidate(blk_src, raw_len)) {
                size_t max_gram_hist = (level >= 9)
                    ? ((src_len / 2u < PACA_GRAM_MAX_HIST) ? (src_len / 2u + blk_cap) : PACA_GRAM_MAX_HIST)
                    : ((src_len / 2u < 4u * 1024u * 1024u) ? (src_len / 2u + blk_cap) : (4u * 1024u * 1024u));
                if (max_gram_hist < blk_cap) max_gram_hist = blk_cap;
                if (max_gram_hist > PACA_GRAM_MAX_HIST) max_gram_hist = PACA_GRAM_MAX_HIST;

                if (!gram_win) {
                    gram_win_cap = max_gram_hist + ((src_len > 4u * 1024u * 1024u) ? (2u * 1024u * 1024u) : blk_cap) + blk_cap;
                    gram_win = (uint16_t *)malloc(gram_win_cap * sizeof(uint16_t));
                }
                if (!gram_fresh_toks) gram_fresh_toks = (uint16_t *)malloc((blk_cap + 64u) * sizeof(uint16_t));
                if (!mf_gram) mf_gram = paca_mf_u16_create(level, blk_cap, max_gram_hist);

                /* 7a. Reuse previous block's shared Gram512/1024/2048 table (0 ms training + 32M-token history!) */
                if (gram_win && mf_gram && gram_has_prev && gram_prev_trie) {
                    if (gram_used + raw_len > gram_win_cap) {
                        size_t keep = (gram_used > max_gram_hist) ? max_gram_hist : gram_used;
                        memmove(gram_win, gram_win + (gram_used - keep), keep * sizeof(uint16_t));
                        gram_used = keep;
                    }
                    uint32_t prev_alpha = 256u + gram_prev_tbl.n_rules;
                    size_t tlen = (level >= 9)
                        ? paca_gram512_apply_dp(blk_src, raw_len, gram_prev_trie, prev_alpha, gram_win + gram_used, raw_len)
                        : paca_gram512_apply_greedy(blk_src, raw_len, gram_prev_trie, gram_win + gram_used, raw_len);
                    if (tlen != PACA_ERROR && tlen > 0 && tlen * 100u <= raw_len * 80u) {
                        uint8_t ghdr[16];
                        size_t hlen = paca_gram512_pack_hdr(&gram_prev_tbl, true, (uint32_t)tlen, ghdr, sizeof(ghdr));
                        if (hlen != PACA_ERROR) {
                            size_t use_hist = (gram_used > max_gram_hist) ? max_gram_hist : gram_used;
                            const uint16_t *wbase = gram_win + gram_used - use_hist;
                            reuse_copy_enc(reuse_try, reuse_cur);
                            size_t sz_g = paca_lz_compress_gram512(mf_gram, wbase, use_hist, tlen, prev_alpha,
                                                                   gram_prev_lb, level, ghdr, hlen,
                                                                   reuse_try, try_buf, cand_cap);
                            if (sz_g != PACA_ERROR && sz_g < best_sz) {
                                best_sz = sz_g;
                                have_best = true;
                                win_kind = 3;
                                win_gram_len = tlen;
                                winner_is_lz = true;
                                gram_tried_won = true;
                                reuse_copy_enc(reuse_win, reuse_try);
                                uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                                /* Stationary text run: skip redundant Identity LZ for 2x faster encode! */
                                if (tlen * 100u <= raw_len * 72u && sz_g * 8u < raw_len * 5u) {
                                    gram_strong_skip_id = true;
                                }
                            }
                        }
                    }
                }

                /* 7b. Train fresh multi-block shared Gram512/1024/2048 table (strided sample over upcoming text!) */
                if (!gram_tried_won && gram_fresh_toks && mf_gram) {
                    size_t rem_bytes = src_len - blk_off;
                    /* Inspect upcoming blocks to determine if this is a multi-block homogeneous text run! */
                    size_t text_span = raw_len;
                    if (rem_bytes > blk_cap) {
                        size_t check_lim = (rem_bytes < 16u * 1024u * 1024u) ? rem_bytes : (16u * 1024u * 1024u);
                        size_t stride = (check_lim > 2u * 1024u * 1024u) ? (check_lim / 8u) : blk_cap;
                        int ok_slices = 1, tot_slices = 1;
                        for (size_t off = stride; off + 4096u <= check_lim; off += stride) {
                            tot_slices++;
                            if (paca_gram512_is_candidate(blk_src + off, 8192u)) ok_slices++;
                        }
                        if (ok_slices * 4 >= tot_slices * 3) text_span = rem_bytes;
                    }

                    int target_rules = 256;
                    if (level >= 9 && text_span >= 8u * 1024u * 1024u)      target_rules = 1792; /* Gram2048 (32 KiB L1D) */
                    else if (level >= 9 && text_span >= 512u * 1024u)       target_rules = 768;  /* Gram1024 (16 KiB L1D) */
                    else if (level == 6 && text_span >= 1024u * 1024u)      target_rules = 768;  /* Gram1024 (2x faster!) */

                    const uint8_t *train_src = blk_src;
                    size_t train_len = (text_span > raw_len) ? text_span : raw_len;
                    uint8_t *clean_samp = NULL;
                    if (text_span > raw_len && target_rules > 256) {
                        /* Gather up to 1 MiB of verified text slices (avoids polluting grammar on mozilla tar!) */
                        size_t want = (target_rules > 768) ? 1048576u : 524288u;
                        clean_samp = (uint8_t *)malloc(want);
                        if (clean_samp) {
                            size_t got = 0;
                            size_t chunk = want / 8u;
                            for (int k = 0; k < 8 && got + chunk <= want; k++) {
                                size_t soff = ((text_span - chunk) * (size_t)k) / 7u;
                                if (soff + chunk <= text_span && paca_gram512_is_candidate(blk_src + soff, chunk)) {
                                    memcpy(clean_samp + got, blk_src + soff, chunk);
                                    got += chunk;
                                }
                            }
                            if (got >= 65536u) { train_src = clean_samp; train_len = got; }
                        }
                    }

                    bool trained = paca_gram512_train(train_src, train_len, target_rules, &fresh_gt);
                    free(clean_samp);

                    if (trained) {
                        fresh_trie = paca_gram512_trie_build(&fresh_gt);
                        if (fresh_trie) {
                            uint32_t fresh_alpha = 256u + fresh_gt.n_rules;
                            size_t tlen = (level >= 9)
                                ? paca_gram512_apply_dp(blk_src, raw_len, fresh_trie, fresh_alpha, gram_fresh_toks, raw_len)
                                : paca_gram512_apply_greedy(blk_src, raw_len, fresh_trie, gram_fresh_toks, raw_len);
                            if (tlen != PACA_ERROR && tlen > 0 && tlen * 100u <= raw_len * 76u) {
                                uint8_t ghdr[5120];
                                size_t hlen = paca_gram512_pack_hdr(&fresh_gt, false, (uint32_t)tlen, ghdr, sizeof(ghdr));
                                if (hlen != PACA_ERROR) {
                                    paca_mf_u16_reset(mf_gram);
                                    reuse_copy_enc(reuse_try, reuse_cur);
                                    reuse_try->gram_joint.valid = false;
                                    uint8_t fresh_lb[PACA_GRAM_MAX_TOK];
                                    gram_fill_last_byte(&fresh_gt, fresh_lb);
                                    size_t sz_g = paca_lz_compress_gram512(mf_gram, gram_fresh_toks, 0, tlen, fresh_alpha,
                                                                           fresh_lb, level, ghdr, hlen,
                                                                           reuse_try, try_buf, cand_cap);
                                    if (sz_g != PACA_ERROR && sz_g < best_sz) {
                                        best_sz = sz_g;
                                        have_best = true;
                                        win_kind = 4;
                                        win_gram_len = tlen;
                                        winner_is_lz = true;
                                        gram_tried_won = true;
                                        reuse_copy_enc(reuse_win, reuse_try);
                                        uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                                        if (tlen * 100u <= raw_len * 68u && sz_g * 8u < raw_len * 45u / 10u) {
                                            gram_strong_skip_id = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            /* 8. Mode 0: Identity LZ (with full dynamic 2-32 MiB regular + 64 MiB LDM history!) */
            bool run_identity = !strong_specialized && !gram_strong_skip_id;
            if (win_kind == 1 && best_sz * 8u < raw_len * 5u) {
                /* Gated ARM64 BCJ + pb=2 strictly dominates Identity LZ on ARM64 code blocks! */
                run_identity = false;
            } else if (win_kind == 2 && best_sz * 16u < raw_len * 9u) {
                run_identity = false;
            }
            if (run_identity) {
                size_t id_win = (level >= 9) ? PACA_LDM_MAX_WINDOW : max_win;
                size_t hist_len = (blk_off > id_win) ? id_win : blk_off;
                reuse_copy_enc(reuse_try, reuse_cur);

                size_t sz_id = paca_lz_compress_block_v2(mf_id, src + blk_off - hist_len, hist_len, raw_len,
                                                         level, PACA_TRANS_ID, false, NULL, 0,
                                                         reuse_try, try_buf, cand_cap);
                bool id_wins = false;
                if (sz_id != PACA_ERROR) {
                    if (win_kind == 3 || win_kind == 4) {
                        uint64_t thresh = (level >= 9) ? 998ULL : 980ULL;
                        id_wins = ((uint64_t)sz_id * thresh <= (uint64_t)best_sz * 1000ULL);
                    } else {
                        id_wins = (sz_id < best_sz);
                    }
                }
                if (id_wins) {
                    best_sz = sz_id;
                    have_best = true;
                    win_kind = 0;
                    winner_is_lz = true;
                    reuse_copy_enc(reuse_win, reuse_try);
                    uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                }
            }

            /* 9. Mode 5 fallback: Direction B ColAlg (only if Img2D & Struct didn't already win) */
            if (!strong_specialized && !gram_tried_won && !img2d_won && !struct_won && !det_arm64 && !det_x86 &&
                level >= 6 && raw_len >= 128u &&
                (level >= 9 || best_sz * 16u > raw_len * 8u)) {
                paca_colalg_cfg_t col_cfg;
                if (paca_colalg_find_best(blk_src, trans_buf, raw_len, level, 0.25, &col_cfg)) {
                    if (!mf_tr) mf_tr = paca_mf_create(level, blk_cap, blk_cap);
                    if (mf_tr) {
                        uint8_t col_hdr[16];
                        size_t col_hdr_len = pack_colalg_hdr(&col_cfg, col_hdr);
                        paca_mf_reset(mf_tr);
                        reuse_copy_enc(reuse_try, reuse_cur);
                        size_t sz_col = paca_lz_compress_block_v2(mf_tr, trans_buf, 0, raw_len,
                                                                  level, PACA_TRANS_COLALG, false,
                                                                  col_hdr, col_hdr_len,
                                                                  reuse_try, try_buf, cand_cap);
                        if (sz_col != PACA_ERROR && sz_col < best_sz) {
                            best_sz = sz_col;
                            have_best = true;
                            win_kind = 0;
                            winner_is_lz = true;
                            reuse_copy_enc(reuse_win, reuse_try);
                            uint8_t *sw = best_buf; best_buf = try_buf; try_buf = sw;
                        }
                    }
                }
            }
        }

        if (!have_best) {
            best_buf[0] = PACA_BLK_RAW;
            memcpy(best_buf + 1, blk_src, raw_len);
            best_sz = 1u + raw_len;
        }

        /* Commit winning reuse caches ONLY matching the winning block mode! */
        if (winner_is_lz) {
            reuse_copy_enc(reuse_cur, reuse_win);
        }
        if (win_kind == 5) {
            copy_o1_enc(&reuse_cur->img2d.sym_o1, &reuse_win->img2d.sym_o1);
            img2d_hint = cur_img2d_geom;
        } else {
            img2d_hint.triggered = false;
        }
        if (win_kind == 6) {
            struct_hint_W = cur_struct_W;
        } else {
            struct_hint_W = 0;
        }

        /* Update rolling cross-block BCJ & Gram512 history matching decoder exact state */
        if (win_kind == 1 || win_kind == 2) {
            uint8_t bcj_tid = (win_kind == 1) ? PACA_TRANS_ARM64_BCJ : PACA_TRANS_X86_BCJ;
            prev_bcj_type = bcj_tid;
            bcj_used += raw_len;
        } else {
            prev_bcj_type = 0;
            bcj_used = 0;
        }

        if (win_kind == 3 && gram_win) {
            gram_used += win_gram_len;
        } else if (win_kind == 4 && gram_win && fresh_trie) {
            gram_prev_tbl = fresh_gt;
            gram_fill_last_byte(&gram_prev_tbl, gram_prev_lb);
            paca_gram512_trie_destroy(gram_prev_trie);
            gram_prev_trie = fresh_trie;
            fresh_trie = NULL;
            gram_has_prev = true;
            memcpy(gram_win, gram_fresh_toks, win_gram_len * sizeof(uint16_t));
            gram_used = win_gram_len;
        } else {
            gram_has_prev = false;
            gram_used = 0;
        }
        paca_gram512_trie_destroy(fresh_trie);

        if (out_pos + best_sz > dst_cap) {
            free(best_buf); free(try_buf); free(trans_buf);
            free(bcj_win); free(gram_win); free(gram_fresh_toks);
            paca_gram512_trie_destroy(gram_prev_trie);
            if (own_mf_id) paca_mf_destroy(mf_id);
            paca_mf_destroy(mf_bcj); paca_mf_destroy(mf_tr); paca_mf_u16_destroy(mf_gram);
            return 0;
        }
        paca_write_le32(dst + PACA_HEADER_SIZE + (size_t)b * 4u, (uint32_t)best_sz);
        memcpy(dst + out_pos, best_buf, best_sz);
        out_pos += best_sz;
    }

    free(best_buf);
    free(try_buf);
    free(trans_buf);
    free(bcj_win);
    free(gram_win);
    free(gram_fresh_toks);
    paca_gram512_trie_destroy(gram_prev_trie);
    if (own_mf_id) paca_mf_destroy(mf_id);
    paca_mf_destroy(mf_bcj);
    paca_mf_destroy(mf_tr);
    paca_mf_u16_destroy(mf_gram);

    uint32_t comp_crc = paca_crc32c(dst + PACA_HEADER_SIZE, out_pos - PACA_HEADER_SIZE);
    paca_write_le32(dst + 24, comp_crc);
    paca_write_le32(dst + 28, paca_crc32c(dst, 28));
    return out_pos;
}

/* ============================================================================
 * Level -10: PACA-Ultra Archival Engine (PACA-BWT + Ultra-LZ + Specialized v3)
 * ============================================================================ */

static size_t write_ultra_frame(uint64_t orig_size, uint32_t orig_crc,
                                uint8_t ultra_mode, size_t pay_len,
                                uint8_t *dst, size_t dst_cap) {
    if (pay_len == 0 || PACA_HEADER_SIZE + pay_len > dst_cap) return 0;
    dst[0] = PACA_MAGIC_0; dst[1] = PACA_MAGIC_1;
    dst[2] = PACA_MAGIC_2; dst[3] = PACA_MAGIC_3;
    dst[4] = PACA_FORMAT_VERSION_ULTRA;
    dst[5] = PACA_FLAG_CRC32C;
    dst[6] = ultra_mode;
    dst[7] = 0;
    paca_write_le64(dst + 8, orig_size);
    paca_write_le32(dst + 16, orig_crc);
    paca_write_le32(dst + 20, 0);
    uint32_t comp_crc = paca_crc32c(dst + PACA_HEADER_SIZE, pay_len);
    paca_write_le32(dst + 24, comp_crc);
    paca_write_le32(dst + 28, paca_crc32c(dst, 28));
    return PACA_HEADER_SIZE + pay_len;
}

static bool ultra_is_specialized_domain(const uint8_t *src, size_t src_len) {
    if (src_len < 4096u || is_block_constant(src, src_len)) return true;

    /* 1. Zero-Schema Columnar CSV */
    size_t probe_col = (src_len < 262144u) ? src_len : 262144u;
    uint8_t *tmp = (uint8_t *)malloc(probe_col + 65536u);
    if (tmp) {
        size_t sz_col = paca_columnar_compress_block(src, probe_col, 9, tmp, probe_col + 65536u);
        free(tmp);
        if (sz_col != PACA_ERROR && sz_col * 8u < probe_col * 3u) return true;
    }

    /* 2. Zero-Header 2D Grid/Image (mr, x-ray) */
    if (src_len >= 16384u) {
        paca_img2d_geom_t g2d;
        size_t probe2d = (src_len < 524288u) ? src_len : 524288u;
        if (paca_img2d_detect(src, probe2d, &g2d)) return true;
    }

    /* 3. Guarded Fixed-Stride Mixed-Type Struct (sao) */
    if (fast_lz4_hit_pct(src, src_len) < 20u) {
        size_t p_st = (src_len < 262144u) ? src_len : 262144u;
        int w0 = paca_struct_detect(src, p_st);
        if (w0 >= 2 && w0 <= 64) {
            if (src_len < 524288u) return true;
            int w1 = paca_struct_detect(src + src_len / 2u, 262144u);
            if (w1 == w0) return true;
        }
    }

    /* 4. IEEE-754 Low-LZ Tensor (tensors.bin) */
    bool low_lz = false;
    size_t p_ten = (src_len < 262144u) ? src_len : 262144u;
    if (paca_tensor_is_candidate(src, p_ten, &low_lz) && low_lz) return true;

    return false;
}

static size_t paca_compress_ultra(const uint8_t *src, size_t src_len,
                                  uint8_t *dst, size_t dst_cap) {
    if (src_len == 0 || ultra_is_specialized_domain(src, src_len)) {
        return paca_compress_v3(src, src_len, dst, dst_cap, 9);
    }

    uint32_t orig_crc = paca_crc32c(src, src_len);
    size_t pay_cap = (dst_cap > PACA_HEADER_SIZE) ? (dst_cap - PACA_HEADER_SIZE) : 0;

    bool is_tar    = (src_len >= 512u && memcmp(src + 257, "ustar", 5) == 0);
    size_t p_bcj   = (src_len < 262144u) ? src_len : 262144u;
    bool det_arm64 = paca_arm64_bcj_detect(src, p_bcj);
    bool det_x86   = !det_arm64 && paca_ultra_lz_x86_detect(src, src_len);

    /* Case 1: ARM64 Executable — compete PACA v3-9 (ARM64 BCJ) vs Ultra-LZ */
    if (det_arm64) {
        size_t sz_v3 = paca_compress_v3(src, src_len, dst, dst_cap, 9);
        if (src_len <= 8u * 1024u * 1024u && pay_cap > 0) {
            uint8_t *alt = (uint8_t *)malloc(dst_cap);
            if (alt) {
                size_t p_lz = paca_ultra_lz_compress(src, src_len, alt + PACA_HEADER_SIZE, pay_cap);
                size_t sz_lz = p_lz ? write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_LZ, p_lz, alt, dst_cap) : 0;
                if (sz_lz > 0 && (sz_v3 == 0 || sz_lz < sz_v3)) {
                    memcpy(dst, alt, sz_lz);
                    free(alt);
                    return sz_lz;
                }
                free(alt);
            }
        }
        return sz_v3;
    }

    /* Case 2: Heterogeneous TAR Archive or x86-64 Executable — Ultra-LZ + exact bijective BCJ */
    if (is_tar || det_x86) {
        size_t p_lz = paca_ultra_lz_compress(src, src_len, dst + PACA_HEADER_SIZE, pay_cap);
        if (p_lz > 0 && PACA_HEADER_SIZE + p_lz < src_len + 32u) {
            size_t sz_lz = write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_LZ, p_lz, dst, dst_cap);
            if (sz_lz > 0) return sz_lz;
        }
        return paca_compress_v3(src, src_len, dst, dst_cap, 9);
    }

    /* Case 3: Small/Medium General Files (<= 4 MiB) — Exact R-D Competition (BWT vs Ultra-LZ vs v3-9) */
    if (src_len <= 4u * 1024u * 1024u) {
        size_t best_sz = 0;
        uint8_t *alt = (uint8_t *)malloc(dst_cap);

        size_t p_bwt = paca_ultra_bwt_compress(src, src_len, dst + PACA_HEADER_SIZE, pay_cap);
        if (p_bwt > 0) {
            best_sz = write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_BWT, p_bwt, dst, dst_cap);
        }

        if (alt) {
            size_t p_lz = paca_ultra_lz_compress(src, src_len, alt + PACA_HEADER_SIZE, pay_cap);
            size_t sz_lz = p_lz ? write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_LZ, p_lz, alt, dst_cap) : 0;
            if (sz_lz > 0 && (best_sz == 0 || sz_lz < best_sz)) {
                memcpy(dst, alt, sz_lz);
                best_sz = sz_lz;
            }
            if (src_len <= 262144u || best_sz == 0 || best_sz >= src_len) {
                size_t sz_v3 = paca_compress_v3(src, src_len, alt, dst_cap, 9);
                if (sz_v3 > 0 && (best_sz == 0 || sz_v3 < best_sz)) {
                    memcpy(dst, alt, sz_v3);
                    best_sz = sz_v3;
                }
            }
            free(alt);
        }
        return best_sz ? best_sz : paca_compress_v3(src, src_len, dst, dst_cap, 9);
    }

    /* Case 4: Large General Files (> 4 MiB) — 256 KiB Sample Probe (BWT vs Ultra-LZ) */
    bool pick_bwt = true;
    {
        const size_t samp_len = 262144u;
        const uint8_t *samp = src + (src_len / 3u);
        if (src_len / 3u + samp_len > src_len) samp = src;
        size_t scap = samp_len + 65536u;
        uint8_t *sbuf = (uint8_t *)malloc(scap);
        if (sbuf) {
            size_t sbwt = paca_ultra_bwt_compress(samp, samp_len, sbuf, scap);
            size_t slz  = paca_ultra_lz_compress(samp, samp_len, sbuf, scap);
            if (sbwt == 0 || (slz > 0 && sbwt * 100u > slz * 103u)) {
                pick_bwt = false;
            }
            free(sbuf);
        }
    }

    if (pick_bwt) {
        size_t p_bwt = paca_ultra_bwt_compress(src, src_len, dst + PACA_HEADER_SIZE, pay_cap);
        if (p_bwt > 0 && PACA_HEADER_SIZE + p_bwt < src_len + 32u) {
            size_t sz_bwt = write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_BWT, p_bwt, dst, dst_cap);
            if (sz_bwt > 0) return sz_bwt;
        }
    } else {
        size_t p_lz = paca_ultra_lz_compress(src, src_len, dst + PACA_HEADER_SIZE, pay_cap);
        if (p_lz > 0 && PACA_HEADER_SIZE + p_lz < src_len + 32u) {
            size_t sz_lz = write_ultra_frame(src_len, orig_crc, PACA_ULTRA_MODE_LZ, p_lz, dst, dst_cap);
            if (sz_lz > 0) return sz_lz;
        }
    }

    return paca_compress_v3(src, src_len, dst, dst_cap, 9);
}

/* ============================================================================
 * Public API: Unified PACA v4 Compress Router (-1 .. -10)
 * ============================================================================ */

size_t paca_compress(const uint8_t *src, size_t src_len,
                     uint8_t *dst, size_t dst_cap, int level) {
    if (!dst || (!src && src_len > 0)) return 0;
    if (level < PACA_MIN_LEVEL) level = PACA_MIN_LEVEL;
    if (level > PACA_MAX_LEVEL) level = PACA_MAX_LEVEL;

    if (level == 1) {
        return paca_turbo_compress(src, src_len, dst, dst_cap, 1, PACA_TURBO_FLAG_CRC32C);
    }
    if (level <= 6 || level == 8) {
        return paca_compress_fast(src, src_len, dst, dst_cap, level);
    }
    if (level <= 9) {
        return paca_compress_v3(src, src_len, dst, dst_cap, level);
    }
    return paca_compress_ultra(src, src_len, dst, dst_cap);
}

/* ============================================================================
 * Public API: Decompress (Zero Extra Copies + Deferred Per-Block BCJ + Reuse)
 * ============================================================================ */

static PACA_THREAD_LOCAL uint8_t              *g_trans_tmp = NULL;
static PACA_THREAD_LOCAL size_t                g_trans_tmp_cap = 0;
static PACA_THREAD_LOCAL uint16_t             *g_gram_dec_win = NULL;
static PACA_THREAD_LOCAL size_t                g_gram_dec_win_cap = 0;
static PACA_THREAD_LOCAL paca_lz_reuse_t      *g_dec_reuse = NULL;
static PACA_THREAD_LOCAL pf_reuse_t           *g_dec_pf_reuse = NULL;
static PACA_THREAD_LOCAL paca_gram512_table_t  g_dec_gram_tbl;
static PACA_THREAD_LOCAL uint8_t               g_dec_gram_lb[PACA_GRAM_MAX_TOK];

static uint8_t *get_trans_tmp(size_t need) {
    if (need > g_trans_tmp_cap) {
        uint8_t *p = (uint8_t *)realloc(g_trans_tmp, need + 64u);
        if (!p) return NULL;
        g_trans_tmp = p;
        g_trans_tmp_cap = need + 64u;
    }
    return g_trans_tmp;
}

static uint16_t *get_gram_dec_win(size_t need_toks) {
    if (need_toks > g_gram_dec_win_cap) {
        uint16_t *p = (uint16_t *)realloc(g_gram_dec_win, (need_toks + 64u) * sizeof(uint16_t));
        if (!p) return NULL;
        g_gram_dec_win = p;
        g_gram_dec_win_cap = need_toks + 64u;
    }
    return g_gram_dec_win;
}

typedef struct {
    size_t   off;
    size_t   len;
    uint16_t gate_mask;
} bcj_pending_blk_t;

typedef struct {
    uint8_t            type;
    size_t             start_off;
    bcj_pending_blk_t *blks;
    size_t             count;
    size_t             cap;
} bcj_run_t;

static bool bcj_run_push(bcj_run_t *run, size_t off, size_t len, uint16_t gmask) {
    if (run->count == run->cap) {
        size_t nc = run->cap ? (run->cap * 2u) : 64u;
        bcj_pending_blk_t *p = (bcj_pending_blk_t *)realloc(run->blks, nc * sizeof(bcj_pending_blk_t));
        if (!p) return false;
        run->blks = p;
        run->cap = nc;
    }
    run->blks[run->count].off       = off;
    run->blks[run->count].len       = len;
    run->blks[run->count].gate_mask = gmask;
    run->count++;
    return true;
}

static void flush_bcj_run(uint8_t *dst, bcj_run_t *run) {
    if (run->type == 0 || run->count == 0) {
        run->type = 0;
        run->count = 0;
        return;
    }
    if (run->type == PACA_TRANS_ARM64_BCJ) {
        for (size_t i = 0; i < run->count; i++) {
            paca_arm64_bcj_inverse_gated(dst + run->blks[i].off, run->blks[i].len,
                                         (uint32_t)run->blks[i].off, run->blks[i].gate_mask);
        }
    } else if (run->type == PACA_TRANS_X86_BCJ) {
        for (size_t i = 0; i < run->count; i++) {
            paca_x86_bcj_inverse(dst + run->blks[i].off, dst + run->blks[i].off,
                                 run->blks[i].len, (uint32_t)run->blks[i].off);
        }
    } else if (run->type == PACA_TRANS_X86_BCJ_LEGACY) {
        for (size_t i = 0; i < run->count; i++) {
            paca_x86_bcj_inverse_legacy(dst + run->blks[i].off, dst + run->blks[i].off,
                                        run->blks[i].len, (uint32_t)run->blks[i].off);
        }
    }
    run->type = 0;
    run->count = 0;
}

size_t paca_decompress(const uint8_t *src, size_t src_len,
                       uint8_t *dst, size_t dst_cap) {
    if (is_turbo_magic(src, src_len)) {
        return paca_turbo_decompress(src, src_len, dst, dst_cap);
    }

    paca_frame_hdr_t hdr;
    if (!parse_and_validate_frame(src, src_len, &hdr)) return PACA_ERROR;

    size_t orig_size = (size_t)hdr.orig_size;
    if (orig_size == 0) return 0;
    if (!dst || dst_cap < orig_size) return PACA_ERROR;

    if (hdr.version == PACA_FORMAT_VERSION_ULTRA) {
        size_t res = PACA_ERROR;
        if (hdr.blk_log2 == PACA_ULTRA_MODE_BWT) {
            res = paca_ultra_bwt_decompress(src + PACA_HEADER_SIZE, src_len - PACA_HEADER_SIZE, dst, orig_size);
        } else if (hdr.blk_log2 == PACA_ULTRA_MODE_LZ) {
            res = paca_ultra_lz_decompress(src + PACA_HEADER_SIZE, src_len - PACA_HEADER_SIZE, dst, orig_size);
        }
        return (res == orig_size) ? orig_size : PACA_ERROR;
    }

    if (!g_dec_reuse) {
        g_dec_reuse = (paca_lz_reuse_t *)calloc(1, sizeof(paca_lz_reuse_t));
        if (!g_dec_reuse) return PACA_ERROR;
    }
    if (!g_dec_pf_reuse) {
        g_dec_pf_reuse = (pf_reuse_t *)calloc(1, sizeof(pf_reuse_t));
        if (!g_dec_pf_reuse) return PACA_ERROR;
    }
    reuse_reset_valid(g_dec_reuse);
    pf_reuse_reset(g_dec_pf_reuse);

    size_t in_pos  = PACA_HEADER_SIZE + (size_t)hdr.num_blocks * 4u;
    size_t out_pos = 0;

    bcj_run_t bcj_run;
    memset(&bcj_run, 0, sizeof(bcj_run));

    bool   gram_valid = false;
    size_t gram_used  = 0;
    const size_t max_g_hist = (orig_size < PACA_GRAM_MAX_HIST) ? orig_size : PACA_GRAM_MAX_HIST;
    const size_t gram_slack_cap = max_g_hist + ((orig_size > 4u * 1024u * 1024u) ? (2u * 1024u * 1024u) : hdr.blk_cap) + hdr.blk_cap;

    for (uint32_t b = 0; b < hdr.num_blocks; b++) {
        uint32_t csz = paca_read_le32(src + PACA_HEADER_SIZE + (size_t)b * 4u);
        size_t raw_len = (out_pos + hdr.blk_cap <= orig_size) ? hdr.blk_cap : (orig_size - out_pos);
        const uint8_t *blk = src + in_pos;
        uint8_t *blk_dst = dst + out_pos;

        uint8_t blk_hdr  = blk[0];
        uint8_t blk_mode = blk_hdr & 7u;

        if (blk_mode == PACA_BLK_RAW) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0 || csz != 1u + raw_len) { free(bcj_run.blks); return PACA_ERROR; }
            memcpy(blk_dst, blk + 1, raw_len);
        } else if (blk_mode == PACA_BLK_RLE_CONST) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0 || csz != 2u) { free(bcj_run.blks); return PACA_ERROR; }
            memset(blk_dst, blk[1], raw_len);
        } else if (blk_mode == PACA_BLK_TENSOR) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_tensor_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_COLUMNAR) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_columnar_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_IMG2D) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_img2d_decompress_block(blk + 1, csz - 1u, &g_dec_reuse->img2d, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_STRUCT) {
            flush_bcj_run(dst, &bcj_run);
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & ~7u) != 0) { free(bcj_run.blks); return PACA_ERROR; }
            if (paca_struct_decompress_block(blk + 1, csz - 1u, blk_dst, raw_len) == PACA_ERROR) {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_LZ) {
            uint8_t trans_id = (blk_hdr >> 3) & 7u;
            bool has_hist = (blk_hdr & PACA_BLK_FLAG_HISTORY) != 0;

            if (trans_id == PACA_TRANS_ID) {
                flush_bcj_run(dst, &bcj_run);
                gram_valid = false; gram_used = 0;
                size_t hist_avail = has_hist ? ((out_pos > PACA_LDM_MAX_WINDOW) ? PACA_LDM_MAX_WINDOW : out_pos) : 0;
                if (paca_lz_decompress_block_v2(blk + 1, csz - 1u, blk_hdr, g_dec_reuse,
                                                blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else if (trans_id == PACA_TRANS_ARM64_BCJ || trans_id == PACA_TRANS_X86_BCJ ||
                       trans_id == PACA_TRANS_X86_BCJ_LEGACY) {
                gram_valid = false; gram_used = 0;
                if (bcj_run.type != trans_id || !has_hist) {
                    flush_bcj_run(dst, &bcj_run);
                    bcj_run.type = trans_id;
                    bcj_run.start_off = out_pos;
                }
                size_t run_hist = out_pos - bcj_run.start_off;
                if (has_hist && run_hist == 0) { free(bcj_run.blks); return PACA_ERROR; }
                size_t hist_avail = has_hist ? ((run_hist > PACA_MAX_WINDOW) ? PACA_MAX_WINDOW : run_hist) : 0;

                size_t hdr_len = 0;
                uint16_t gmask = 0;
                if (trans_id == PACA_TRANS_ARM64_BCJ) {
                    if (csz < 3u) { free(bcj_run.blks); return PACA_ERROR; }
                    gmask = paca_read_le16(blk + 1);
                    hdr_len = 2u;
                }
                if (paca_lz_decompress_block_v2(blk + 1 + hdr_len, csz - 1u - hdr_len,
                                                blk_hdr, g_dec_reuse,
                                                blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
                if (!bcj_run_push(&bcj_run, out_pos, raw_len, gmask)) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else if (trans_id == PACA_TRANS_GRAM512) {
                flush_bcj_run(dst, &bcj_run);
                bool reused = false;
                uint32_t tok_len = 0;
                size_t hdr_len = paca_gram512_unpack_hdr(blk + 1, csz - 1u, gram_valid,
                                                         &g_dec_gram_tbl, &reused, &tok_len);
                if (hdr_len == PACA_ERROR || tok_len == 0 || tok_len > raw_len) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
                if (has_hist && !reused) { free(bcj_run.blks); return PACA_ERROR; }
                if ((blk_hdr & PACA_BLK_FLAG_POST_DLT) != 0u) { free(bcj_run.blks); return PACA_ERROR; }

                uint32_t g_alpha = 256u + g_dec_gram_tbl.n_rules;
                uint16_t *gwin = get_gram_dec_win(gram_slack_cap);
                if (!gwin) { free(bcj_run.blks); return PACA_ERROR; }

                if (reused) {
                    if (gram_used + tok_len > gram_slack_cap) {
                        size_t keep = (gram_used > PACA_GRAM_MAX_HIST) ? PACA_GRAM_MAX_HIST : gram_used;
                        memmove(gwin, gwin + (gram_used - keep), keep * sizeof(uint16_t));
                        gram_used = keep;
                    }
                    size_t hist_avail = has_hist ? ((gram_used > PACA_GRAM_MAX_HIST) ? PACA_GRAM_MAX_HIST : gram_used) : 0;
                    uint16_t *tok_dst = gwin + gram_used;
                    if (paca_lz_decompress_gram512(blk + 1 + hdr_len, csz - 1u - hdr_len,
                                                   blk_hdr, g_alpha, g_dec_gram_lb, g_dec_reuse,
                                                   tok_dst, hist_avail, tok_len) == PACA_ERROR) {
                        free(bcj_run.blks); return PACA_ERROR;
                    }
                    if (paca_gram512_inverse(tok_dst, tok_len, blk_dst, raw_len, &g_dec_gram_tbl) == PACA_ERROR) {
                        free(bcj_run.blks); return PACA_ERROR;
                    }
                    gram_used += tok_len;
                } else {
                    gram_fill_last_byte(&g_dec_gram_tbl, g_dec_gram_lb);
                    if (paca_lz_decompress_gram512(blk + 1 + hdr_len, csz - 1u - hdr_len,
                                                   blk_hdr, g_alpha, g_dec_gram_lb, g_dec_reuse,
                                                   gwin, 0, tok_len) == PACA_ERROR) {
                        free(bcj_run.blks); return PACA_ERROR;
                    }
                    if (paca_gram512_inverse(gwin, tok_len, blk_dst, raw_len, &g_dec_gram_tbl) == PACA_ERROR) {
                        free(bcj_run.blks); return PACA_ERROR;
                    }
                    gram_valid = true;
                    gram_used = tok_len;
                }
            } else if (trans_id == PACA_TRANS_COLALG) {
                flush_bcj_run(dst, &bcj_run);
                gram_valid = false; gram_used = 0;
                if (has_hist) { free(bcj_run.blks); return PACA_ERROR; }
                paca_colalg_cfg_t cfg;
                size_t hdr_len = unpack_colalg_hdr(blk + 1, csz - 1u, &cfg);
                if (hdr_len == PACA_ERROR) { free(bcj_run.blks); return PACA_ERROR; }
                uint8_t *tmp = get_trans_tmp(raw_len);
                if (!tmp) { free(bcj_run.blks); return PACA_ERROR; }
                if (paca_lz_decompress_block_v2(blk + 1 + hdr_len, csz - 1u - hdr_len,
                                                blk_hdr, g_dec_reuse, tmp, 0, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
                paca_colalg_inverse(tmp, blk_dst, raw_len, &cfg);
            } else {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else if (blk_mode == PACA_BLK_FAST_LZ) {
            gram_valid = false; gram_used = 0;
            if ((blk_hdr & PACA_BLK_FLAG_POST_DLT) != 0u) { free(bcj_run.blks); return PACA_ERROR; }
            uint8_t trans_id = (blk_hdr >> 3) & 7u;
            bool has_hist = (blk_hdr & PACA_BLK_FLAG_HISTORY) != 0u;

            if (trans_id == PACA_TRANS_ID) {
                flush_bcj_run(dst, &bcj_run);
                size_t hist_avail = has_hist ? ((out_pos > PF_MAX_WINDOW) ? PF_MAX_WINDOW : out_pos) : 0u;
                if (pf_lz_decompress_block(blk + 1, csz - 1u, blk_hdr, g_dec_pf_reuse,
                                           blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else if (trans_id == PACA_TRANS_ARM64_BCJ || trans_id == PACA_TRANS_X86_BCJ ||
                       trans_id == PACA_TRANS_X86_BCJ_LEGACY) {
                if (bcj_run.type != trans_id || !has_hist) {
                    flush_bcj_run(dst, &bcj_run);
                    bcj_run.type = trans_id;
                    bcj_run.start_off = out_pos;
                }
                size_t run_hist = out_pos - bcj_run.start_off;
                if (has_hist && run_hist == 0u) { free(bcj_run.blks); return PACA_ERROR; }
                size_t hist_avail = has_hist ? ((run_hist > PF_MAX_WINDOW) ? PF_MAX_WINDOW : run_hist) : 0u;

                size_t hdr_len = 0;
                uint16_t gmask = 0;
                if (trans_id == PACA_TRANS_ARM64_BCJ) {
                    if (csz < 3u) { free(bcj_run.blks); return PACA_ERROR; }
                    gmask = paca_read_le16(blk + 1);
                    hdr_len = 2u;
                }
                if (pf_lz_decompress_block(blk + 1 + hdr_len, csz - 1u - hdr_len, blk_hdr,
                                           g_dec_pf_reuse, blk_dst, hist_avail, raw_len) == PACA_ERROR) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
                if (!bcj_run_push(&bcj_run, out_pos, raw_len, gmask)) {
                    free(bcj_run.blks); return PACA_ERROR;
                }
            } else {
                free(bcj_run.blks); return PACA_ERROR;
            }
        } else {
            free(bcj_run.blks); return PACA_ERROR;
        }

        in_pos  += csz;
        out_pos += raw_len;
    }

    flush_bcj_run(dst, &bcj_run);
    free(bcj_run.blks);

    if (out_pos != orig_size || in_pos != src_len) return PACA_ERROR;
    (void)hdr.orig_crc32;
    return orig_size;
}
