/*
 * zebra_infer.c — Standalone Embedded C99 Zero-Float, Division-Free Zebra-Core Engine
 *
 * Strictly zero floats, zero hardware divisions (no '/' or '%' anywhere in this file),
 * zero negative signed left-shifts (UB-free per C99 6.5.7), zero malloc, < 12 KiB SRAM.
 */

#include "zebra_infer.h"
#include <string.h>

/* =========================================================================
 * UB-free exact signed shift helpers (bit-exact to Python << and >>)
 * ========================================================================= */

static inline int64_t shl_i64(int64_t x, int s) {
    if (x >= 0) {
        return (int64_t)((uint64_t)x << (unsigned)s);
    }
    return -(int64_t)((uint64_t)(-x) << (unsigned)s);
}

static inline int64_t asr_i64(int64_t x, int s) {
    if (s <= 0) {
        return x;
    }
    if (x >= 0) {
        return (int64_t)((uint64_t)x >> (unsigned)s);
    }
    uint64_t mag = (uint64_t)(-x);
    uint64_t add = (1ULL << (unsigned)s) - 1ULL;
    return -(int64_t)((mag + add) >> (unsigned)s);
}

static inline int32_t asr_i32(int32_t x, int s) {
    return (int32_t)asr_i64((int64_t)x, s);
}

static inline int popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) {
        x &= (x - 1ULL);
        c++;
    }
    return c;
#endif
}

size_t zebra_workspace_size_bytes(void) {
    return sizeof(zebra_workspace_t);
}

int64_t zebra_isqrt_i64(int64_t n) {
    if (n <= 0) {
        return 0;
    }
    uint64_t x = (uint64_t)n;
    uint64_t res = 0;
    uint64_t bit = 1ULL << 62;
    while (bit > x) {
        bit >>= 2;
    }
    while (bit != 0ULL) {
        uint64_t t = res + bit;
        if (x >= t) {
            x -= t;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return (int64_t)res;
}

int64_t zebra_idiv_nonneg(int64_t num, int64_t den) {
    if (den <= 0 || num <= 0 || num < den) {
        return 0;
    }
    uint64_t r = (uint64_t)num;
    uint64_t d = (uint64_t)den;
    uint64_t q = 0;
#if defined(__GNUC__) || defined(__clang__)
    int sh = __builtin_clzll(d) - __builtin_clzll(r);
    d <<= (unsigned)sh;
#else
    int sh = 0;
    while ((d << 1) <= r && (d & (1ULL << 63)) == 0ULL) {
        d <<= 1;
        sh++;
    }
#endif
    for (; sh >= 0; --sh) {
        if (r >= d) {
            r -= d;
            q |= (1ULL << (unsigned)sh);
        }
        d >>= 1;
    }
    return (int64_t)q;
}

int64_t zebra_idiv_signed(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    int neg = 0;
    if (num < 0) {
        num = -num;
        neg ^= 1;
    }
    if (den < 0) {
        den = -den;
        neg ^= 1;
    }
    int64_t q = zebra_idiv_nonneg(num, den);
    return neg ? -q : q;
}

static inline uint64_t sm64_next(uint64_t *st) {
    uint64_t s = (*st += 0x9E3779B97F4A7C15ULL);
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline int16_t read_i16_le(const uint8_t *p) {
    return (int16_t)read_u16_le(p);
}

static inline uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline int32_t read_i32_le(const uint8_t *p) {
    return (int32_t)read_u32_le(p);
}

static inline uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

/* =========================================================================
 * Exact Division-Free Cross-Multiplied Felzenszwalb-Huttenlocher 2D EDT
 * ========================================================================= */

static void fh_edt_1d_i16(const int16_t *f, int16_t *out, int n) {
    const int64_t INF_R = 1LL << 40;
    int v[ZEBRA_MAX_S + 2];
    int64_t z_num[ZEBRA_MAX_S + 3];
    int64_t z_den[ZEBRA_MAX_S + 3];
    int k = 0;
    v[0] = 0;
    z_num[0] = -INF_R;
    z_den[0] = 1;
    z_num[1] = INF_R;
    z_den[1] = 1;

    for (int q = 1; q < n; ++q) {
        int64_t fq_qq = (int64_t)f[q] + (int64_t)q * (int64_t)q;
        while (1) {
            int vk = v[k];
            int64_t num = fq_qq - ((int64_t)f[vk] + (int64_t)vk * (int64_t)vk);
            int64_t den = (int64_t)((unsigned)(q - vk) << 1);
            if (k > 0 && num * z_den[k] <= z_num[k] * den) {
                k--;
            } else {
                k++;
                v[k] = q;
                z_num[k] = num;
                z_den[k] = den;
                z_num[k + 1] = INF_R;
                z_den[k + 1] = 1;
                break;
            }
        }
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z_num[k + 1] < (int64_t)q * z_den[k + 1]) {
            k++;
        }
        int dx = q - v[k];
        int32_t d2 = (int32_t)f[v[k]] + (int32_t)(dx * dx);
        if (d2 > 16384) {
            d2 = 16384;
        }
        out[q] = (int16_t)d2;
    }
}

void zebra_fh_edt_2d(
    const uint8_t *seed_mask, int16_t *out, int16_t *tmp_buf, int h, int w
) {
    const int16_t INF_D = 4096;
    int16_t col_in[ZEBRA_MAX_S] = {0};
    int16_t col_out[ZEBRA_MAX_S] = {0};
    for (int c = 0; c < w; ++c) {
        for (int r = 0; r < h; ++r) {
            col_in[r] = seed_mask[r * w + c] ? (int16_t)0 : INF_D;
        }
        fh_edt_1d_i16(col_in, col_out, h);
        for (int r = 0; r < h; ++r) {
            tmp_buf[r * w + c] = col_out[r];
        }
    }
    for (int r = 0; r < h; ++r) {
        fh_edt_1d_i16(tmp_buf + r * w, out + r * w, w);
    }
}

/* =========================================================================
 * O(HW) 257-Bucket Dial Minimax Depression-Depth Field H = B - I
 * (Stores packed (r<<5)|c in linked-list or tracks row/col with zero div!)
 * ========================================================================= */

void zebra_dial_hole_2d(
    const uint8_t *img, uint8_t *hole_out,
    int16_t *b_val, int16_t *nxt, int16_t *head, int h, int w
) {
    int hw = h * w;
    for (int i = 0; i < hw; ++i) {
        b_val[i] = 256;
        nxt[i] = -1;
    }
    for (int i = 0; i < 257; ++i) {
        head[i] = -1;
    }
    for (int r = 0; r < h; ++r) {
        int rb = r * w;
        for (int c = 0; c < w; ++c) {
            if (r == 0 || r == h - 1 || c == 0 || c == w - 1) {
                int idx = rb + c;
                int v = (int)img[idx];
                b_val[idx] = (int16_t)v;
                nxt[idx] = head[v];
                head[v] = (int16_t)idx;
            }
        }
    }

    /* Precompute row/col lookup without any division inside the bucket loop */
    uint8_t row_of[ZEBRA_MAX_SS];
    uint8_t col_of[ZEBRA_MAX_SS];
    for (int r = 0; r < h; ++r) {
        int rb = r * w;
        for (int c = 0; c < w; ++c) {
            row_of[rb + c] = (uint8_t)r;
            col_of[rb + c] = (uint8_t)c;
        }
    }

    for (int lvl = 0; lvl < 256; ++lvl) {
        while (head[lvl] != -1) {
            int p = (int)head[lvl];
            head[lvl] = nxt[p];
            if ((int)b_val[p] < lvl) {
                continue;
            }
            int r = (int)row_of[p];
            int c = (int)col_of[p];
            if (r > 0) {
                int q = p - w;
                int iv = (int)img[q];
                int cand = iv > lvl ? iv : lvl;
                if (cand < (int)b_val[q]) {
                    b_val[q] = (int16_t)cand;
                    nxt[q] = head[cand];
                    head[cand] = (int16_t)q;
                }
            }
            if (r + 1 < h) {
                int q = p + w;
                int iv = (int)img[q];
                int cand = iv > lvl ? iv : lvl;
                if (cand < (int)b_val[q]) {
                    b_val[q] = (int16_t)cand;
                    nxt[q] = head[cand];
                    head[cand] = (int16_t)q;
                }
            }
            if (c > 0) {
                int q = p - 1;
                int iv = (int)img[q];
                int cand = iv > lvl ? iv : lvl;
                if (cand < (int)b_val[q]) {
                    b_val[q] = (int16_t)cand;
                    nxt[q] = head[cand];
                    head[cand] = (int16_t)q;
                }
            }
            if (c + 1 < w) {
                int q = p + 1;
                int iv = (int)img[q];
                int cand = iv > lvl ? iv : lvl;
                if (cand < (int)b_val[q]) {
                    b_val[q] = (int16_t)cand;
                    nxt[q] = head[cand];
                    head[cand] = (int16_t)q;
                }
            }
        }
    }

    for (int i = 0; i < hw; ++i) {
        int d = (int)b_val[i] - (int)img[i];
        hole_out[i] = (uint8_t)(d > 0 ? d : 0);
    }
}

/* =========================================================================
 * Low-SRAM Canonicalization + Base512 Feature Extraction + Canonical Stats
 * ========================================================================= */

void zebra_extract_base512_ws(
    const int32_t *raw_img, int h, int w, int canon_sz, uint8_t flags,
    zebra_workspace_t *ws, int16_t *canon_stats6_out, int32_t *raw_range_oob_out
) {
    int s = canon_sz;
    int ss = s * s;
    uint8_t *img = ws->img;
    int32_t *feat = ws->u.geom.feat;
    uint8_t fam = flags & ZEBRA_FAM_ALL;
    if (fam == 0u) {
        fam = ZEBRA_FAM_ALL;
    }

    /* 1. Raw range check + moment computation */
    int64_t m00 = 0, m10 = 0, m01 = 0;
    int32_t min_v = raw_img[0], max_v = raw_img[0];
    int r0 = h, r1 = -1, c0 = w, c1 = -1;
    for (int r = 0; r < h; ++r) {
        int rb = r * w;
        for (int c = 0; c < w; ++c) {
            int32_t v = raw_img[rb + c];
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
            if (v > 0) {
                m00 += v;
                m10 += (int64_t)r * (int64_t)v;
                m01 += (int64_t)c * (int64_t)v;
                if (v >= 24) {
                    if (r < r0) r0 = r;
                    if (r > r1) r1 = r;
                    if (c < c0) c0 = c;
                    if (c > c1) c1 = c;
                }
            }
        }
    }

    int32_t raw_oob = 0;
    if (min_v < 0 || max_v > 255 || max_v < 32) {
        raw_oob = 1;
    }
    if (raw_range_oob_out) {
        *raw_range_oob_out = raw_oob;
    }

    memset(img, 0, (size_t)ss);
    int32_t skew_q4 = 0, bbox_w = 0, bbox_h = 0;
    if (m00 > 0 && max_v > 0) {
        if (r1 < r0) {
            r0 = 0; r1 = h - 1; c0 = 0; c1 = w - 1;
        }
        bbox_h = r1 - r0 + 1;
        bbox_w = c1 - c0 + 1;
        int64_t rc_q4 = zebra_idiv_nonneg(shl_i64(m10, 4), m00);
        int64_t cc_q4 = zebra_idiv_nonneg(shl_i64(m01, 4), m00);
        int64_t mu20 = 0, mu11 = 0;
        for (int r = 0; r < h; ++r) {
            int64_t dr = shl_i64((int64_t)r, 4) - rc_q4;
            int rb = r * w;
            for (int c = 0; c < w; ++c) {
                int64_t v = raw_img[rb + c];
                if (v > 0) {
                    int64_t dc = shl_i64((int64_t)c, 4) - cc_q4;
                    mu20 += v * dr * dr;
                    mu11 += v * dr * dc;
                }
            }
        }
        if (mu20 > 256) {
            int64_t sk = zebra_idiv_signed(shl_i64(mu11, 4), mu20);
            if (sk > 12) sk = 12;
            else if (sk < -12) sk = -12;
            skew_q4 = (int32_t)sk;
        }
        int64_t center_out_q4 = shl_i64((int64_t)(s - 1), 3);
        int span = bbox_h > bbox_w ? bbox_h : bbox_w;
        if (span < 2) span = 2;
        int target_span = s >= 16 ? (s - 4) : (s - 2);
        int min_span = (h >> 1) > 2 ? (h >> 1) : 2;
        int eff_span = span > min_span ? span : min_span;
        int64_t step_q4 = zebra_idiv_nonneg(shl_i64((int64_t)eff_span, 4), (int64_t)target_span);
        if (step_q4 < 4) step_q4 = 4;
        int64_t gain_q8 = zebra_idiv_nonneg(shl_i64(255LL, 8), (int64_t)max_v);

        for (int dr_i = 0; dr_i < s; ++dr_i) {
            int64_t oy_q4 = shl_i64((int64_t)dr_i, 4) - center_out_q4;
            int64_t sy_q4 = rc_q4 + asr_i64(oy_q4 * step_q4, 4);
            int64_t shear_x_q4 = asr_i64((sy_q4 - rc_q4) * (int64_t)skew_q4, 4);
            int rb = dr_i * s;
            for (int dc_i = 0; dc_i < s; ++dc_i) {
                int64_t ox_q4 = shl_i64((int64_t)dc_i, 4) - center_out_q4;
                int64_t sx_q4 = cc_q4 + asr_i64(ox_q4 * step_q4, 4) + shear_x_q4;
                int64_t iy = asr_i64(sy_q4, 4);
                int64_t ix = asr_i64(sx_q4, 4);
                int64_t fy = sy_q4 & 15LL;
                int64_t fx = sx_q4 & 15LL;
                if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
                    int64_t p00 = raw_img[iy * w + ix];
                    int64_t p01 = (ix + 1 < w) ? raw_img[iy * w + ix + 1] : 0;
                    int64_t p10 = (iy + 1 < h) ? raw_img[(iy + 1) * w + ix] : 0;
                    int64_t p11 = (iy + 1 < h && ix + 1 < w) ? raw_img[(iy + 1) * w + ix + 1] : 0;
                    int64_t val = asr_i64(
                        p00 * (16 - fy) * (16 - fx)
                        + p01 * (16 - fy) * fx
                        + p10 * fy * (16 - fx)
                        + p11 * fy * fx,
                        8
                    );
                    val = asr_i64(val * gain_q8, 8);
                    if (val < 0) val = 0;
                    else if (val > 255) val = 255;
                    img[rb + dc_i] = (uint8_t)val;
                }
            }
        }
    }

    /* Precompute 7x7 and 4x4 cell LUTs (0 divisions inside pixel loops) */
    uint8_t g7[ZEBRA_MAX_S], g4[ZEBRA_MAX_S];
    int cnt7[49], cnt4[16];
    memset(cnt7, 0, sizeof(cnt7));
    memset(cnt4, 0, sizeof(cnt4));
    for (int i = 0; i < s; ++i) {
        g7[i] = (uint8_t)zebra_idiv_nonneg((int64_t)i * 7LL, (int64_t)s);
        g4[i] = (uint8_t)zebra_idiv_nonneg((int64_t)((unsigned)i << 2), (int64_t)s);
    }
    for (int r = 0; r < s; ++r) {
        for (int c = 0; c < s; ++c) {
            cnt7[g7[r] * 7 + g7[c]]++;
            cnt4[(g4[r] << 2) + g4[c]]++;
        }
    }

    /* Optional full-512 canonical pixel baseline for matched-dimension ablations */
    if (flags & ZEBRA_FLAG_PIXELS512) {
        memset(feat, 0, (size_t)ZEBRA_BASE_DIM * sizeof(int32_t));
        /* Pack multi-scale canonical pixels: 16x16 (256) + 12x12 (144) + 8x8 (64) + 6x6 (36) + 12 moments = 512 */
        int pos = 0;
        const int grids[4] = {16, 12, 8, 6};
        for (int gi = 0; gi < 4; ++gi) {
            int gsz = grids[gi];
            int16_t cnt_g[256];
            int ncells = gsz * gsz;
            memset(cnt_g, 0, (size_t)ncells * sizeof(int16_t));
            uint8_t map_g[ZEBRA_MAX_S];
            for (int i = 0; i < s; ++i) {
                map_g[i] = (uint8_t)zebra_idiv_nonneg((int64_t)i * (int64_t)gsz, (int64_t)s);
            }
            for (int r = 0; r < s; ++r) {
                int rb = r * s;
                int gr = map_g[r] * gsz;
                for (int c = 0; c < s; ++c) {
                    int cell = gr + map_g[c];
                    feat[pos + cell] += (int32_t)img[rb + c];
                    cnt_g[cell]++;
                }
            }
            for (int k = 0; k < ncells; ++k) {
                if (cnt_g[k] > 1) {
                    feat[pos + k] = (int32_t)zebra_idiv_signed(feat[pos + k], cnt_g[k]);
                }
            }
            pos += ncells;
        }
        feat[pos + 0] = skew_q4 * 16;
        feat[pos + 1] = (bbox_w - bbox_h) * 16;
        feat[pos + 2] = (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)bbox_w, 7), (int64_t)h);
        feat[pos + 3] = (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)bbox_h, 7), (int64_t)w);
        feat[pos + 4] = (int32_t)zebra_idiv_nonneg(m00, (int64_t)(h * w));

        /* Still compute canonical OOD stats */
        if (canon_stats6_out) {
            int64_t c_mass = 0, c_tv = 0, c_border = 0;
            int c_act = 0, c_inner = 0, c_bn = 0;
            for (int r = 0; r < s; ++r) {
                int rb = r * s;
                for (int c = 0; c < s; ++c) {
                    int v = (int)img[rb + c];
                    c_mass += v;
                    if (v >= 64) {
                        c_act++;
                        if (r >= 4 && r < s - 4 && c >= 4 && c < s - 4) c_inner++;
                    }
                    if (r == 0 || r == s - 1 || c == 0 || c == s - 1) {
                        c_border += v; c_bn++;
                    }
                    if (c + 1 < s) { int d = v - (int)img[rb + c + 1]; c_tv += d >= 0 ? d : -d; }
                    if (r + 1 < s) { int d = v - (int)img[rb + s + c]; c_tv += d >= 0 ? d : -d; }
                }
            }
            canon_stats6_out[0] = (int16_t)zebra_idiv_nonneg((int64_t)c_act * 256LL, (int64_t)ss);
            canon_stats6_out[1] = (int16_t)zebra_idiv_nonneg(shl_i64(c_tv, 5), c_mass > 1 ? c_mass : 1);
            canon_stats6_out[2] = (int16_t)zebra_idiv_nonneg(c_border, c_bn > 1 ? c_bn : 1);
            canon_stats6_out[3] = (int16_t)zebra_idiv_nonneg((int64_t)c_inner * 256LL, c_act > 1 ? c_act : 1);
            canon_stats6_out[4] = 0;
            canon_stats6_out[5] = 0;
        }
        int64_t s2 = 0;
        for (int i = 0; i < ZEBRA_BASE_DIM; ++i) s2 += (int64_t)feat[i] * (int64_t)feat[i];
        int64_t nrm = zebra_isqrt_i64(s2);
        if (nrm < 1) nrm = 1;
        for (int i = 0; i < ZEBRA_BASE_DIM; ++i) {
            int64_t val = zebra_idiv_signed(shl_i64((int64_t)feat[i], 11), nrm);
            if (val > 511) val = 511; else if (val < -511) val = -511;
            ws->base512[i] = (int16_t)val;
        }
        return;
    }

    memset(feat, 0, (size_t)ZEBRA_BASE_DIM * sizeof(int32_t));
    int half = s >> 1;
    int64_t q_sz = (int64_t)(half * half);
    if (q_sz < 1) q_sz = 1;

    /* 2. Stage 1a: Exact FH Squared EDT (SDF + Medial Core) — accumulates directly into feat! */
    int64_t sum_med = 0;
    if (fam & ZEBRA_FAM_SDF) {
        int16_t *d_bg2 = ws->u.geom.sub.edt_dial.buf_a;
        int16_t *d_fg2 = ws->u.geom.sub.edt_dial.buf_b;
        int16_t *fh_tmp = ws->u.geom.sub.edt_dial.buf_c;
        uint8_t *mask = ws->u.geom.sub.edt_dial.u8_a;

        /* bg mask -> d_bg2 */
        for (int r = 0; r < s; ++r) {
            int rb = r * s;
            for (int c = 0; c < s; ++c) {
                int idx = rb + c;
                uint8_t is_fg = img[idx] >= 64u ? 1u : 0u;
                mask[idx] = (!is_fg || r == 0 || r == s - 1 || c == 0 || c == s - 1) ? 1u : 0u;
            }
        }
        zebra_fh_edt_2d(mask, d_bg2, fh_tmp, s, s);

        /* fg mask -> d_fg2 */
        for (int i = 0; i < ss; ++i) {
            mask[i] = img[i] >= 64u ? 1u : 0u;
        }
        zebra_fh_edt_2d(mask, d_fg2, fh_tmp, s, s);

        for (int r = 0; r < s; ++r) {
            int rb = r * s;
            int gy7 = (int)g7[r] * 7;
            int gy4 = (int)g4[r] << 2;
            for (int c = 0; c < s; ++c) {
                int idx = rb + c;
                int32_t sp = (int32_t)zebra_isqrt_i64((int64_t)((uint32_t)(uint16_t)d_bg2[idx] << 8));
                int32_t sn = (int32_t)zebra_isqrt_i64((int64_t)((uint32_t)(uint16_t)d_fg2[idx] << 8));
                if (sp > 255) sp = 255;
                if (sn > 255) sn = 255;
                int cell7 = gy7 + (int)g7[c];
                feat[(cell7 << 2) + 1] += sp - (sn >> 1);
                if (r > 0 && r + 1 < s && c > 0 && c + 1 < s) {
                    int16_t v = d_bg2[idx];
                    if (v > 0 && ((v >= d_bg2[idx - 1] && v >= d_bg2[idx + 1])
                               || (v >= d_bg2[idx - s] && v >= d_bg2[idx + s]))) {
                        int cell4 = gy4 + (int)g4[c];
                        feat[324 + cell4 * 9] += sp;
                        sum_med += sp;
                    }
                }
            }
        }
    }

    /* 3. Stage 1b: O(HW) 257-Bucket Dial Minimax Hole Field (reuses edt_dial buffers!) */
    int n_holes = 0, h_max = 0;
    int64_t h_top = 0, h_bot = 0, h_left = 0, h_right = 0;
    int64_t q_hole[4] = {0, 0, 0, 0};
    int64_t hole_sum_total = 0;
    {
        uint8_t *hole = ws->u.geom.sub.edt_dial.u8_a;
        int16_t *b_val = ws->u.geom.sub.edt_dial.buf_c;
        int16_t *nxt = ws->u.geom.sub.edt_dial.buf_b;
        int16_t *head = ws->u.geom.sub.edt_dial.head;
        zebra_dial_hole_2d(img, hole, b_val, nxt, head, s, s);

        /* Count discrete beta_1 components (H >= 64) using buf_a as stack and b_val as visited */
        int16_t *stk = ws->u.geom.sub.edt_dial.buf_a;
        for (int i = 0; i < ss; ++i) b_val[i] = 0;

        for (int r = 0; r < s; ++r) {
            int rb = r * s;
            int gy7 = (int)g7[r] * 7;
            int qy = r < half ? 0 : 2;
            for (int c = 0; c < s; ++c) {
                int idx = rb + c;
                int hv = (int)hole[idx];
                hole_sum_total += hv;
                if (fam & ZEBRA_FAM_HOLE) {
                    feat[((gy7 + (int)g7[c]) << 2) + 2] += hv;
                    q_hole[qy + (c < half ? 0 : 1)] += hv;
                    if (hv > h_max) h_max = hv;
                    if (r < half) h_top += hv; else h_bot += hv;
                    if (c < half) h_left += hv; else h_right += hv;
                    if (hv >= 64 && b_val[idx] == 0) {
                        int sp_i = 0;
                        stk[sp_i++] = (int16_t)(((unsigned)r << 5) | (unsigned)c);
                        b_val[idx] = 1;
                        int area = 0;
                        while (sp_i > 0) {
                            int packed = (int)stk[--sp_i];
                            int cr = packed >> 5;
                            int cc = packed & 31;
                            int cur = cr * s + cc;
                            area++;
                            if (cr > 0 && b_val[cur - s] == 0 && hole[cur - s] >= 64u) {
                                b_val[cur - s] = 1;
                                stk[sp_i++] = (int16_t)(((unsigned)(cr - 1) << 5) | (unsigned)cc);
                            }
                            if (cr + 1 < s && b_val[cur + s] == 0 && hole[cur + s] >= 64u) {
                                b_val[cur + s] = 1;
                                stk[sp_i++] = (int16_t)(((unsigned)(cr + 1) << 5) | (unsigned)cc);
                            }
                            if (cc > 0 && b_val[cur - 1] == 0 && hole[cur - 1] >= 64u) {
                                b_val[cur - 1] = 1;
                                stk[sp_i++] = (int16_t)(((unsigned)cr << 5) | (unsigned)(cc - 1));
                            }
                            if (cc + 1 < s && b_val[cur + 1] == 0 && hole[cur + 1] >= 64u) {
                                b_val[cur + 1] = 1;
                                stk[sp_i++] = (int16_t)(((unsigned)cr << 5) | (unsigned)(cc + 1));
                            }
                        }
                        if (area >= 2) {
                            n_holes++;
                        }
                    }
                }
            }
        }
    }

    /* 4. Stage 1c: 8-Ray Optical Depth + 4 Open Cavities (streaming bottom-up, 4 arrays only!) */
    int64_t q_cn[4] = {0}, q_cs[4] = {0}, q_ce[4] = {0}, q_cw[4] = {0};
    int64_t q_i[4] = {0}, q_rg[4] = {0};
    if (fam & ZEBRA_FAM_CAVITIES) {
        uint8_t *m_n = ws->u.geom.sub.rays_hess.m_n;
        uint8_t *m_w = ws->u.geom.sub.rays_hess.m_w;
        uint8_t *m_nw = ws->u.geom.sub.rays_hess.m_nw;
        uint8_t *m_ne = ws->u.geom.sub.rays_hess.m_ne;
        memset(m_n, 0, (size_t)ss);
        memset(m_w, 0, (size_t)ss);
        memset(m_nw, 0, (size_t)ss);
        memset(m_ne, 0, (size_t)ss);
        for (int r = 0; r < s; ++r) {
            int rb = r * s;
            for (int c = 0; c < s; ++c) {
                int idx = rb + c;
                if (r > 0) {
                    uint8_t a = img[idx - s], b = m_n[idx - s];
                    m_n[idx] = a > b ? a : b;
                }
                if (c > 0) {
                    uint8_t a = img[idx - 1], b = m_w[idx - 1];
                    m_w[idx] = a > b ? a : b;
                }
                if (r > 0 && c > 0) {
                    uint8_t a = img[idx - s - 1], b = m_nw[idx - s - 1];
                    m_nw[idx] = a > b ? a : b;
                }
                if (r > 0 && c + 1 < s) {
                    uint8_t a = img[idx - s + 1], b = m_ne[idx - s + 1];
                    m_ne[idx] = a > b ? a : b;
                }
            }
        }
        /* Rolling bottom-up rows for m_s, m_sw, m_se (only 3 x 28 = 84 B!) */
        uint8_t row_s[ZEBRA_MAX_S], row_sw[ZEBRA_MAX_S], row_se[ZEBRA_MAX_S];
        uint8_t next_s[ZEBRA_MAX_S], next_sw[ZEBRA_MAX_S], next_se[ZEBRA_MAX_S];
        memset(row_s, 0, sizeof(row_s));
        memset(row_sw, 0, sizeof(row_sw));
        memset(row_se, 0, sizeof(row_se));
        for (int r = s - 1; r >= 0; --r) {
            int rb = r * s;
            int gy4 = (int)g4[r] << 2;
            int qy = r < half ? 0 : 2;
            uint8_t cur_me = 0;
            for (int c = s - 1; c >= 0; --c) {
                int idx = rb + c;
                uint8_t ms = 0, msw = 0, mse = 0, me = cur_me;
                if (r + 1 < s) {
                    uint8_t a = img[idx + s], b = row_s[c];
                    ms = a > b ? a : b;
                    if (c > 0) {
                        uint8_t a2 = img[idx + s - 1], b2 = row_sw[c - 1];
                        msw = a2 > b2 ? a2 : b2;
                    }
                    if (c + 1 < s) {
                        uint8_t a3 = img[idx + s + 1], b3 = row_se[c + 1];
                        mse = a3 > b3 ? a3 : b3;
                    }
                }
                next_s[c] = ms;
                next_sw[c] = msw;
                next_se[c] = mse;

                int iv = (int)img[idx];
                int mn = (int)m_n[idx], mw = (int)m_w[idx];
                int msi = (int)ms, mei = (int)me;
                int w3, op, cn, cs, ce, cw;
                w3 = msi < mei ? msi : mei; if (mw < w3) w3 = mw; op = iv > mn ? iv : mn; cn = w3 > op ? w3 - op : 0;
                w3 = mn < mei ? mn : mei;   if (mw < w3) w3 = mw; op = iv > msi ? iv : msi; cs = w3 > op ? w3 - op : 0;
                w3 = mn < msi ? mn : msi;   if (mw < w3) w3 = mw; op = iv > mei ? iv : mei; ce = w3 > op ? w3 - op : 0;
                w3 = mn < msi ? mn : msi;   if (mei < w3) w3 = mei; op = iv > mw ? iv : mw; cw = w3 > op ? w3 - op : 0;

                int s8 = 0;
                if (mn > iv) s8 += mn - iv;
                if (msi > iv) s8 += msi - iv;
                if (mei > iv) s8 += mei - iv;
                if (mw > iv) s8 += mw - iv;
                if ((int)m_nw[idx] > iv) s8 += (int)m_nw[idx] - iv;
                if ((int)m_ne[idx] > iv) s8 += (int)m_ne[idx] - iv;
                if ((int)msw > iv) s8 += (int)msw - iv;
                if ((int)mse > iv) s8 += (int)mse - iv;
                int opt = s8 >> 3;

                int b_tp = 324 + (gy4 + (int)g4[c]) * 9;
                feat[b_tp + 1] += cn;
                feat[b_tp + 2] += cs;
                feat[b_tp + 3] += ce;
                feat[b_tp + 4] += cw;
                feat[b_tp + 5] += opt;

                int q = qy + (c < half ? 0 : 1);
                q_cn[q] += cn; q_cs[q] += cs; q_ce[q] += ce; q_cw[q] += cw;

                /* Update cur_me for c - 1 */
                uint8_t ivu = img[idx];
                cur_me = ivu > me ? ivu : me;
            }
            memcpy(row_s, next_s, (size_t)s);
            memcpy(row_sw, next_sw, (size_t)s);
            memcpy(row_se, next_se, (size_t)s);
        }
    }

    /* 5. Stage 1d: Intensity + Pascal [1,2,1] Hessian + Stokes 2-theta + 8-dir OG + Canonical OOD Stats */
    uint8_t *sm = ws->u.geom.sub.rays_hess.sm;
    int16_t *tmp_s = ws->u.geom.sub.rays_hess.tmp_s;
    for (int r = 0; r < s; ++r) {
        int rb = r * s;
        for (int c = 0; c < s; ++c) {
            int cm = c > 0 ? c - 1 : 0;
            int cp = c + 1 < s ? c + 1 : s - 1;
            tmp_s[rb + c] = (int16_t)((int)img[rb + cm] + ((int)img[rb + c] << 1) + (int)img[rb + cp]);
        }
    }
    for (int r = 0; r < s; ++r) {
        int rm = (r > 0 ? r - 1 : 0) * s;
        int rc = r * s;
        int rp = (r + 1 < s ? r + 1 : s - 1) * s;
        for (int c = 0; c < s; ++c) {
            int32_t v = (int32_t)tmp_s[rm + c] + ((int32_t)tmp_s[rc + c] << 1) + (int32_t)tmp_s[rp + c];
            sm[rc + c] = (uint8_t)(v >> 4);
        }
    }

    const int dx8[8] = {16, 11, 0, -11, -16, -11, 0, 11};
    const int dy8[8] = {0, 11, 16, 11, 0, -11, -16, -11};
    int64_t sum_dp = 0, sum_dn = 0, sum_ridge = 0;
    int64_t c_mass = 0, c_tv = 0, c_border = 0;
    int c_act = 0, c_inner = 0, c_bn = 0;

    for (int r = 0; r < s; ++r) {
        int rm = (r > 0 ? r - 1 : 0) * s;
        int rc = r * s;
        int rp = (r + 1 < s ? r + 1 : s - 1) * s;
        int gy7 = (int)g7[r] * 7;
        int gy4 = (int)g4[r] << 2;
        int qy = r < half ? 0 : 2;
        for (int c = 0; c < s; ++c) {
            int cm = c > 0 ? c - 1 : 0;
            int cp = c + 1 < s ? c + 1 : s - 1;
            int idx = rc + c;
            int iv = (int)img[idx];

            /* Canonical brightness-invariant stats (always computed) */
            c_mass += iv;
            if (iv >= 64) {
                c_act++;
                if (r >= 4 && r < s - 4 && c >= 4 && c < s - 4) c_inner++;
            }
            if (r == 0 || r == s - 1 || c == 0 || c == s - 1) {
                c_border += iv; c_bn++;
            }
            if (c + 1 < s) { int d = iv - (int)img[rc + c + 1]; c_tv += d >= 0 ? d : -d; }
            if (r + 1 < s) { int d = iv - (int)img[rc + s + c]; c_tv += d >= 0 ? d : -d; }

            int cell7 = gy7 + (int)g7[c];
            int cell4 = gy4 + (int)g4[c];
            int q = qy + (c < half ? 0 : 1);

            if (fam & ZEBRA_FAM_INTENSITY) {
                feat[cell7 << 2] += iv;
                q_i[q] += iv;
            }

            int64_t ix = (int64_t)sm[rc + cp] - (int64_t)sm[rc + cm];
            int64_t iy = (int64_t)sm[rp + c] - (int64_t)sm[rm + c];
            int64_t ixx = (int64_t)sm[rc + cp] - shl_i64((int64_t)sm[idx], 1) + (int64_t)sm[rc + cm];
            int64_t iyy = (int64_t)sm[rp + c] - shl_i64((int64_t)sm[idx], 1) + (int64_t)sm[rm + c];
            int64_t ixy = asr_i64((int64_t)sm[rp + cp] - (int64_t)sm[rp + cm] - (int64_t)sm[rm + cp] + (int64_t)sm[rm + cm], 2);
            int64_t rg = -(ixx + iyy);
            int32_t rg_pos = rg > 0 ? (int32_t)rg : 0;
            sum_ridge += rg_pos;

            if (fam & ZEBRA_FAM_HESSIAN) {
                feat[(cell7 << 2) + 3] += rg_pos;
                q_rg[q] += rg_pos;

                int64_t qv = ix * ix - iy * iy;
                int32_t sq = qv >= 0 ? (int32_t)zebra_isqrt_i64(qv) : -(int32_t)zebra_isqrt_i64(-qv);
                int64_t uv = shl_i64(ix * iy, 1);
                int32_t su = uv >= 0 ? (int32_t)zebra_isqrt_i64(uv) : -(int32_t)zebra_isqrt_i64(-uv);
                int64_t dh = ixx * iyy - ixy * ixy;
                int32_t dp = 0, dn = 0;
                if (dh >= 0) { dp = (int32_t)zebra_isqrt_i64(dh); }
                else         { dn = (int32_t)zebra_isqrt_i64(-dh); }
                sum_dp += dp;
                sum_dn += dn;

                int b_tp = 324 + cell4 * 9;
                feat[b_tp + 6] += sq;
                feat[b_tp + 7] += su;
                feat[b_tp + 8] += dp - dn;

                int b_og = 196 + (cell4 << 3);
                for (int d = 0; d < 8; ++d) {
                    int64_t pr = asr_i64(ix * (int64_t)dx8[d] + iy * (int64_t)dy8[d], 4);
                    if (pr > 0) {
                        feat[b_og + d] += (int32_t)pr;
                    }
                }
            }
        }
    }

    if (canon_stats6_out) {
        canon_stats6_out[0] = (int16_t)zebra_idiv_nonneg((int64_t)c_act * 256LL, (int64_t)ss);
        canon_stats6_out[1] = (int16_t)zebra_idiv_nonneg(shl_i64(c_tv, 5), c_mass > 1 ? c_mass : 1);
        canon_stats6_out[2] = (int16_t)zebra_idiv_nonneg(c_border, c_bn > 1 ? c_bn : 1);
        canon_stats6_out[3] = (int16_t)zebra_idiv_nonneg((int64_t)c_inner * 256LL, c_act > 1 ? c_act : 1);
        canon_stats6_out[4] = (int16_t)zebra_idiv_nonneg(hole_sum_total * 4LL, (int64_t)ss);
        canon_stats6_out[5] = (int16_t)zebra_idiv_nonneg(shl_i64(sum_ridge, 5), c_mass > 1 ? c_mass : 1);
    }

    /* 6. Normalize cell averages */
    for (int cell = 0; cell < 49; ++cell) {
        int nc = cnt7[cell];
        if (nc > 1) {
            int base = cell << 2;
            for (int k = 0; k < 4; ++k) {
                feat[base + k] = (int32_t)zebra_idiv_signed(feat[base + k], nc);
            }
        }
    }
    for (int cell = 0; cell < 16; ++cell) {
        int nc = cnt4[cell];
        if (nc > 1) {
            int b_og = 196 + (cell << 3);
            for (int d = 0; d < 8; ++d) {
                feat[b_og + d] = (int32_t)zebra_idiv_signed(feat[b_og + d], nc);
            }
            int b_tp = 324 + cell * 9;
            for (int k = 0; k < 9; ++k) {
                feat[b_tp + k] = (int32_t)zebra_idiv_signed(feat[b_tp + k], nc);
            }
        }
    }

    /* 7. Pack 44 global & 2x2 invariants at [468..511] */
    const int g = 468;
    feat[g + 0] = skew_q4 * 16;
    feat[g + 1] = (bbox_w - bbox_h) * 16;
    feat[g + 2] = (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)bbox_w, 7), (int64_t)h);
    feat[g + 3] = (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)bbox_h, 7), (int64_t)w);
    feat[g + 4] = (int32_t)zebra_idiv_nonneg(m00, (int64_t)(h * w));
    if (fam & ZEBRA_FAM_HOLE) {
        feat[g + 5] = n_holes * 96;
        feat[g + 6] = h_max;
        feat[g + 7] = (int32_t)zebra_idiv_signed(h_top - h_bot, q_sz);
        feat[g + 8] = (int32_t)zebra_idiv_signed(h_left - h_right, q_sz);
        feat[g + 9] = (int32_t)zebra_idiv_nonneg(h_top + h_bot, shl_i64(q_sz, 1));
    }
    for (int q = 0; q < 4; ++q) {
        if (fam & ZEBRA_FAM_HOLE)      feat[g + 10 + q] = (int32_t)zebra_idiv_nonneg(q_hole[q], q_sz);
        if (fam & ZEBRA_FAM_CAVITIES) {
            feat[g + 14 + q] = (int32_t)zebra_idiv_nonneg(q_cn[q], q_sz);
            feat[g + 18 + q] = (int32_t)zebra_idiv_nonneg(q_cs[q], q_sz);
            feat[g + 22 + q] = (int32_t)zebra_idiv_nonneg(q_ce[q], q_sz);
            feat[g + 26 + q] = (int32_t)zebra_idiv_nonneg(q_cw[q], q_sz);
        }
        if (fam & ZEBRA_FAM_INTENSITY) feat[g + 30 + q] = (int32_t)zebra_idiv_nonneg(q_i[q], q_sz);
        if (fam & ZEBRA_FAM_HESSIAN)   feat[g + 34 + q] = (int32_t)zebra_idiv_nonneg(q_rg[q], q_sz);
    }
    if (fam & ZEBRA_FAM_CAVITIES) {
        feat[g + 38] = (int32_t)zebra_idiv_signed((q_ce[0] + q_ce[2]) - (q_cw[0] + q_cw[2]), q_sz);
        feat[g + 39] = (int32_t)zebra_idiv_signed((q_ce[1] + q_ce[3]) - (q_cw[1] + q_cw[3]), q_sz);
        feat[g + 40] = (int32_t)zebra_idiv_signed((q_cn[0] + q_cn[1]) - (q_cs[2] + q_cs[3]), q_sz);
    }
    if (fam & ZEBRA_FAM_HESSIAN) {
        feat[g + 41] = (int32_t)zebra_idiv_nonneg(sum_dp, (int64_t)ss);
        feat[g + 42] = (int32_t)zebra_idiv_nonneg(sum_dn, (int64_t)ss);
    }
    if (fam & ZEBRA_FAM_SDF) {
        feat[g + 43] = (int32_t)zebra_idiv_nonneg(sum_med, (int64_t)ss);
    }

    /* 8. Pure-integer L2 normalization onto int16 sphere (norm ~ 2048) */
    int64_t s2 = 0;
    for (int i = 0; i < ZEBRA_BASE_DIM; ++i) {
        s2 += (int64_t)feat[i] * (int64_t)feat[i];
    }
    int64_t nrm = zebra_isqrt_i64(s2);
    if (nrm < 1) nrm = 1;
    for (int i = 0; i < ZEBRA_BASE_DIM; ++i) {
        int64_t val = zebra_idiv_signed(shl_i64((int64_t)feat[i], 11), nrm);
        if (val > 511) val = 511;
        else if (val < -511) val = -511;
        ws->base512[i] = (int16_t)val;
    }
}

/* =========================================================================
 * Stage-2 Geometric Difference Features (Gap-Closing, Endpoint Continuation,
 * Bucket-Ordered Union-Find Persistence) — Reuses ws->u.stage2 (< 8.4 KiB!)
 * ========================================================================= */

static void count_enclosed_halves(
    const uint8_t *closed, uint8_t *vis, int16_t *stk, int s,
    int *area_top_out, int *area_bot_out
) {
    int ss = s * s;
    int half = s >> 1;
    memset(vis, 0, (size_t)ss);
    int sp = 0;
    /* Seed all exterior background pixels on border */
    for (int r = 0; r < s; ++r) {
        int rb = r * s;
        for (int c = 0; c < s; ++c) {
            if (r == 0 || r == s - 1 || c == 0 || c == s - 1) {
                int idx = rb + c;
                if (closed[idx] == 0u && vis[idx] == 0u) {
                    vis[idx] = 1u;
                    stk[sp++] = (int16_t)(((unsigned)r << 5) | (unsigned)c);
                }
            }
        }
    }
    while (sp > 0) {
        int packed = (int)stk[--sp];
        int r = packed >> 5;
        int c = packed & 31;
        int cur = r * s + c;
        if (r > 0 && closed[cur - s] == 0u && vis[cur - s] == 0u) {
            vis[cur - s] = 1u;
            stk[sp++] = (int16_t)(((unsigned)(r - 1) << 5) | (unsigned)c);
        }
        if (r + 1 < s && closed[cur + s] == 0u && vis[cur + s] == 0u) {
            vis[cur + s] = 1u;
            stk[sp++] = (int16_t)(((unsigned)(r + 1) << 5) | (unsigned)c);
        }
        if (c > 0 && closed[cur - 1] == 0u && vis[cur - 1] == 0u) {
            vis[cur - 1] = 1u;
            stk[sp++] = (int16_t)(((unsigned)r << 5) | (unsigned)(c - 1));
        }
        if (c + 1 < s && closed[cur + 1] == 0u && vis[cur + 1] == 0u) {
            vis[cur + 1] = 1u;
            stk[sp++] = (int16_t)(((unsigned)r << 5) | (unsigned)(c + 1));
        }
    }
    int atop = 0, abot = 0;
    for (int r = 1; r < s - 1; ++r) {
        int rb = r * s;
        for (int c = 1; c < s - 1; ++c) {
            int idx = rb + c;
            if (closed[idx] == 0u && vis[idx] == 0u) {
                if (r < half) atop++;
                else abot++;
            }
        }
    }
    *area_top_out = atop;
    *area_bot_out = abot;
}

static int uf_find(int16_t *parent, int x) {
    int r = x;
    while ((int)parent[r] != r) {
        r = (int)parent[r];
    }
    while ((int)parent[x] != r) {
        int nx = (int)parent[x];
        parent[x] = (int16_t)r;
        x = nx;
    }
    return r;
}

void zebra_extract_stage2_feats_ws(
    int canon_sz, zebra_workspace_t *ws, zebra_stage2_feats_t *out
) {
    const int s = canon_sz;
    const int ss = s * s;
    const int half = s >> 1;
    const uint8_t *img = ws->img;
    memset(out, 0, sizeof(*out));

    /* ---- (i) Gap-Closing Radius via exact FH EDT morphological closing ---- */
    {
        int16_t *d_fg2 = ws->u.stage2.st.morph.d_fg2;
        int16_t *d_tmp = ws->u.stage2.st.morph.d_tmp;
        int16_t *d_out = ws->u.stage2.st.morph.d_out;
        uint8_t *mask_a = ws->u.stage2.st.morph.mask_a;
        uint8_t *mask_b = ws->u.stage2.st.morph.mask_b;
        int16_t *stk = ws->u.stage2.st.morph.stk;

        for (int i = 0; i < ss; ++i) {
            mask_a[i] = img[i] >= 64u ? 1u : 0u;
        }
        zebra_fh_edt_2d(mask_a, d_fg2, d_tmp, s, s);

        int r_top = 5, r_bot = 5;
        int base_area = 0, max_gain = 0;
        for (int rad = 0; rad <= 4; ++rad) {
            if (rad == 0) {
                for (int i = 0; i < ss; ++i) mask_a[i] = img[i] >= 64u ? 1u : 0u;
            } else {
                int r2 = rad * rad;
                int er2 = (rad - 1) * (rad - 1);
                if (rad == 1) {
                    for (int i = 0; i < ss; ++i) {
                        mask_a[i] = ((int)d_fg2[i] <= r2) ? 1u : 0u;
                    }
                } else {
                    for (int r = 0; r < s; ++r) {
                        int rb = r * s;
                        for (int c = 0; c < s; ++c) {
                            int idx = rb + c;
                            int is_border = (r == 0 || r == s - 1 || c == 0 || c == s - 1);
                            mask_b[idx] = (is_border || (int)d_fg2[idx] > r2) ? 1u : 0u;
                        }
                    }
                    zebra_fh_edt_2d(mask_b, d_out, d_tmp, s, s);
                    for (int i = 0; i < ss; ++i) {
                        mask_a[i] = ((int)d_out[i] > er2) ? 1u : 0u;
                    }
                }
            }
            int atop = 0, abot = 0;
            count_enclosed_halves(mask_a, mask_b, stk, s, &atop, &abot);
            if (rad == 0) {
                base_area = atop + abot;
            } else {
                int gain = (atop + abot) - base_area;
                if (gain > max_gain) max_gain = gain;
            }
            if (r_top == 5 && atop >= 3) r_top = rad;
            if (r_bot == 5 && abot >= 3) r_bot = rad;
        }
        out->r_top = r_top;
        out->r_bot = r_bot;
        out->new_loop_area = max_gain;
        /* Signed upper-vs-lower + total gap-closing score: separates (4,9), (5,6), (3,8) */
        out->f0_gap = (5 - r_top) * 24 - (5 - r_bot) * 16 + (max_gain > 32 ? 32 : max_gain);

        /* ---- (ii) Endpoint Continuation via Zhang-Suen thinning + tangent dot products ---- */
        for (int i = 0; i < ss; ++i) {
            mask_a[i] = img[i] >= 64u ? 1u : 0u;
        }
        for (int pass = 0; pass < 6; ++pass) {
            int changed = 0;
            for (int step = 0; step < 2; ++step) {
                memset(mask_b, 0, (size_t)ss);
                for (int r = 1; r < s - 1; ++r) {
                    int rb = r * s;
                    for (int c = 1; c < s - 1; ++c) {
                        int idx = rb + c;
                        if (!mask_a[idx]) continue;
                        uint8_t p2 = mask_a[idx - s];
                        uint8_t p3 = mask_a[idx - s + 1];
                        uint8_t p4 = mask_a[idx + 1];
                        uint8_t p5 = mask_a[idx + s + 1];
                        uint8_t p6 = mask_a[idx + s];
                        uint8_t p7 = mask_a[idx + s - 1];
                        uint8_t p8 = mask_a[idx - 1];
                        uint8_t p9 = mask_a[idx - s - 1];
                        int b = (int)(p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9);
                        if (b < 2 || b > 6) continue;
                        int a = (int)((!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6)
                                    + (!p6 && p7) + (!p7 && p8) + (!p8 && p9) + (!p9 && p2));
                        if (a != 1) continue;
                        if (step == 0) {
                            if ((p2 & p4 & p6) == 0u && (p4 & p6 & p8) == 0u) mask_b[idx] = 1u;
                        } else {
                            if ((p2 & p4 & p8) == 0u && (p2 & p6 & p8) == 0u) mask_b[idx] = 1u;
                        }
                    }
                }
                for (int i = 0; i < ss; ++i) {
                    if (mask_b[i]) {
                        mask_a[i] = 0u;
                        changed = 1;
                    }
                }
            }
            if (!changed) break;
        }

        /* Collect up to 16 skeleton endpoints and trace 3-step outward tangents */
        int ep_r[16], ep_c[16], ep_tr[16], ep_tc[16], ep_nt[16];
        int n_ep = 0;
        const int dr8[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
        const int dc8[8] = {0, 1, 1, 1, 0, -1, -1, -1};
        for (int r = 1; r < s - 1 && n_ep < 16; ++r) {
            int rb = r * s;
            for (int c = 1; c < s - 1 && n_ep < 16; ++c) {
                int idx = rb + c;
                if (!mask_a[idx]) continue;
                int nb = 0;
                for (int d = 0; d < 8; ++d) {
                    nb += (int)mask_a[(r + dr8[d]) * s + (c + dc8[d])];
                }
                if (nb == 1) {
                    int cr = r, cc = c, pr = -1, pc = -1;
                    for (int stp = 0; stp < 3; ++stp) {
                        int nr = -1, nc = -1;
                        for (int d = 0; d < 8; ++d) {
                            int rr = cr + dr8[d], ccc = cc + dc8[d];
                            if (rr >= 0 && rr < s && ccc >= 0 && ccc < s
                                && mask_a[rr * s + ccc] && !(rr == pr && ccc == pc)) {
                                nr = rr; nc = ccc;
                                break;
                            }
                        }
                        if (nr < 0) break;
                        pr = cr; pc = cc;
                        cr = nr; cc = nc;
                    }
                    int tr = (r - cr) * 4;
                    int tc = (c - cc) * 4;
                    int nt = (int)zebra_isqrt_i64((int64_t)(tr * tr + tc * tc));
                    if (nt < 1) nt = 1;
                    ep_r[n_ep] = r; ep_c[n_ep] = c;
                    ep_tr[n_ep] = tr; ep_tc[n_ep] = tc; ep_nt[n_ep] = nt;
                    n_ep++;
                }
            }
        }
        int best_top = 0, best_bot = 0;
        for (int i = 0; i < n_ep; ++i) {
            for (int j = i + 1; j < n_ep; ++j) {
                int dr = ep_r[j] - ep_r[i];
                int dc = ep_c[j] - ep_c[i];
                int d2 = dr * dr + dc * dc;
                if (d2 < 4 || d2 > 144) continue;
                int64_t a_ij = (int64_t)ep_tr[i] * (int64_t)dr + (int64_t)ep_tc[i] * (int64_t)dc;
                int64_t a_ji = -((int64_t)ep_tr[j] * (int64_t)dr + (int64_t)ep_tc[j] * (int64_t)dc);
                if (a_ij > 0 && a_ji > 0) {
                    int64_t den = (int64_t)ep_nt[i] * (int64_t)ep_nt[j] * (int64_t)d2;
                    int64_t cprod = zebra_idiv_nonneg(shl_i64(a_ij * a_ji, 8), den);
                    int32_t bridge = (int32_t)zebra_idiv_nonneg(shl_i64(cprod, 4), (int64_t)(d2 + 8));
                    int mid_r = (ep_r[i] + ep_r[j]) >> 1;
                    if (mid_r < half) {
                        if (bridge > best_top) best_top = bridge;
                    } else {
                        if (bridge > best_bot) best_bot = bridge;
                    }
                }
            }
        }
        if (best_top > 255) best_top = 255;
        if (best_bot > 255) best_bot = 255;
        out->ep_best_top = best_top;
        out->ep_best_bot = best_bot;
        out->ep_count = n_ep;
        out->f1_ep = (best_top - best_bot) + (n_ep - 2) * 16;
    }

    /* ---- (iii) Bucket-Ordered Union-Find Persistence (Exterior Sentinel = ss) ---- */
    {
        int16_t *parent = ws->u.stage2.st.uf.parent;
        int16_t *birth = ws->u.stage2.st.uf.birth;
        int16_t *area = ws->u.stage2.st.uf.area;
        int16_t *ysum = ws->u.stage2.st.uf.ysum;
        int16_t *nxt = ws->u.stage2.st.uf.nxt;
        int16_t *head = ws->u.stage2.st.uf.head;

        const int SENT = ss;
        for (int i = 0; i < 256; ++i) head[i] = -1;
        for (int i = 0; i < ss; ++i) {
            parent[i] = -1; /* inactive */
            birth[i] = 0;
            area[i] = 0;
            ysum[i] = 0;
            int v = (int)img[i];
            nxt[i] = head[v];
            head[v] = (int16_t)i;
        }
        parent[SENT] = (int16_t)SENT;
        birth[SENT] = -1;
        area[SENT] = 10000;
        ysum[SENT] = 0;

        uint8_t row_of[ZEBRA_MAX_SS];
        uint8_t col_of[ZEBRA_MAX_SS];
        for (int r = 0; r < s; ++r) {
            int rb = r * s;
            for (int c = 0; c < s; ++c) {
                row_of[rb + c] = (uint8_t)r;
                col_of[rb + c] = (uint8_t)c;
            }
        }

        int p1 = 0, p2 = 0, y1_q4 = half << 4, y2_q4 = half << 4;
        for (int lvl = 0; lvl < 256; ++lvl) {
            int p = (int)head[lvl];
            while (p != -1) {
                int next_p = (int)nxt[p];
                int r = (int)row_of[p];
                int c = (int)col_of[p];
                parent[p] = (int16_t)p;
                birth[p] = (int16_t)lvl;
                area[p] = 1;
                ysum[p] = (int16_t)r;

                int nbs[5];
                int n_nb = 0;
                if (r == 0 || r == s - 1 || c == 0 || c == s - 1) nbs[n_nb++] = SENT;
                if (r > 0 && parent[p - s] != -1) nbs[n_nb++] = p - s;
                if (r + 1 < s && parent[p + s] != -1) nbs[n_nb++] = p + s;
                if (c > 0 && parent[p - 1] != -1) nbs[n_nb++] = p - 1;
                if (c + 1 < s && parent[p + 1] != -1) nbs[n_nb++] = p + 1;

                for (int k = 0; k < n_nb; ++k) {
                    int ra = uf_find(parent, p);
                    int rb = uf_find(parent, nbs[k]);
                    if (ra == rb) continue;
                    /* Elder rule: lower birth survives (SENT has birth = -1) */
                    int elder = ra, younger = rb;
                    if (birth[rb] < birth[ra] || (birth[rb] == birth[ra] && area[rb] > area[ra])) {
                        elder = rb;
                        younger = ra;
                    }
                    if (younger != SENT) {
                        int pers = lvl - (int)birth[younger];
                        int ar = (int)area[younger];
                        if (pers >= 16 && ar >= 2) {
                            int ym_q4 = (int)zebra_idiv_nonneg(shl_i64((int64_t)ysum[younger], 4), (int64_t)ar);
                            if (pers > p1) {
                                p2 = p1; y2_q4 = y1_q4;
                                p1 = pers; y1_q4 = ym_q4;
                            } else if (pers > p2) {
                                p2 = pers; y2_q4 = ym_q4;
                            }
                        }
                    }
                    parent[younger] = (int16_t)elder;
                    if (elder != SENT) {
                        area[elder] = (int16_t)(area[elder] + area[younger]);
                        ysum[elder] = (int16_t)(ysum[elder] + ysum[younger]);
                    }
                }
                p = next_p;
            }
        }
        out->uf_p1 = p1;
        out->uf_p2 = p2;
        out->uf_y1_q4 = y1_q4;
        out->uf_y2_q4 = y2_q4;
        /* Signed vertical dominance + 2nd-loop persistence (separates 8 vs 0/6/9 and 6 vs 9!) */
        int32_t v_shift = (half << 4) - y1_q4; /* positive if primary hole is in upper half */
        out->f2_uf = asr_i32(p1 * v_shift, 7) + p2;
    }
}

/* =========================================================================
 * 128-bit k=32 k-WTA Fingerprint Over Base512
 * ========================================================================= */

void zebra_base512_to_kwta128(const int16_t *base512, uint64_t *lo64, uint64_t *hi64) {
    int32_t sc[128];
    uint8_t used[128];
    for (int g = 0; g < 128; ++g) {
        int b = g << 2;
        sc[g] = (int32_t)base512[b] + (int32_t)base512[b + 1]
              + (int32_t)base512[b + 2] + (int32_t)base512[b + 3];
        used[g] = 0u;
    }
    uint64_t lo = 0ULL, hi = 0ULL;
    for (int k = 0; k < 32; ++k) {
        int best_g = -1;
        int32_t best_v = -2147483647;
        for (int g = 0; g < 128; ++g) {
            if (!used[g] && sc[g] > best_v) {
                best_v = sc[g];
                best_g = g;
            }
        }
        if (best_g < 0) break;
        used[best_g] = 1u;
        if (best_g < 64) {
            lo |= (1ULL << (unsigned)best_g);
        } else {
            hi |= (1ULL << (unsigned)(best_g - 64));
        }
    }
    *lo64 = lo;
    *hi64 = hi;
}

/* =========================================================================
 * Streaming 512-point FWHT + Direct Packed int3/int4/int6 Accumulation
 * ========================================================================= */

static void fwht_512_c(int32_t a[ZEBRA_BASE_DIM]) {
    for (int step = 1; step < ZEBRA_BASE_DIM; step <<= 1) {
        int jump = step << 1;
        for (int i = 0; i < ZEBRA_BASE_DIM; i += jump) {
            for (int j = i; j < i + step; ++j) {
                int32_t u = a[j];
                int32_t v = a[j + step];
                a[j] = u + v;
                a[j + step] = u - v;
            }
        }
    }
    for (int i = 0; i < ZEBRA_BASE_DIM; ++i) {
        a[i] = asr_i32(a[i], 5);
    }
}

void zebra_lift_fwht(
    const int16_t *base512, int total_dim, uint64_t seed, int16_t *out,
    int32_t *cur_h, int32_t *prev_h
) {
    int lim0 = total_dim < ZEBRA_BASE_DIM ? total_dim : ZEBRA_BASE_DIM;
    for (int i = 0; i < lim0; ++i) {
        out[i] = base512[i];
    }
    if (total_dim <= ZEBRA_BASE_DIM) {
        return;
    }
    uint64_t st = seed;
    int pos = ZEBRA_BASE_DIM;
    int bidx = 0;
    while (pos < total_dim) {
        for (int k = 0; k < ZEBRA_BASE_DIM; k += 64) {
            uint64_t bits = sm64_next(&st);
            for (int b = 0; b < 64; ++b) {
                int32_t v = (int32_t)base512[k + b];
                cur_h[k + b] = ((bits >> (unsigned)b) & 1ULL) ? -v : v;
            }
        }
        fwht_512_c(cur_h);
        int take = total_dim - pos;
        if (take > ZEBRA_BASE_DIM) take = ZEBRA_BASE_DIM;
        if ((bidx & 1) == 0) {
            for (int j = 0; j < take; ++j) {
                int32_t hv = cur_h[j];
                if (hv > 511) hv = 511;
                out[pos + j] = (int16_t)(hv > 0 ? hv : 0);
            }
            memcpy(prev_h, cur_h, (size_t)ZEBRA_BASE_DIM * sizeof(int32_t));
        } else {
            for (int j = 0; j < take; ++j) {
                int32_t pr = asr_i32(cur_h[j] * prev_h[j], 7);
                if (pr > 511) pr = 511;
                else if (pr < -511) pr = -511;
                out[pos + j] = (int16_t)pr;
            }
        }
        pos += take;
        bidx++;
    }
}

/* Direct packed row-block dot product (zero unpacked weight allocation!) */
static int32_t dot_packed_block(
    const uint8_t *w_row, int weight_bits, int dim_off, int len, const int16_t *x_blk
) {
    int32_t acc = 0;
    if (weight_bits == 3) {
        /* 8 weights per 3 bytes; dim_off is always a multiple of 8 (512) */
        const uint8_t *p = w_row + ((size_t)(dim_off >> 3) * 3u);
        int i = 0;
        while (i + 8 <= len) {
            uint32_t pack24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            p += 3;
            acc += ((int32_t)(pack24 & 7u) - 4) * (int32_t)x_blk[i + 0];
            acc += ((int32_t)((pack24 >> 3) & 7u) - 4) * (int32_t)x_blk[i + 1];
            acc += ((int32_t)((pack24 >> 6) & 7u) - 4) * (int32_t)x_blk[i + 2];
            acc += ((int32_t)((pack24 >> 9) & 7u) - 4) * (int32_t)x_blk[i + 3];
            acc += ((int32_t)((pack24 >> 12) & 7u) - 4) * (int32_t)x_blk[i + 4];
            acc += ((int32_t)((pack24 >> 15) & 7u) - 4) * (int32_t)x_blk[i + 5];
            acc += ((int32_t)((pack24 >> 18) & 7u) - 4) * (int32_t)x_blk[i + 6];
            acc += ((int32_t)((pack24 >> 21) & 7u) - 4) * (int32_t)x_blk[i + 7];
            i += 8;
        }
        if (i < len) {
            uint32_t pack24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            for (int k = 0; i + k < len; ++k) {
                acc += ((int32_t)((pack24 >> (unsigned)(k * 3)) & 7u) - 4) * (int32_t)x_blk[i + k];
            }
        }
    } else if (weight_bits == 4) {
        const uint8_t *p = w_row + (size_t)(dim_off >> 1);
        int i = 0;
        while (i + 1 < len) {
            uint8_t byte = *p++;
            acc += ((int32_t)(byte & 15u) - 8) * (int32_t)x_blk[i];
            acc += ((int32_t)((byte >> 4) & 15u) - 8) * (int32_t)x_blk[i + 1];
            i += 2;
        }
        if (i < len) {
            acc += ((int32_t)(p[0] & 15u) - 8) * (int32_t)x_blk[i];
        }
    } else {
        /* int6: 4 weights per 3 bytes */
        const uint8_t *p = w_row + ((size_t)(dim_off >> 2) * 3u);
        int i = 0;
        while (i + 4 <= len) {
            uint32_t pack24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            p += 3;
            acc += ((int32_t)(pack24 & 63u) - 32) * (int32_t)x_blk[i + 0];
            acc += ((int32_t)((pack24 >> 6) & 63u) - 32) * (int32_t)x_blk[i + 1];
            acc += ((int32_t)((pack24 >> 12) & 63u) - 32) * (int32_t)x_blk[i + 2];
            acc += ((int32_t)((pack24 >> 18) & 63u) - 32) * (int32_t)x_blk[i + 3];
            i += 4;
        }
        if (i < len) {
            uint32_t pack24 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
            for (int k = 0; i + k < len; ++k) {
                acc += ((int32_t)((pack24 >> (unsigned)(k * 6)) & 63u) - 32) * (int32_t)x_blk[i + k];
            }
        }
    }
    return acc;
}

static size_t packed_row_bytes(int dim, int weight_bits) {
    if (weight_bits == 3) {
        return (size_t)(((dim + 7) >> 3) * 3);
    }
    if (weight_bits == 6) {
        return (size_t)(((dim + 3) >> 2) * 3);
    }
    return (size_t)((dim + 1) >> 1);
}

/* =========================================================================
 * Full End-to-End Embedded Inference Directly From Packed Binary Blob
 * ========================================================================= */

int zebra_infer_packed_one(
    const uint8_t *model_blob, size_t blob_len,
    const int32_t *raw_img, zebra_workspace_t *ws,
    zebra_result_t *res_out
) {
    if (!model_blob || !raw_img || !ws || !res_out || blob_len < ZEBRA_HEADER_SIZE) {
        return -1;
    }
    if (model_blob[0] != ZEBRA_MAGIC_0 || model_blob[1] != ZEBRA_MAGIC_1
        || model_blob[2] != ZEBRA_MAGIC_2 || model_blob[3] != ZEBRA_MAGIC_3) {
        return -2;
    }

    int img_h = (int)model_blob[4];
    int img_w = (int)model_blob[5];
    int canon_sz = (int)model_blob[6];
    int weight_bits = (int)model_blob[7];
    int n_cls = (int)model_blob[8];
    uint8_t flags = model_blob[9];
    int total_dim = (int)read_u16_le(model_blob + 10);
    uint64_t fwht_seed = read_u64_le(model_blob + 12);

    if (canon_sz < 4 || canon_sz > ZEBRA_MAX_S || n_cls < 2 || n_cls > ZEBRA_MAX_CLS) {
        return -3;
    }
    size_t row_b = packed_row_bytes(total_dim, weight_bits);
    size_t n_pairs = (size_t)((n_cls * (n_cls - 1)) >> 1);
    size_t s2_bytes = (flags & ZEBRA_FLAG_STAGE2) ? (n_pairs * 4u) : 0u;

    size_t off = ZEBRA_HEADER_SIZE;
    const uint8_t *classes = model_blob + off;
    off += (size_t)n_cls;
    const uint8_t *biases_p = model_blob + off;
    off += (size_t)n_cls * 4u;
    const uint8_t *calib_p = model_blob + off;
    off += ZEBRA_CALIB_SIZE;
    const uint8_t *protos_p = model_blob + off;
    off += (size_t)n_cls * 16u;
    const uint8_t *weights_p = model_blob + off;
    off += (size_t)n_cls * row_b;
    const uint8_t *stage2_p = model_blob + off;
    off += s2_bytes;

    if (off > blob_len) {
        return -4;
    }

    /* Parse calibration block */
    int16_t canon_lo[6], canon_hi[6];
    for (int k = 0; k < 6; ++k) {
        canon_lo[k] = read_i16_le(calib_p + (size_t)k * 2u);
        canon_hi[k] = read_i16_le(calib_p + 12u + (size_t)k * 2u);
    }
    int32_t tau_margin = read_i32_le(calib_p + 24u);
    int32_t tau_stage2 = read_i32_le(calib_p + 28u);
    int32_t tau_ood_score = read_i32_le(calib_p + 32u);
    int16_t tau_proto_min = read_i16_le(calib_p + 36u);
    int16_t tau_proto_diff = read_i16_le(calib_p + 38u);

    /* 1. Extract canonical glyph + base512 + brightness-invariant canonical stats */
    int16_t cstats[6];
    int32_t raw_oob = 0;
    zebra_extract_base512_ws(raw_img, img_h, img_w, canon_sz, flags, ws, cstats, &raw_oob);

    int32_t oob_canon = 0;
    for (int k = 0; k < 6; ++k) {
        int32_t lo = (int32_t)canon_lo[k];
        int32_t hi = (int32_t)canon_hi[k];
        int32_t span = hi - lo;
        if (span < 8) span = 8;
        if ((int32_t)cstats[k] < lo) {
            oob_canon += (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)(lo - (int32_t)cstats[k]), 4), (int64_t)span) + 1;
        } else if ((int32_t)cstats[k] > hi) {
            oob_canon += (int32_t)zebra_idiv_nonneg(shl_i64((int64_t)((int32_t)cstats[k] - hi), 4), (int64_t)span) + 1;
        }
    }

    /* 2. Streaming FWHT + direct packed weight accumulation (zero unpacked matrix!) */
    int32_t scores[ZEBRA_MAX_CLS];
    for (int c = 0; c < n_cls; ++c) {
        scores[c] = read_i32_le(biases_p + (size_t)c * 4u);
    }

    int lim0 = total_dim < ZEBRA_BASE_DIM ? total_dim : ZEBRA_BASE_DIM;
    for (int c = 0; c < n_cls; ++c) {
        scores[c] += dot_packed_block(weights_p + (size_t)c * row_b, weight_bits, 0, lim0, ws->base512);
    }

    if (total_dim > ZEBRA_BASE_DIM) {
        int32_t *cur_h = ws->u.fwht.cur_h;
        int32_t *prev_h = ws->u.fwht.prev_h;
        int16_t *blk = ws->u.fwht.blk;
        uint64_t st = fwht_seed;
        int pos = ZEBRA_BASE_DIM;
        int bidx = 0;
        while (pos < total_dim) {
            for (int k = 0; k < ZEBRA_BASE_DIM; k += 64) {
                uint64_t bits = sm64_next(&st);
                for (int b = 0; b < 64; ++b) {
                    int32_t v = (int32_t)ws->base512[k + b];
                    cur_h[k + b] = ((bits >> (unsigned)b) & 1ULL) ? -v : v;
                }
            }
            fwht_512_c(cur_h);
            int take = total_dim - pos;
            if (take > ZEBRA_BASE_DIM) take = ZEBRA_BASE_DIM;
            if ((bidx & 1) == 0) {
                for (int j = 0; j < take; ++j) {
                    int32_t hv = cur_h[j];
                    if (hv > 511) hv = 511;
                    blk[j] = (int16_t)(hv > 0 ? hv : 0);
                }
                memcpy(prev_h, cur_h, (size_t)ZEBRA_BASE_DIM * sizeof(int32_t));
            } else {
                for (int j = 0; j < take; ++j) {
                    int32_t pr = asr_i32(cur_h[j] * prev_h[j], 7);
                    if (pr > 511) pr = 511;
                    else if (pr < -511) pr = -511;
                    blk[j] = (int16_t)pr;
                }
            }
            for (int c = 0; c < n_cls; ++c) {
                scores[c] += dot_packed_block(weights_p + (size_t)c * row_b, weight_bits, pos, take, blk);
            }
            pos += take;
            bidx++;
        }
    }

    /* 3. Top-1 and Top-2 classes + margin */
    int best_ci = 0, sec_ci = 1;
    int32_t best_s = -2147483647, sec_s = -2147483647;
    for (int c = 0; c < n_cls; ++c) {
        if (scores[c] > best_s) {
            sec_s = best_s;
            sec_ci = best_ci;
            best_s = scores[c];
            best_ci = c;
        } else if (scores[c] > sec_s) {
            sec_s = scores[c];
            sec_ci = c;
        }
    }
    int32_t margin = best_s - sec_s;
    int final_ci = best_ci;
    int stage2_used = 0;
    int32_t s2_f0 = 0, s2_f1 = 0, s2_f2 = 0;

    /* 4. Optional Stage-2 180-Byte Pairwise Ambiguity Resolver on low-margin glyphs */
    if ((flags & ZEBRA_FLAG_STAGE2) && margin < tau_stage2) {
        int a = best_ci < sec_ci ? best_ci : sec_ci;
        int b = best_ci < sec_ci ? sec_ci : best_ci;
        /* Pair index in upper-triangular lex order: a*(2*n_cls - 1 - a)/2 + (b - a - 1) */
        int pair_idx = ((a * (2 * n_cls - 1 - a)) >> 1) + (b - a - 1);
        int8_t w0 = (int8_t)stage2_p[pair_idx * 4 + 0];
        int8_t w1 = (int8_t)stage2_p[pair_idx * 4 + 1];
        int8_t w2 = (int8_t)stage2_p[pair_idx * 4 + 2];
        int8_t b0 = (int8_t)stage2_p[pair_idx * 4 + 3];
        if (w0 != 0 || w1 != 0 || w2 != 0 || b0 != 0) {
            zebra_stage2_feats_t sf;
            zebra_extract_stage2_feats_ws(canon_sz, ws, &sf);
            s2_f0 = sf.f0_gap;
            s2_f1 = sf.f1_ep;
            s2_f2 = sf.f2_uf;
            /* Scale-invariant signed Stage-1 margin in [-128..+128] (invariant to 48k vs 60k scale!) */
            int32_t m_ab = scores[a] - scores[b];
            int32_t m_den = tau_stage2 > 16 ? tau_stage2 : 16;
            int32_t m_ab_norm = (int32_t)zebra_idiv_signed(shl_i64((int64_t)m_ab, 7), (int64_t)m_den);
            int32_t s2_delta = asr_i32((int32_t)w0 * s2_f0 + (int32_t)w1 * s2_f1
                                     + (int32_t)w2 * s2_f2, 5) + (int32_t)b0;
            int32_t comb = m_ab_norm + s2_delta;
            final_ci = (comb >= 0) ? a : b;
            stage2_used = 1;
        }
    }

    /* 5. Predicted-class k-WTA prototype agreement vs strongest competing prototype */
    uint64_t qlo = 0ULL, qhi = 0ULL;
    zebra_base512_to_kwta128(ws->base512, &qlo, &qhi);
    int32_t proto_pred = 0;
    int32_t proto_comp = 0;
    for (int c = 0; c < n_cls; ++c) {
        uint64_t plo = read_u64_le(protos_p + (size_t)c * 16u);
        uint64_t phi = read_u64_le(protos_p + (size_t)c * 16u + 8u);
        int32_t ov = (int32_t)(popcnt64(qlo & plo) + popcnt64(qhi & phi));
        if (c == final_ci) {
            proto_pred = ov;
        } else if (ov > proto_comp) {
            proto_comp = ov;
        }
    }
    int32_t proto_diff = proto_pred - proto_comp;

    /* Composite pure-integer OOD confidence score (higher = more ID) */
    int32_t ood_score = best_s
                      + margin
                      + (proto_pred * 1024)
                      + (proto_diff * 1536)
                      - (oob_canon * 8192)
                      - (raw_oob ? 1000000 : 0);

    uint32_t rej = ZEBRA_REJ_NONE;
    if (raw_oob) rej |= ZEBRA_REJ_RAW_RANGE;
    if (oob_canon > 6) rej |= ZEBRA_REJ_CANON_ENV;
    if (margin < tau_margin) rej |= ZEBRA_REJ_MARGIN;
    if (proto_pred < (int32_t)tau_proto_min) rej |= ZEBRA_REJ_PROTO_MIN;
    if (proto_diff < (int32_t)tau_proto_diff) rej |= ZEBRA_REJ_PROTO_DIFF;
    if (ood_score < tau_ood_score) rej |= ZEBRA_REJ_OOD_SCORE;

    res_out->pred = (int32_t)classes[final_ci];
    res_out->stage1_pred = (int32_t)classes[best_ci];
    res_out->runner_up = (int32_t)classes[sec_ci];
    res_out->top1_score = best_s;
    res_out->top2_score = sec_s;
    res_out->margin = margin;
    res_out->proto_pred = proto_pred;
    res_out->proto_comp = proto_comp;
    res_out->oob_canon = oob_canon;
    res_out->ood_score = ood_score;
    res_out->abstain = (rej != ZEBRA_REJ_NONE) ? 1 : 0;
    res_out->stage2_used = stage2_used;
    res_out->reject_reason = rej;
    res_out->s2_f0 = s2_f0;
    res_out->s2_f1 = s2_f1;
    res_out->s2_f2 = s2_f2;
    return 0;
}

int zebra_infer_packed_batch_1c(
    const uint8_t *model_blob, size_t blob_len,
    int n_imgs, const int32_t *raw_imgs,
    zebra_result_t *res_out
) {
    if (!model_blob || blob_len < ZEBRA_HEADER_SIZE) {
        return -1;
    }
    int img_h = (int)model_blob[4];
    int img_w = (int)model_blob[5];
    size_t stride = (size_t)(img_h * img_w);
    zebra_workspace_t ws;
    for (int i = 0; i < n_imgs; ++i) {
        int rc = zebra_infer_packed_one(model_blob, blob_len, raw_imgs + (size_t)i * stride, &ws, res_out + i);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}
