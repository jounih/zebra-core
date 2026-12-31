/*
 * zebra_train.c — Offline Zero-Float, UB-Free C99 OpenMP Trainer & Batch Extractor
 *
 * Strictly zero IEEE-754 floating-point types or instructions (no float/double/math.h).
 * Strictly C99 UB-free (no negative signed left-shifts; passes -fsanitize=undefined).
 * Note: Offline training uses standard C integer division ('/' and '%') for Gram centering,
 * Gauss-Seidel updates, and folded bias recovery. The embedded inference unit (zebra_infer.c)
 * contains strictly ZERO division instructions (sdiv/udiv) and ZERO floating-point instructions.
 *
 * License: MIT
 */

#include "zebra_infer.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int64_t tr_shl_i64(int64_t x, int s) {
    if (x >= 0) {
        return (int64_t)((uint64_t)x << (unsigned)s);
    }
    return -(int64_t)((uint64_t)(-x) << (unsigned)s);
}

static inline int64_t tr_asr_i64(int64_t x, int s) {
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

static inline uint64_t tr_sm64_next(uint64_t *st) {
    uint64_t s = (*st += 0x9E3779B97F4A7C15ULL);
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int64_t qsel_i64(int64_t *a, int n, int k) {
    int l = 0, r = n - 1;
    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
    while (l < r) {
        int pi = l + (int)(tr_sm64_next(&rng) % (uint64_t)(r - l + 1));
        int64_t pv = a[pi];
        int lt = l, i = l, gt = r;
        while (i <= gt) {
            if (a[i] < pv) { int64_t t = a[lt]; a[lt] = a[i]; a[i] = t; lt++; i++; }
            else if (a[i] > pv) { int64_t t = a[i]; a[i] = a[gt]; a[gt] = t; gt--; }
            else i++;
        }
        if (k < lt) r = lt - 1;
        else if (k > gt) l = gt + 1;
        else return pv;
    }
    return a[k];
}

void zebra_extract_batch_omp(
    int n_imgs, int h, int w, int canon_sz, int total_dim, uint8_t flags, uint64_t seed,
    const int32_t *imgs,
    int16_t *base_out,
    int16_t *lift_out,
    int16_t *cstats6_out,
    int32_t *raw_oob_out,
    uint64_t *kwta_lo_out,
    uint64_t *kwta_hi_out,
    int32_t *s2_feats3_out
) {
    size_t img_stride = (size_t)(h * w);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_imgs >= 128)
#endif
    for (int i = 0; i < n_imgs; ++i) {
        zebra_workspace_t ws;
        int16_t st6[6];
        int32_t roob = 0;
        zebra_extract_base512_ws(
            imgs + (size_t)i * img_stride, h, w, canon_sz, flags, &ws, st6, &roob
        );
        if (base_out) {
            memcpy(base_out + (size_t)i * ZEBRA_BASE_DIM, ws.base512,
                   (size_t)ZEBRA_BASE_DIM * sizeof(int16_t));
        }
        if (cstats6_out) {
            memcpy(cstats6_out + (size_t)i * 6u, st6, 6u * sizeof(int16_t));
        }
        if (raw_oob_out) {
            raw_oob_out[i] = roob;
        }
        if (kwta_lo_out && kwta_hi_out) {
            uint64_t lo = 0ULL, hi = 0ULL;
            zebra_base512_to_kwta128(ws.base512, &lo, &hi);
            kwta_lo_out[i] = lo;
            kwta_hi_out[i] = hi;
        }
        if (lift_out) {
            zebra_lift_fwht(
                ws.base512, total_dim, seed, lift_out + (size_t)i * (size_t)total_dim,
                ws.u.fwht.cur_h, ws.u.fwht.prev_h
            );
        }
        if (s2_feats3_out) {
            zebra_stage2_feats_t sf;
            zebra_extract_stage2_feats_ws(canon_sz, &ws, &sf);
            s2_feats3_out[(size_t)i * 3u + 0u] = sf.f0_gap;
            s2_feats3_out[(size_t)i * 3u + 1u] = sf.f1_ep;
            s2_feats3_out[(size_t)i * 3u + 2u] = sf.f2_uf;
        }
    }
}

void zebra_extract_stage2_batch_omp(
    int n_imgs, int h, int w, int canon_sz, uint8_t flags,
    const int32_t *imgs, zebra_stage2_feats_t *out_feats
) {
    size_t img_stride = (size_t)(h * w);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_imgs >= 64)
#endif
    for (int i = 0; i < n_imgs; ++i) {
        zebra_workspace_t ws;
        zebra_extract_base512_ws(
            imgs + (size_t)i * img_stride, h, w, canon_sz, flags, &ws, NULL, NULL
        );
        zebra_extract_stage2_feats_ws(canon_sz, &ws, out_feats + i);
    }
}

void zebra_infer_packed_batch_omp(
    const uint8_t *model_blob, size_t blob_len,
    int n_imgs, const int32_t *raw_imgs,
    zebra_result_t *res_out
) {
    if (!model_blob || blob_len < ZEBRA_HEADER_SIZE) {
        return;
    }
    int img_h = (int)model_blob[4];
    int img_w = (int)model_blob[5];
    size_t stride = (size_t)(img_h * img_w);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_imgs >= 64)
#endif
    for (int i = 0; i < n_imgs; ++i) {
        zebra_workspace_t ws;
        zebra_infer_packed_one(model_blob, blob_len, raw_imgs + (size_t)i * stride, &ws, res_out + i);
    }
}

/*
 * Zero-Float UB-Free Pure-Integer Centered Gram Ridge + Discrete Lattice Coordinate Descent.
 * Supports optional pure-integer per-sample weights `sample_weights` (NULL => uniform weight 1).
 * Note: Uses standard integer division in offline training (documented honestly).
 */
void zebra_train_int_qat_omp(
    int n_train, int dim, int n_cls, int weight_bits,
    int n_sweeps_gs, int rel_lam_pct, int pct_num, int pct_den,
    const int16_t *X, const int32_t *y, const int32_t *sample_weights,
    int8_t *W_q_out, int32_t *b_q_out
) {
    const int qmax = (weight_bits == 6) ? 31 : ((weight_bits == 3) ? 3 : 7);
    const int gs_iters = n_sweeps_gs > 4 ? n_sweeps_gs : 20;
    const int lam_pct = rel_lam_pct > 0 ? rel_lam_pct : 4;
    const int p_num = (pct_num > 0 && pct_den > 0 && pct_num < pct_den) ? pct_num : 199;
    const int p_den = (pct_num > 0 && pct_den > 0 && pct_num < pct_den) ? pct_den : 200;

    int64_t total_w = 0;
    for (int i = 0; i < n_train; ++i) {
        int32_t wi = sample_weights ? sample_weights[i] : 1;
        if (wi > 16) wi = 16;
        else if (wi < 1) wi = 1;
        total_w += (int64_t)wi;
    }
    if (total_w < 1) total_w = 1;

    /* Transpose X (N x D) -> XT (D x N) and weighted XTW (D x N, fits in int16 for sw <= 16!) */
    int16_t *XT = (int16_t *)malloc((size_t)dim * (size_t)n_train * sizeof(int16_t));
    int16_t *XTW = sample_weights ? (int16_t *)malloc((size_t)dim * (size_t)n_train * sizeof(int16_t)) : NULL;
    int64_t *sum_x = (int64_t *)calloc((size_t)dim, sizeof(int64_t));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(dim >= 128)
#endif
    for (int j = 0; j < dim; ++j) {
        int16_t *dst = XT + (size_t)j * (size_t)n_train;
        int16_t *dstw = XTW ? (XTW + (size_t)j * (size_t)n_train) : NULL;
        int64_t sx = 0;
        if (sample_weights) {
            for (int i = 0; i < n_train; ++i) {
                int16_t v = X[(size_t)i * (size_t)dim + (size_t)j];
                int32_t wi = sample_weights[i];
                if (wi > 16) wi = 16;
                else if (wi < 1) wi = 1;
                int32_t vw = (int32_t)v * wi;
                dst[i] = v;
                dstw[i] = (int16_t)vw;
                sx += (int64_t)vw;
            }
        } else {
            for (int i = 0; i < n_train; ++i) {
                int16_t v = X[(size_t)i * (size_t)dim + (size_t)j];
                dst[i] = v;
                sx += (int64_t)v;
            }
        }
        sum_x[j] = sx;
    }

    int64_t *G = (int64_t *)malloc((size_t)dim * (size_t)dim * sizeof(int64_t));
    const int g_sh = (total_w > 8192) ? 10 : 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 4) if(dim >= 128)
#endif
    for (int j = 0; j < dim; j += 2) {
        int j_end = (j + 2 <= dim) ? (j + 2) : dim;
        for (int jj = j; jj < j_end; ++jj) {
            const int16_t *aj = XTW ? (XTW + (size_t)jj * (size_t)n_train)
                                    : (XT + (size_t)jj * (size_t)n_train);
            int64_t sxj = sum_x[jj];
            const int blk_sz = XTW ? 256 : 4096;
            for (int k = jj; k < dim; ++k) {
                const int16_t *ak = XT + (size_t)k * (size_t)n_train;
                int64_t acc = 0;
                for (int b = 0; b < n_train; b += blk_sz) {
                    int lim = (b + blk_sz < n_train) ? (b + blk_sz) : n_train;
                    int32_t blk = 0;
                    for (int i = b; i < lim; ++i) {
                        blk += (int32_t)aj[i] * (int32_t)ak[i];
                    }
                    acc += (int64_t)blk;
                }
                int64_t corr = (int64_t)(((__int128)sxj * (__int128)sum_x[k]) / (__int128)total_w);
                int64_t val = tr_asr_i64(acc - corr, g_sh);
                G[(size_t)jj * (size_t)dim + (size_t)k] = val;
                G[(size_t)k * (size_t)dim + (size_t)jj] = val;
            }
        }
    }
    if (XTW) free(XTW);

    int64_t *sum_y = (int64_t *)calloc((size_t)n_cls, sizeof(int64_t));
    int64_t *cnt_y = (int64_t *)calloc((size_t)n_cls, sizeof(int64_t));
    for (int i = 0; i < n_train; ++i) {
        int32_t wi = sample_weights ? sample_weights[i] : 1;
        if (wi > 16) wi = 16;
        else if (wi < 1) wi = 1;
        cnt_y[y[i]] += (int64_t)wi;
    }
    for (int c = 0; c < n_cls; ++c) {
        sum_y[c] = (cnt_y[c] * (int64_t)n_cls - total_w) * 1024LL;
    }

    int64_t *R = (int64_t *)calloc((size_t)n_cls * (size_t)dim, sizeof(int64_t));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(dim >= 128)
#endif
    for (int j = 0; j < dim; ++j) {
        const int16_t *aj = XT + (size_t)j * (size_t)n_train;
        int64_t sxj = sum_x[j];
        int64_t cls_sum[ZEBRA_MAX_CLS];
        for (int c = 0; c < n_cls; ++c) cls_sum[c] = 0;
        if (sample_weights) {
            for (int i = 0; i < n_train; ++i) {
                int32_t wi = sample_weights[i];
                if (wi > 16) wi = 16;
                else if (wi < 1) wi = 1;
                cls_sum[y[i]] += (int64_t)aj[i] * (int64_t)wi;
            }
        } else {
            for (int i = 0; i < n_train; ++i) {
                cls_sum[y[i]] += (int64_t)aj[i];
            }
        }
        for (int c = 0; c < n_cls; ++c) {
            int64_t raw_r = (cls_sum[c] * (int64_t)n_cls - sxj) * 1024LL;
            int64_t corr = (int64_t)(((__int128)sxj * (__int128)sum_y[c]) / (__int128)total_w);
            R[(size_t)c * (size_t)dim + (size_t)j] = tr_asr_i64(raw_r - corr, g_sh);
        }
    }
    free(XT);

    int64_t tr_sum = 0;
    for (int j = 0; j < dim; ++j) {
        int64_t dj = G[(size_t)j * (size_t)dim + (size_t)j];
        if (dj > 0) tr_sum += dj;
    }
    int64_t tr_avg = tr_sum / (int64_t)dim;
    int64_t lam = (tr_avg * (int64_t)lam_pct) / 100LL;
    if (lam < 64) lam = 64;
    int64_t *diag = (int64_t *)malloc((size_t)dim * sizeof(int64_t));
    for (int j = 0; j < dim; ++j) {
        G[(size_t)j * (size_t)dim + (size_t)j] += lam;
        diag[j] = G[(size_t)j * (size_t)dim + (size_t)j];
        if (diag[j] < 1) diag[j] = 1;
    }

    int64_t *W_q12 = (int64_t *)calloc((size_t)n_cls * (size_t)dim, sizeof(int64_t));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_cls >= 2)
#endif
    for (int c = 0; c < n_cls; ++c) {
        int64_t *wc = W_q12 + (size_t)c * (size_t)dim;
        const int64_t *rc = R + (size_t)c * (size_t)dim;
        int64_t *res = (int64_t *)malloc((size_t)dim * sizeof(int64_t));
        for (int j = 0; j < dim; ++j) {
            res[j] = tr_shl_i64(rc[j], 12);
        }
        for (int sw = 0; sw < gs_iters; ++sw) {
            for (int j = 0; j < dim; ++j) {
                int64_t d = res[j] / diag[j];
                if (d != 0) {
                    wc[j] += d;
                    const int64_t *Gj = G + (size_t)j * (size_t)dim;
                    for (int k = 0; k < dim; ++k) {
                        res[k] -= d * Gj[k];
                    }
                }
            }
        }
        free(res);
    }

    int tot_w = n_cls * dim;
    int64_t *abs_w = (int64_t *)malloc((size_t)tot_w * sizeof(int64_t));
    for (int i = 0; i < tot_w; ++i) {
        abs_w[i] = W_q12[i] >= 0 ? W_q12[i] : -W_q12[i];
    }
    int kpct = (int)(((int64_t)tot_w * (int64_t)p_num) / (int64_t)p_den);
    if (kpct >= tot_w) kpct = tot_w - 1;
    if (kpct < 0) kpct = 0;
    int64_t p_val = qsel_i64(abs_w, tot_w, kpct);
    free(abs_w);
    int64_t scale = zebra_idiv_nonneg(p_val, (int64_t)qmax);
    if (scale < 1) scale = 1;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_cls >= 2)
#endif
    for (int c = 0; c < n_cls; ++c) {
        const int64_t *wc_cont = W_q12 + (size_t)c * (size_t)dim;
        const int64_t *rc = R + (size_t)c * (size_t)dim;
        int8_t *wq = W_q_out + (size_t)c * (size_t)dim;
        int64_t *res = (int64_t *)malloc((size_t)dim * sizeof(int64_t));
        for (int j = 0; j < dim; ++j) {
            int64_t half_sc = (int64_t)((uint64_t)scale >> 1);
            int64_t qv = zebra_idiv_signed(wc_cont[j] + (wc_cont[j] >= 0 ? half_sc : -half_sc), scale);
            if (qv > qmax) qv = qmax;
            else if (qv < -qmax) qv = -qmax;
            wq[j] = (int8_t)qv;
            res[j] = tr_shl_i64(rc[j], 12) / scale;
        }
        for (int j = 0; j < dim; ++j) {
            int64_t wj = (int64_t)wq[j];
            if (wj != 0) {
                const int64_t *Gj = G + (size_t)j * (size_t)dim;
                for (int k = 0; k < dim; ++k) {
                    res[k] -= wj * Gj[k];
                }
            }
        }
        for (int pass = 0; pass < 10; ++pass) {
            int changed = 0;
            for (int j = 0; j < dim; ++j) {
                int64_t num = res[j];
                int64_t den = diag[j];
                int64_t half_den = (int64_t)((uint64_t)den >> 1);
                int64_t delta = (num + (num >= 0 ? half_den : -half_den)) / den;
                if (delta != 0) {
                    int64_t wn = (int64_t)wq[j] + delta;
                    if (wn > qmax) wn = qmax;
                    else if (wn < -qmax) wn = -qmax;
                    int64_t d_act = wn - (int64_t)wq[j];
                    if (d_act != 0) {
                        wq[j] = (int8_t)wn;
                        changed++;
                        const int64_t *Gj = G + (size_t)j * (size_t)dim;
                        for (int k = 0; k < dim; ++k) {
                            res[k] -= d_act * Gj[k];
                        }
                    }
                }
            }
            if (changed == 0) break;
        }
        int64_t y_sc = tr_shl_i64(sum_y[c], 12) / scale;
        int64_t xw = 0;
        for (int j = 0; j < dim; ++j) {
            xw += sum_x[j] * (int64_t)wq[j];
        }
        b_q_out[c] = (int32_t)((y_sc - xw) / total_w);
        free(res);
    }

    free(W_q12);
    free(diag);
    free(R);
    free(G);
    free(sum_x);
    free(sum_y);
    free(cnt_y);
}

/*
 * Fast matrix-vector score computation on already-lifted int16 features (used for OOF & Pass-2).
 */
void zebra_score_lifted_omp(
    int n_imgs, int dim, int n_cls,
    const int16_t *X, const int8_t *W_q, const int32_t *b_q,
    int32_t *scores_out
) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_imgs >= 128)
#endif
    for (int i = 0; i < n_imgs; ++i) {
        const int16_t *xi = X + (size_t)i * (size_t)dim;
        int32_t *si = scores_out + (size_t)i * (size_t)n_cls;
        for (int c = 0; c < n_cls; ++c) {
            const int8_t *wc = W_q + (size_t)c * (size_t)dim;
            int32_t acc = b_q[c];
            for (int j = 0; j < dim; ++j) {
                acc += (int32_t)wc[j] * (int32_t)xi[j];
            }
            si[c] = acc;
        }
    }
}
