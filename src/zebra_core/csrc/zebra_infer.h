/*
 * zebra_infer.h — Standalone Embedded C99 Zero-Float, Division-Free Zebra-Core Engine
 *
 * Properties:
 *   - Strict ANSI C99, zero undefined behavior (-Wall -Wextra -Werror -fsanitize=undefined)
 *   - Zero IEEE-754 floating-point types or instructions
 *   - Zero hardware division instructions (sdiv/udiv/div/idiv) in the inference unit
 *   - Zero dynamic allocation (malloc/free) during inference
 *   - Fixed working SRAM workspace (< 12 KiB total including stack)
 *   - Direct streaming FWHT + packed int3/int4/int6 accumulation (zero unpacked weight buffer)
 *   - Canonicalized brightness-invariant OOD gate + predicted-vs-competitor k-WTA prototype check
 *   - Optional 180-byte Stage-2 pairwise ambiguity resolver (gap-closing, endpoint continuation,
 *     bucket-ordered union-find persistence)
 *
 * License: MIT
 */

#ifndef ZEBRA_INFER_H
#define ZEBRA_INFER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZEBRA_MAGIC_0 'Z'
#define ZEBRA_MAGIC_1 'B'
#define ZEBRA_MAGIC_2 'C'
#define ZEBRA_MAGIC_3 '1'

#define ZEBRA_MAX_S       28
#define ZEBRA_MAX_SS      (ZEBRA_MAX_S * ZEBRA_MAX_S) /* 784 */
#define ZEBRA_BASE_DIM    512
#define ZEBRA_MAX_CLS     16
#define ZEBRA_HEADER_SIZE 20
#define ZEBRA_CALIB_SIZE  44

/* Geometry family bitmask stored in header flags bits [0..4] */
#define ZEBRA_FAM_INTENSITY 0x01u
#define ZEBRA_FAM_SDF       0x02u
#define ZEBRA_FAM_HOLE      0x04u
#define ZEBRA_FAM_CAVITIES  0x08u
#define ZEBRA_FAM_HESSIAN   0x10u
#define ZEBRA_FAM_ALL       0x1Fu

/* Additional header flag bits */
#define ZEBRA_FLAG_STAGE2     0x20u
#define ZEBRA_FLAG_PIXELS512  0x40u

/* Rejection reason bitmask */
#define ZEBRA_REJ_NONE        0u
#define ZEBRA_REJ_RAW_RANGE   0x01u
#define ZEBRA_REJ_CANON_ENV   0x02u
#define ZEBRA_REJ_MARGIN      0x04u
#define ZEBRA_REJ_PROTO_MIN   0x08u
#define ZEBRA_REJ_PROTO_DIFF  0x10u
#define ZEBRA_REJ_OOD_SCORE   0x20u

/* Fixed working SRAM workspace (< 12 KiB). Zero heap allocations! */
typedef struct {
    uint8_t img[ZEBRA_MAX_SS];            /* 784 B: canonicalized 0..255 glyph */
    int16_t base512[ZEBRA_BASE_DIM];      /* 1024 B: normalized base512 descriptor */
    union {
        struct {
            int32_t feat[ZEBRA_BASE_DIM]; /* 2048 B: feature accumulators */
            union {
                struct {
                    int16_t buf_a[ZEBRA_MAX_SS]; /* 1568 B: d_bg2 / hole / tmp_s */
                    int16_t buf_b[ZEBRA_MAX_SS]; /* 1568 B: d_fg2 / nxt / stk */
                    int16_t buf_c[ZEBRA_MAX_SS]; /* 1568 B: fh_tmp / b_val */
                    uint8_t u8_a[ZEBRA_MAX_SS];  /* 784 B: fg/bg / sm / vis */
                    int16_t head[257];           /* 514 B: Dial buckets */
                } edt_dial; /* 6002 B */
                struct {
                    uint8_t m_n[ZEBRA_MAX_SS];   /* 784 B */
                    uint8_t m_w[ZEBRA_MAX_SS];   /* 784 B */
                    uint8_t m_nw[ZEBRA_MAX_SS];  /* 784 B */
                    uint8_t m_ne[ZEBRA_MAX_SS];  /* 784 B */
                    uint8_t sm[ZEBRA_MAX_SS];    /* 784 B */
                    int16_t tmp_s[ZEBRA_MAX_SS]; /* 1568 B */
                } rays_hess; /* 5488 B */
            } sub;
        } geom; /* 2048 + 6002 = 8050 B */
        struct {
            int32_t cur_h[ZEBRA_BASE_DIM];  /* 2048 B */
            int32_t prev_h[ZEBRA_BASE_DIM]; /* 2048 B */
            int16_t blk[ZEBRA_BASE_DIM];    /* 1024 B */
        } fwht; /* 5120 B */
        struct {
            union {
                struct {
                    int16_t d_fg2[ZEBRA_MAX_SS]; /* 1568 B */
                    int16_t d_tmp[ZEBRA_MAX_SS]; /* 1568 B */
                    int16_t d_out[ZEBRA_MAX_SS]; /* 1568 B */
                    uint8_t mask_a[ZEBRA_MAX_SS];/* 784 B */
                    uint8_t mask_b[ZEBRA_MAX_SS];/* 784 B */
                    int16_t stk[ZEBRA_MAX_SS];   /* 1568 B */
                } morph; /* 7840 B */
                struct {
                    int16_t parent[ZEBRA_MAX_SS + 1]; /* 1570 B */
                    int16_t birth[ZEBRA_MAX_SS + 1];  /* 1570 B */
                    int16_t area[ZEBRA_MAX_SS + 1];   /* 1570 B */
                    int16_t ysum[ZEBRA_MAX_SS + 1];   /* 1570 B */
                    int16_t nxt[ZEBRA_MAX_SS];        /* 1568 B */
                    int16_t head[256];                /* 512 B */
                } uf; /* 8360 B */
            } st;
        } stage2; /* 8360 B */
    } u;
} zebra_workspace_t;

typedef struct {
    int32_t pred;
    int32_t stage1_pred;
    int32_t runner_up;
    int32_t top1_score;
    int32_t top2_score;
    int32_t margin;
    int32_t proto_pred;
    int32_t proto_comp;
    int32_t oob_canon;
    int32_t ood_score;
    int32_t abstain;
    int32_t stage2_used;
    uint32_t reject_reason;
    int32_t s2_f0;
    int32_t s2_f1;
    int32_t s2_f2;
} zebra_result_t;

typedef struct {
    int32_t f0_gap;
    int32_t f1_ep;
    int32_t f2_uf;
    /* Diagnostic sub-components (all pure integer) */
    int32_t r_top;
    int32_t r_bot;
    int32_t new_loop_area;
    int32_t ep_best_top;
    int32_t ep_best_bot;
    int32_t ep_count;
    int32_t uf_p1;
    int32_t uf_p2;
    int32_t uf_y1_q4;
    int32_t uf_y2_q4;
} zebra_stage2_feats_t;

size_t zebra_workspace_size_bytes(void);

/* Exact deterministic integer primitives (exported for verification & Python parity) */
int64_t zebra_isqrt_i64(int64_t n);
int64_t zebra_idiv_nonneg(int64_t num, int64_t den);
int64_t zebra_idiv_signed(int64_t num, int64_t den);

void zebra_fh_edt_2d(
    const uint8_t *seed_mask, int16_t *out, int16_t *tmp_buf, int h, int w
);

void zebra_dial_hole_2d(
    const uint8_t *img, uint8_t *hole_out,
    int16_t *b_val, int16_t *nxt, int16_t *head, int h, int w
);

/* Extract canonicalized glyph + base512 + 6 brightness-invariant canonical stats */
void zebra_extract_base512_ws(
    const int32_t *raw_img, int h, int w, int canon_sz, uint8_t flags,
    zebra_workspace_t *ws, int16_t *canon_stats6_out, int32_t *raw_range_oob_out
);

/* Extract Stage-2 geometric difference features on ws->img (canonicalized 28x28) */
void zebra_extract_stage2_feats_ws(
    int canon_sz, zebra_workspace_t *ws, zebra_stage2_feats_t *out
);

/* Compute 128-bit k=32 k-WTA fingerprint from base512 */
void zebra_base512_to_kwta128(const int16_t *base512, uint64_t *lo64, uint64_t *hi64);

/* Streaming FWHT lift (used by offline trainer / feature inspection) */
void zebra_lift_fwht(
    const int16_t *base512, int total_dim, uint64_t seed, int16_t *out,
    int32_t *cur_h, int32_t *prev_h
);

/* Full embedded inference directly from packed binary model blob (0 floats, 0 sdiv/udiv, < 12 KiB SRAM) */
int zebra_infer_packed_one(
    const uint8_t *model_blob, size_t blob_len,
    const int32_t *raw_img, zebra_workspace_t *ws,
    zebra_result_t *res_out
);

/* Batch single-core embedded inference directly from packed binary model blob */
int zebra_infer_packed_batch_1c(
    const uint8_t *model_blob, size_t blob_len,
    int n_imgs, const int32_t *raw_imgs,
    zebra_result_t *res_out
);

#ifdef __cplusplus
}
#endif

#endif /* ZEBRA_INFER_H */
