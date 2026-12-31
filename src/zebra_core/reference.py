"""Pure-Python stdlib zero-float, zero-division bit-exact reference for Zebra-Core.

Every function in this module uses strictly Python integers and bit-operations:
  - 0 floating-point literals or float() calls
  - 0 `/` true division or `//` floor division operators
  - 0 NumPy / PyTorch / math imports
Bit-exact parity with `csrc/zebra_infer.c` is verified by `tests/test_zebra_core.py`.
"""

from __future__ import annotations

import base64
import json
import struct
from typing import Dict, List, Optional, Sequence, Tuple

ZEBRA_MAGIC = b"ZBC1"
ZEBRA_BASE_DIM = 512

ZEBRA_FAM_INTENSITY = 0x01
ZEBRA_FAM_SDF = 0x02
ZEBRA_FAM_HOLE = 0x04
ZEBRA_FAM_CAVITIES = 0x08
ZEBRA_FAM_HESSIAN = 0x10
ZEBRA_FAM_ALL = 0x1F

ZEBRA_FLAG_STAGE2 = 0x20
ZEBRA_FLAG_PIXELS512 = 0x40

ZEBRA_REJ_NONE = 0
ZEBRA_REJ_RAW_RANGE = 0x01
ZEBRA_REJ_CANON_ENV = 0x02
ZEBRA_REJ_MARGIN = 0x04
ZEBRA_REJ_PROTO_MIN = 0x08
ZEBRA_REJ_PROTO_DIFF = 0x10
ZEBRA_REJ_OOD_SCORE = 0x20


def isqrt_int(n: int) -> int:
    """Exact bit-shift integer square root (zero floats, zero divisions)."""
    if n <= 0:
        return 0
    x = n
    res = 0
    bit = 1 << ((x.bit_length() - 1) & ~1)
    while bit != 0:
        t = res + bit
        if x >= t:
            x -= t
            res = (res >> 1) + bit
        else:
            res >>= 1
        bit >>= 2
    return res


def int_div_nonneg(num: int, den: int) -> int:
    """Exact bit-shift non-negative integer quotient (zero `/` or `//`)."""
    if den <= 0 or num <= 0 or num < den:
        return 0
    q = 0
    r = num
    shift = num.bit_length() - den.bit_length()
    d = den << shift
    while shift >= 0:
        if r >= d:
            r -= d
            q |= 1 << shift
        d >>= 1
        shift -= 1
    return q


def int_div_signed(num: int, den: int) -> int:
    """Exact truncating signed integer division via bit-shifts."""
    if den == 0:
        return 0
    neg = 0
    if num < 0:
        num = -num
        neg ^= 1
    if den < 0:
        den = -den
        neg ^= 1
    q = int_div_nonneg(num, den)
    return -q if neg else q


def _splitmix64_step(state: int) -> Tuple[int, int]:
    mask = 0xFFFFFFFFFFFFFFFF
    s = (state + 0x9E3779B97F4A7C15) & mask
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z = (z ^ (z >> 31)) & mask
    return s, z


def fh_edt_1d_int(f: Sequence[int], n: int) -> List[int]:
    """Division-free cross-multiplied Felzenszwalb-Huttenlocher 1D squared EDT."""
    inf_r = 1 << 40
    v = [0] * n
    z_num = [0] * (n + 1)
    z_den = [1] * (n + 1)
    k = 0
    v[0] = 0
    z_num[0] = -inf_r
    z_den[0] = 1
    z_num[1] = inf_r
    z_den[1] = 1

    for q in range(1, n):
        fq_qq = f[q] + q * q
        while True:
            vk = v[k]
            num = fq_qq - (f[vk] + vk * vk)
            den = (q - vk) << 1
            if k > 0 and num * z_den[k] <= z_num[k] * den:
                k -= 1
            else:
                k += 1
                v[k] = q
                z_num[k] = num
                z_den[k] = den
                z_num[k + 1] = inf_r
                z_den[k + 1] = 1
                break

    out = [0] * n
    k = 0
    for q in range(n):
        while z_num[k + 1] < q * z_den[k + 1]:
            k += 1
        dx = q - v[k]
        d2 = f[v[k]] + dx * dx
        if d2 > 16384:
            d2 = 16384
        out[q] = d2
    return out


def fh_edt_2d_int(seed_mask: Sequence[int], h: int, w: int) -> List[int]:
    """2D exact division-free FH squared EDT on an HxW grid."""
    inf_d = 4096
    tmp = [0] * (h * w)
    col_in = [0] * h
    for c in range(w):
        for r in range(h):
            col_in[r] = 0 if seed_mask[r * w + c] else inf_d
        col_out = fh_edt_1d_int(col_in, h)
        for r in range(h):
            tmp[r * w + c] = col_out[r]
    out = [0] * (h * w)
    for r in range(h):
        base = r * w
        row_out = fh_edt_1d_int(tmp[base : base + w], w)
        for c in range(w):
            out[base + c] = row_out[c]
    return out


def dial_minimax_hole_field_int(img: Sequence[int], h: int, w: int) -> Tuple[List[int], List[int]]:
    """O(HW) 257-bucket Dial minimax escape field B and depression depth H = B - I."""
    hw = h * w
    b_val = [256] * hw
    head = [-1] * 257
    nxt = [-1] * hw
    row_of = [0] * hw
    col_of = [0] * hw

    for r in range(h):
        rb = r * w
        for c in range(w):
            idx = rb + c
            row_of[idx] = r
            col_of[idx] = c
            if r == 0 or r == h - 1 or c == 0 or c == w - 1:
                v = img[idx]
                if v < 0:
                    v = 0
                elif v > 255:
                    v = 255
                b_val[idx] = v
                nxt[idx] = head[v]
                head[v] = idx

    for lvl in range(256):
        while head[lvl] != -1:
            p = head[lvl]
            head[lvl] = nxt[p]
            if b_val[p] < lvl:
                continue
            r = row_of[p]
            c = col_of[p]
            if r > 0:
                q = p - w
                cand = img[q] if img[q] > lvl else lvl
                if cand < b_val[q]:
                    b_val[q] = cand
                    nxt[q] = head[cand]
                    head[cand] = q
            if r + 1 < h:
                q = p + w
                cand = img[q] if img[q] > lvl else lvl
                if cand < b_val[q]:
                    b_val[q] = cand
                    nxt[q] = head[cand]
                    head[cand] = q
            if c > 0:
                q = p - 1
                cand = img[q] if img[q] > lvl else lvl
                if cand < b_val[q]:
                    b_val[q] = cand
                    nxt[q] = head[cand]
                    head[cand] = q
            if c + 1 < w:
                q = p + 1
                cand = img[q] if img[q] > lvl else lvl
                if cand < b_val[q]:
                    b_val[q] = cand
                    nxt[q] = head[cand]
                    head[cand] = q

    hole = [0] * hw
    for i in range(hw):
        d = b_val[i] - img[i]
        hole[i] = d if d > 0 else 0
    return b_val, hole


def canonicalize_glyph_int(
    raw_img: Sequence[int], h: int, w: int, out_sz: int
) -> Tuple[List[int], int, int, int, int, int]:
    """Pure-integer moment canonicalization (bit-exact to zebra_infer.c)."""
    m00 = 0
    m10 = 0
    m01 = 0
    min_v = raw_img[0]
    max_v = raw_img[0]
    r0 = h
    r1 = -1
    c0 = w
    c1 = -1
    for r in range(h):
        rb = r * w
        for c in range(w):
            v = raw_img[rb + c]
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
            if v > 0:
                m00 += v
                m10 += r * v
                m01 += c * v
                if v >= 24:
                    if r < r0:
                        r0 = r
                    if r > r1:
                        r1 = r
                    if c < c0:
                        c0 = c
                    if c > c1:
                        c1 = c

    raw_oob = 1 if (min_v < 0 or max_v > 255 or max_v < 32) else 0
    out = [0] * (out_sz * out_sz)
    if m00 <= 0 or max_v <= 0:
        return out, 0, 0, 0, 0, raw_oob

    if r1 < r0:
        r0, r1, c0, c1 = 0, h - 1, 0, w - 1
    bbox_h = r1 - r0 + 1
    bbox_w = c1 - c0 + 1

    rc_q4 = int_div_nonneg(m10 << 4, m00)
    cc_q4 = int_div_nonneg(m01 << 4, m00)
    mu20 = 0
    mu11 = 0
    for r in range(h):
        dr = (r << 4) - rc_q4
        rb = r * w
        for c in range(w):
            v = raw_img[rb + c]
            if v > 0:
                dc = (c << 4) - cc_q4
                mu20 += v * dr * dr
                mu11 += v * dr * dc
    if mu20 > 256:
        skew_q4 = int_div_signed(mu11 << 4, mu20)
        if skew_q4 > 12:
            skew_q4 = 12
        elif skew_q4 < -12:
            skew_q4 = -12
    else:
        skew_q4 = 0

    center_out_q4 = (out_sz - 1) << 3
    span = bbox_h if bbox_h > bbox_w else bbox_w
    if span < 2:
        span = 2
    target_span = out_sz - 4 if out_sz >= 16 else out_sz - 2
    min_span = (h >> 1) if (h >> 1) > 2 else 2
    eff_span = span if span > min_span else min_span
    step_q4 = int_div_nonneg(eff_span << 4, target_span)
    if step_q4 < 4:
        step_q4 = 4
    gain_q8 = int_div_nonneg(255 << 8, max_v)

    for dr_i in range(out_sz):
        oy_q4 = (dr_i << 4) - center_out_q4
        sy_q4 = rc_q4 + ((oy_q4 * step_q4) >> 4)
        shear_x_q4 = ((sy_q4 - rc_q4) * skew_q4) >> 4
        rb = dr_i * out_sz
        for dc_i in range(out_sz):
            ox_q4 = (dc_i << 4) - center_out_q4
            sx_q4 = cc_q4 + ((ox_q4 * step_q4) >> 4) + shear_x_q4
            iy = sy_q4 >> 4
            ix = sx_q4 >> 4
            fy = sy_q4 & 15
            fx = sx_q4 & 15
            if 0 <= iy < h and 0 <= ix < w:
                p00 = raw_img[iy * w + ix]
                p01 = raw_img[iy * w + ix + 1] if ix + 1 < w else 0
                p10 = raw_img[(iy + 1) * w + ix] if iy + 1 < h else 0
                p11 = raw_img[(iy + 1) * w + ix + 1] if (iy + 1 < h and ix + 1 < w) else 0
                val = (
                    p00 * (16 - fy) * (16 - fx)
                    + p01 * (16 - fy) * fx
                    + p10 * fy * (16 - fx)
                    + p11 * fy * fx
                ) >> 8
                val = (val * gain_q8) >> 8
                if val < 0:
                    val = 0
                elif val > 255:
                    val = 255
                out[rb + dc_i] = val
    return out, skew_q4, bbox_w, bbox_h, m00, raw_oob


def extract_zebra_base512_int(
    raw_img: Sequence[int], h: int, w: int, canon_sz: int, flags: int = ZEBRA_FAM_ALL
) -> Tuple[List[int], List[int], List[int], int]:
    """Bit-exact Python reference returning `(base512, canon_img, canon_stats6, raw_oob)`."""
    img, skew_q4, bbox_w, bbox_h, m00, raw_oob = canonicalize_glyph_int(raw_img, h, w, canon_sz)
    s = canon_sz
    ss = s * s
    fam = flags & ZEBRA_FAM_ALL
    if fam == 0:
        fam = ZEBRA_FAM_ALL

    if flags & ZEBRA_FLAG_PIXELS512:
        feat = [0] * ZEBRA_BASE_DIM
        pos = 0
        for gsz in (16, 12, 8, 6):
            ncells = gsz * gsz
            cnt_g = [0] * ncells
            map_g = [int_div_nonneg(i * gsz, s) for i in range(s)]
            for r in range(s):
                rb = r * s
                gr = map_g[r] * gsz
                for c in range(s):
                    cell = gr + map_g[c]
                    feat[pos + cell] += img[rb + c]
                    cnt_g[cell] += 1
            for k in range(ncells):
                if cnt_g[k] > 1:
                    feat[pos + k] = int_div_signed(feat[pos + k], cnt_g[k])
            pos += ncells
        feat[pos + 0] = skew_q4 * 16
        feat[pos + 1] = (bbox_w - bbox_h) * 16
        feat[pos + 2] = int_div_nonneg(bbox_w << 7, h)
        feat[pos + 3] = int_div_nonneg(bbox_h << 7, w)
        feat[pos + 4] = int_div_nonneg(m00, h * w)
        c_mass = 0
        c_tv = 0
        c_border = 0
        c_act = 0
        c_inner = 0
        c_bn = 0
        for r in range(s):
            rb = r * s
            for c in range(s):
                v = img[rb + c]
                c_mass += v
                if v >= 64:
                    c_act += 1
                    if 4 <= r < s - 4 and 4 <= c < s - 4:
                        c_inner += 1
                if r == 0 or r == s - 1 or c == 0 or c == s - 1:
                    c_border += v
                    c_bn += 1
                if c + 1 < s:
                    d = v - img[rb + c + 1]
                    c_tv += d if d >= 0 else -d
                if r + 1 < s:
                    d = v - img[rb + s + c]
                    c_tv += d if d >= 0 else -d
        cstats = [
            int_div_nonneg(c_act * 256, ss),
            int_div_nonneg(c_tv << 5, c_mass if c_mass > 1 else 1),
            int_div_nonneg(c_border, c_bn if c_bn > 1 else 1),
            int_div_nonneg(c_inner * 256, c_act if c_act > 1 else 1),
            0,
            0,
        ]
        s2 = sum(v * v for v in feat)
        nrm = isqrt_int(s2)
        if nrm < 1:
            nrm = 1
        out = [0] * ZEBRA_BASE_DIM
        for i in range(ZEBRA_BASE_DIM):
            val = int_div_signed(feat[i] << 11, nrm)
            if val > 511:
                val = 511
            elif val < -511:
                val = -511
            out[i] = val
        return out, img, cstats, raw_oob

    g7 = [int_div_nonneg(i * 7, s) for i in range(s)]
    g4 = [int_div_nonneg(i << 2, s) for i in range(s)]
    cnt7 = [0] * 49
    cnt4 = [0] * 16
    for r in range(s):
        for c in range(s):
            cnt7[g7[r] * 7 + g7[c]] += 1
            cnt4[(g4[r] << 2) + g4[c]] += 1

    feat = [0] * ZEBRA_BASE_DIM
    half = s >> 1
    q_sz = (half * half) if (half * half) > 1 else 1

    sum_med = 0
    if fam & ZEBRA_FAM_SDF:
        bg = [0] * ss
        fg = [0] * ss
        for r in range(s):
            rb = r * s
            for c in range(s):
                idx = rb + c
                is_fg = 1 if img[idx] >= 64 else 0
                fg[idx] = is_fg
                bg[idx] = 1 if (is_fg == 0 or r == 0 or r == s - 1 or c == 0 or c == s - 1) else 0
        d_bg2 = fh_edt_2d_int(bg, s, s)
        d_fg2 = fh_edt_2d_int(fg, s, s)
        for r in range(s):
            rb = r * s
            gy7 = g7[r] * 7
            gy4 = g4[r] << 2
            for c in range(s):
                idx = rb + c
                sp = isqrt_int(d_bg2[idx] << 8)
                sn = isqrt_int(d_fg2[idx] << 8)
                if sp > 255:
                    sp = 255
                if sn > 255:
                    sn = 255
                feat[((gy7 + g7[c]) << 2) + 1] += sp - (sn >> 1)
                if 0 < r < s - 1 and 0 < c < s - 1:
                    v = d_bg2[idx]
                    if v > 0 and (
                        (v >= d_bg2[idx - 1] and v >= d_bg2[idx + 1])
                        or (v >= d_bg2[idx - s] and v >= d_bg2[idx + s])
                    ):
                        feat[324 + (gy4 + g4[c]) * 9] += sp
                        sum_med += sp

    _, hole = dial_minimax_hole_field_int(img, s, s)
    n_holes = 0
    h_max = 0
    h_top = 0
    h_bot = 0
    h_left = 0
    h_right = 0
    q_hole = [0, 0, 0, 0]
    hole_sum_total = 0
    vis = [0] * ss
    for r in range(s):
        rb = r * s
        gy7 = g7[r] * 7
        qy = 0 if r < half else 2
        for c in range(s):
            idx = rb + c
            hv = hole[idx]
            hole_sum_total += hv
            if fam & ZEBRA_FAM_HOLE:
                feat[((gy7 + g7[c]) << 2) + 2] += hv
                q_hole[qy + (0 if c < half else 1)] += hv
                if hv > h_max:
                    h_max = hv
                if r < half:
                    h_top += hv
                else:
                    h_bot += hv
                if c < half:
                    h_left += hv
                else:
                    h_right += hv
                if hv >= 64 and vis[idx] == 0:
                    stk = [(r << 5) | c]
                    vis[idx] = 1
                    area = 0
                    while stk:
                        pk = stk.pop()
                        cr = pk >> 5
                        cc = pk & 31
                        cur = cr * s + cc
                        area += 1
                        if cr > 0 and vis[cur - s] == 0 and hole[cur - s] >= 64:
                            vis[cur - s] = 1
                            stk.append(((cr - 1) << 5) | cc)
                        if cr + 1 < s and vis[cur + s] == 0 and hole[cur + s] >= 64:
                            vis[cur + s] = 1
                            stk.append(((cr + 1) << 5) | cc)
                        if cc > 0 and vis[cur - 1] == 0 and hole[cur - 1] >= 64:
                            vis[cur - 1] = 1
                            stk.append((cr << 5) | (cc - 1))
                        if cc + 1 < s and vis[cur + 1] == 0 and hole[cur + 1] >= 64:
                            vis[cur + 1] = 1
                            stk.append((cr << 5) | (cc + 1))
                    if area >= 2:
                        n_holes += 1

    q_cn = [0, 0, 0, 0]
    q_cs = [0, 0, 0, 0]
    q_ce = [0, 0, 0, 0]
    q_cw = [0, 0, 0, 0]
    q_i = [0, 0, 0, 0]
    q_rg = [0, 0, 0, 0]
    if fam & ZEBRA_FAM_CAVITIES:
        m_n = [0] * ss
        m_w = [0] * ss
        m_nw = [0] * ss
        m_ne = [0] * ss
        for r in range(s):
            rb = r * s
            for c in range(s):
                idx = rb + c
                if r > 0:
                    a, b = img[idx - s], m_n[idx - s]
                    m_n[idx] = a if a > b else b
                if c > 0:
                    a, b = img[idx - 1], m_w[idx - 1]
                    m_w[idx] = a if a > b else b
                if r > 0 and c > 0:
                    a, b = img[idx - s - 1], m_nw[idx - s - 1]
                    m_nw[idx] = a if a > b else b
                if r > 0 and c + 1 < s:
                    a, b = img[idx - s + 1], m_ne[idx - s + 1]
                    m_ne[idx] = a if a > b else b
        row_s = [0] * s
        row_sw = [0] * s
        row_se = [0] * s
        for r in range(s - 1, -1, -1):
            rb = r * s
            gy4 = g4[r] << 2
            qy = 0 if r < half else 2
            next_s = [0] * s
            next_sw = [0] * s
            next_se = [0] * s
            cur_me = 0
            for c in range(s - 1, -1, -1):
                idx = rb + c
                ms = 0
                msw = 0
                mse = 0
                me = cur_me
                if r + 1 < s:
                    a, b = img[idx + s], row_s[c]
                    ms = a if a > b else b
                    if c > 0:
                        a2, b2 = img[idx + s - 1], row_sw[c - 1]
                        msw = a2 if a2 > b2 else b2
                    if c + 1 < s:
                        a3, b3 = img[idx + s + 1], row_se[c + 1]
                        mse = a3 if a3 > b3 else b3
                next_s[c] = ms
                next_sw[c] = msw
                next_se[c] = mse
                iv = img[idx]
                mn, mw = m_n[idx], m_w[idx]
                w3 = ms if ms < me else me
                if mw < w3:
                    w3 = mw
                op = iv if iv > mn else mn
                cn = w3 - op if w3 > op else 0

                w3 = mn if mn < me else me
                if mw < w3:
                    w3 = mw
                op = iv if iv > ms else ms
                cs = w3 - op if w3 > op else 0

                w3 = mn if mn < ms else ms
                if mw < w3:
                    w3 = mw
                op = iv if iv > me else me
                ce = w3 - op if w3 > op else 0

                w3 = mn if mn < ms else ms
                if me < w3:
                    w3 = me
                op = iv if iv > mw else mw
                cw = w3 - op if w3 > op else 0

                s8 = 0
                for mv in (mn, ms, me, mw, m_nw[idx], m_ne[idx], msw, mse):
                    if mv > iv:
                        s8 += mv - iv
                opt = s8 >> 3

                b_tp = 324 + (gy4 + g4[c]) * 9
                feat[b_tp + 1] += cn
                feat[b_tp + 2] += cs
                feat[b_tp + 3] += ce
                feat[b_tp + 4] += cw
                feat[b_tp + 5] += opt

                q = qy + (0 if c < half else 1)
                q_cn[q] += cn
                q_cs[q] += cs
                q_ce[q] += ce
                q_cw[q] += cw

                cur_me = iv if iv > me else me
            row_s = next_s
            row_sw = next_sw
            row_se = next_se

    tmp_s = [0] * ss
    sm = [0] * ss
    for r in range(s):
        rb = r * s
        for c in range(s):
            cm = c - 1 if c > 0 else 0
            cp = c + 1 if c + 1 < s else s - 1
            tmp_s[rb + c] = img[rb + cm] + (img[rb + c] << 1) + img[rb + cp]
    for r in range(s):
        rm = (r - 1 if r > 0 else 0) * s
        rc = r * s
        rp = (r + 1 if r + 1 < s else s - 1) * s
        for c in range(s):
            sm[rc + c] = (tmp_s[rm + c] + (tmp_s[rc + c] << 1) + tmp_s[rp + c]) >> 4

    dx8 = (16, 11, 0, -11, -16, -11, 0, 11)
    dy8 = (0, 11, 16, 11, 0, -11, -16, -11)
    sum_dp = 0
    sum_dn = 0
    sum_ridge = 0
    c_mass = 0
    c_tv = 0
    c_border = 0
    c_act = 0
    c_inner = 0
    c_bn = 0
    for r in range(s):
        rm = (r - 1 if r > 0 else 0) * s
        rc = r * s
        rp = (r + 1 if r + 1 < s else s - 1) * s
        gy7 = g7[r] * 7
        gy4 = g4[r] << 2
        qy = 0 if r < half else 2
        for c in range(s):
            cm = c - 1 if c > 0 else 0
            cp = c + 1 if c + 1 < s else s - 1
            idx = rc + c
            iv = img[idx]
            c_mass += iv
            if iv >= 64:
                c_act += 1
                if 4 <= r < s - 4 and 4 <= c < s - 4:
                    c_inner += 1
            if r == 0 or r == s - 1 or c == 0 or c == s - 1:
                c_border += iv
                c_bn += 1
            if c + 1 < s:
                d = iv - img[rc + c + 1]
                c_tv += d if d >= 0 else -d
            if r + 1 < s:
                d = iv - img[rc + s + c]
                c_tv += d if d >= 0 else -d

            cell7 = gy7 + g7[c]
            cell4 = gy4 + g4[c]
            q = qy + (0 if c < half else 1)
            if fam & ZEBRA_FAM_INTENSITY:
                feat[cell7 << 2] += iv
                q_i[q] += iv

            ix = sm[rc + cp] - sm[rc + cm]
            iy = sm[rp + c] - sm[rm + c]
            ixx = sm[rc + cp] - (sm[idx] << 1) + sm[rc + cm]
            iyy = sm[rp + c] - (sm[idx] << 1) + sm[rm + c]
            ixy = (sm[rp + cp] - sm[rp + cm] - sm[rm + cp] + sm[rm + cm]) >> 2
            rg = -(ixx + iyy)
            rg_pos = rg if rg > 0 else 0
            sum_ridge += rg_pos

            if fam & ZEBRA_FAM_HESSIAN:
                feat[(cell7 << 2) + 3] += rg_pos
                q_rg[q] += rg_pos
                qv = ix * ix - iy * iy
                sq = isqrt_int(qv) if qv >= 0 else -isqrt_int(-qv)
                uv = (ix * iy) << 1
                su = isqrt_int(uv) if uv >= 0 else -isqrt_int(-uv)
                dh = ixx * iyy - ixy * ixy
                dp = isqrt_int(dh) if dh >= 0 else 0
                dn = isqrt_int(-dh) if dh < 0 else 0
                sum_dp += dp
                sum_dn += dn
                b_tp = 324 + cell4 * 9
                feat[b_tp + 6] += sq
                feat[b_tp + 7] += su
                feat[b_tp + 8] += dp - dn
                b_og = 196 + (cell4 << 3)
                for d_i in range(8):
                    pr = (ix * dx8[d_i] + iy * dy8[d_i]) >> 4
                    if pr > 0:
                        feat[b_og + d_i] += pr

    cstats = [
        int_div_nonneg(c_act * 256, ss),
        int_div_nonneg(c_tv << 5, c_mass if c_mass > 1 else 1),
        int_div_nonneg(c_border, c_bn if c_bn > 1 else 1),
        int_div_nonneg(c_inner * 256, c_act if c_act > 1 else 1),
        int_div_nonneg(hole_sum_total * 4, ss),
        int_div_nonneg(sum_ridge << 5, c_mass if c_mass > 1 else 1),
    ]

    for cell in range(49):
        nc = cnt7[cell]
        if nc > 1:
            base = cell << 2
            for k in range(4):
                feat[base + k] = int_div_signed(feat[base + k], nc)
    for cell in range(16):
        nc = cnt4[cell]
        if nc > 1:
            b_og = 196 + (cell << 3)
            for d_i in range(8):
                feat[b_og + d_i] = int_div_signed(feat[b_og + d_i], nc)
            b_tp = 324 + cell * 9
            for k in range(9):
                feat[b_tp + k] = int_div_signed(feat[b_tp + k], nc)

    g = 468
    feat[g + 0] = skew_q4 * 16
    feat[g + 1] = (bbox_w - bbox_h) * 16
    feat[g + 2] = int_div_nonneg(bbox_w << 7, h)
    feat[g + 3] = int_div_nonneg(bbox_h << 7, w)
    feat[g + 4] = int_div_nonneg(m00, h * w)
    if fam & ZEBRA_FAM_HOLE:
        feat[g + 5] = n_holes * 96
        feat[g + 6] = h_max
        feat[g + 7] = int_div_signed(h_top - h_bot, q_sz)
        feat[g + 8] = int_div_signed(h_left - h_right, q_sz)
        feat[g + 9] = int_div_nonneg(h_top + h_bot, q_sz << 1)
    for q in range(4):
        if fam & ZEBRA_FAM_HOLE:
            feat[g + 10 + q] = int_div_nonneg(q_hole[q], q_sz)
        if fam & ZEBRA_FAM_CAVITIES:
            feat[g + 14 + q] = int_div_nonneg(q_cn[q], q_sz)
            feat[g + 18 + q] = int_div_nonneg(q_cs[q], q_sz)
            feat[g + 22 + q] = int_div_nonneg(q_ce[q], q_sz)
            feat[g + 26 + q] = int_div_nonneg(q_cw[q], q_sz)
        if fam & ZEBRA_FAM_INTENSITY:
            feat[g + 30 + q] = int_div_nonneg(q_i[q], q_sz)
        if fam & ZEBRA_FAM_HESSIAN:
            feat[g + 34 + q] = int_div_nonneg(q_rg[q], q_sz)
    if fam & ZEBRA_FAM_CAVITIES:
        feat[g + 38] = int_div_signed((q_ce[0] + q_ce[2]) - (q_cw[0] + q_cw[2]), q_sz)
        feat[g + 39] = int_div_signed((q_ce[1] + q_ce[3]) - (q_cw[1] + q_cw[3]), q_sz)
        feat[g + 40] = int_div_signed((q_cn[0] + q_cn[1]) - (q_cs[2] + q_cs[3]), q_sz)
    if fam & ZEBRA_FAM_HESSIAN:
        feat[g + 41] = int_div_nonneg(sum_dp, ss)
        feat[g + 42] = int_div_nonneg(sum_dn, ss)
    if fam & ZEBRA_FAM_SDF:
        feat[g + 43] = int_div_nonneg(sum_med, ss)

    s2 = 0
    for v in feat:
        s2 += v * v
    nrm = isqrt_int(s2)
    if nrm < 1:
        nrm = 1
    out = [0] * ZEBRA_BASE_DIM
    for i in range(ZEBRA_BASE_DIM):
        val = int_div_signed(feat[i] << 11, nrm)
        if val > 511:
            val = 511
        elif val < -511:
            val = -511
        out[i] = val
    return out, img, cstats, raw_oob


def _count_enclosed_halves_py(closed: Sequence[int], s: int) -> Tuple[int, int]:
    ss = s * s
    half = s >> 1
    vis = [0] * ss
    stk: List[int] = []
    for r in range(s):
        rb = r * s
        for c in range(s):
            if r == 0 or r == s - 1 or c == 0 or c == s - 1:
                idx = rb + c
                if closed[idx] == 0 and vis[idx] == 0:
                    vis[idx] = 1
                    stk.append((r << 5) | c)
    while stk:
        pk = stk.pop()
        r = pk >> 5
        c = pk & 31
        cur = r * s + c
        if r > 0 and closed[cur - s] == 0 and vis[cur - s] == 0:
            vis[cur - s] = 1
            stk.append(((r - 1) << 5) | c)
        if r + 1 < s and closed[cur + s] == 0 and vis[cur + s] == 0:
            vis[cur + s] = 1
            stk.append(((r + 1) << 5) | c)
        if c > 0 and closed[cur - 1] == 0 and vis[cur - 1] == 0:
            vis[cur - 1] = 1
            stk.append((r << 5) | (c - 1))
        if c + 1 < s and closed[cur + 1] == 0 and vis[cur + 1] == 0:
            vis[cur + 1] = 1
            stk.append((r << 5) | (c + 1))
    atop = 0
    abot = 0
    for r in range(1, s - 1):
        rb = r * s
        for c in range(1, s - 1):
            idx = rb + c
            if closed[idx] == 0 and vis[idx] == 0:
                if r < half:
                    atop += 1
                else:
                    abot += 1
    return atop, abot


def extract_stage2_feats_int(img: Sequence[int], s: int) -> Dict[str, int]:
    """Bit-exact Python reference for Astra's 3 Stage-2 geometric features."""
    ss = s * s
    half = s >> 1

    # (i) Gap-closing radius
    fg = [1 if img[i] >= 64 else 0 for i in range(ss)]
    d_fg2 = fh_edt_2d_int(fg, s, s)
    r_top = 5
    r_bot = 5
    base_area = 0
    max_gain = 0
    for rad in range(5):
        if rad == 0:
            closed = list(fg)
        else:
            r2 = rad * rad
            er2 = (rad - 1) * (rad - 1)
            if rad == 1:
                closed = [1 if d_fg2[i] <= r2 else 0 for i in range(ss)]
            else:
                not_dil = [0] * ss
                for r in range(s):
                    rb = r * s
                    for c in range(s):
                        idx = rb + c
                        is_b = r == 0 or r == s - 1 or c == 0 or c == s - 1
                        not_dil[idx] = 1 if (is_b or d_fg2[idx] > r2) else 0
                d_out = fh_edt_2d_int(not_dil, s, s)
                closed = [1 if d_out[i] > er2 else 0 for i in range(ss)]
        atop, abot = _count_enclosed_halves_py(closed, s)
        if rad == 0:
            base_area = atop + abot
        else:
            gain = (atop + abot) - base_area
            if gain > max_gain:
                max_gain = gain
        if r_top == 5 and atop >= 3:
            r_top = rad
        if r_bot == 5 and abot >= 3:
            r_bot = rad
    f0_gap = (5 - r_top) * 24 - (5 - r_bot) * 16 + (32 if max_gain > 32 else max_gain)

    # (ii) Endpoint continuation (Zhang-Suen thinning + outward tangents)
    ma = list(fg)
    for _ in range(6):
        changed = 0
        for step in (0, 1):
            mb = [0] * ss
            for r in range(1, s - 1):
                rb = r * s
                for c in range(1, s - 1):
                    idx = rb + c
                    if not ma[idx]:
                        continue
                    p2 = ma[idx - s]
                    p3 = ma[idx - s + 1]
                    p4 = ma[idx + 1]
                    p5 = ma[idx + s + 1]
                    p6 = ma[idx + s]
                    p7 = ma[idx + s - 1]
                    p8 = ma[idx - 1]
                    p9 = ma[idx - s - 1]
                    b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                    if b < 2 or b > 6:
                        continue
                    a = (
                        (1 if (not p2 and p3) else 0)
                        + (1 if (not p3 and p4) else 0)
                        + (1 if (not p4 and p5) else 0)
                        + (1 if (not p5 and p6) else 0)
                        + (1 if (not p6 and p7) else 0)
                        + (1 if (not p7 and p8) else 0)
                        + (1 if (not p8 and p9) else 0)
                        + (1 if (not p9 and p2) else 0)
                    )
                    if a != 1:
                        continue
                    if step == 0:
                        if (p2 & p4 & p6) == 0 and (p4 & p6 & p8) == 0:
                            mb[idx] = 1
                    else:
                        if (p2 & p4 & p8) == 0 and (p2 & p6 & p8) == 0:
                            mb[idx] = 1
            for i in range(ss):
                if mb[i]:
                    ma[i] = 0
                    changed = 1
        if not changed:
            break

    dr8 = (-1, -1, 0, 1, 1, 1, 0, -1)
    dc8 = (0, 1, 1, 1, 0, -1, -1, -1)
    eps: List[Tuple[int, int, int, int, int]] = []
    for r in range(1, s - 1):
        if len(eps) >= 16:
            break
        rb = r * s
        for c in range(1, s - 1):
            if len(eps) >= 16:
                break
            idx = rb + c
            if not ma[idx]:
                continue
            nb = 0
            for d in range(8):
                nb += ma[(r + dr8[d]) * s + (c + dc8[d])]
            if nb == 1:
                cr, cc, pr, pc = r, c, -1, -1
                for _ in range(3):
                    nr, nc = -1, -1
                    for d in range(8):
                        rr, ccc = cr + dr8[d], cc + dc8[d]
                        if 0 <= rr < s and 0 <= ccc < s and ma[rr * s + ccc] and not (rr == pr and ccc == pc):
                            nr, nc = rr, ccc
                            break
                    if nr < 0:
                        break
                    pr, pc = cr, cc
                    cr, cc = nr, nc
                tr = (r - cr) * 4
                tc = (c - cc) * 4
                nt = isqrt_int(tr * tr + tc * tc)
                if nt < 1:
                    nt = 1
                eps.append((r, c, tr, tc, nt))

    best_top = 0
    best_bot = 0
    n_ep = len(eps)
    for i in range(n_ep):
        ri, ci, tri, tci, nti = eps[i]
        for j in range(i + 1, n_ep):
            rj, cj, trj, tcj, ntj = eps[j]
            dr = rj - ri
            dc = cj - ci
            d2 = dr * dr + dc * dc
            if d2 < 4 or d2 > 144:
                continue
            a_ij = tri * dr + tci * dc
            a_ji = -(trj * dr + tcj * dc)
            if a_ij > 0 and a_ji > 0:
                cprod = int_div_nonneg((a_ij * a_ji) << 8, nti * ntj * d2)
                bridge = int_div_nonneg(cprod << 4, d2 + 8)
                mid_r = (ri + rj) >> 1
                if mid_r < half:
                    if bridge > best_top:
                        best_top = bridge
                else:
                    if bridge > best_bot:
                        best_bot = bridge
    if best_top > 255:
        best_top = 255
    if best_bot > 255:
        best_bot = 255
    f1_ep = (best_top - best_bot) + (n_ep - 2) * 16

    # (iii) Bucket-ordered Union-Find persistence with exterior sentinel
    sent = ss
    head = [-1] * 256
    nxt = [-1] * ss
    parent = [-1] * (ss + 1)
    birth = [0] * (ss + 1)
    area = [0] * (ss + 1)
    ysum = [0] * (ss + 1)
    for i in range(ss):
        v = img[i]
        nxt[i] = head[v]
        head[v] = i
    parent[sent] = sent
    birth[sent] = -1
    area[sent] = 10000
    ysum[sent] = 0

    row_of = [0] * ss
    col_of = [0] * ss
    for r in range(s):
        rb = r * s
        for c in range(s):
            row_of[rb + c] = r
            col_of[rb + c] = c

    def _find(x: int) -> int:
        rt = x
        while parent[rt] != rt:
            rt = parent[rt]
        while parent[x] != rt:
            nx = parent[x]
            parent[x] = rt
            x = nx
        return rt

    p1 = 0
    p2 = 0
    y1_q4 = half << 4
    y2_q4 = half << 4
    for lvl in range(256):
        p = head[lvl]
        while p != -1:
            next_p = nxt[p]
            r = row_of[p]
            c = col_of[p]
            parent[p] = p
            birth[p] = lvl
            area[p] = 1
            ysum[p] = r

            nbs: List[int] = []
            if r == 0 or r == s - 1 or c == 0 or c == s - 1:
                nbs.append(sent)
            if r > 0 and parent[p - s] != -1:
                nbs.append(p - s)
            if r + 1 < s and parent[p + s] != -1:
                nbs.append(p + s)
            if c > 0 and parent[p - 1] != -1:
                nbs.append(p - 1)
            if c + 1 < s and parent[p + 1] != -1:
                nbs.append(p + 1)

            for nb in nbs:
                ra = _find(p)
                rb_i = _find(nb)
                if ra == rb_i:
                    continue
                if birth[rb_i] < birth[ra] or (birth[rb_i] == birth[ra] and area[rb_i] > area[ra]):
                    elder, younger = rb_i, ra
                else:
                    elder, younger = ra, rb_i
                if younger != sent:
                    pers = lvl - birth[younger]
                    ar = area[younger]
                    if pers >= 16 and ar >= 2:
                        ym_q4 = int_div_nonneg(ysum[younger] << 4, ar)
                        if pers > p1:
                            p2, y2_q4 = p1, y1_q4
                            p1, y1_q4 = pers, ym_q4
                        elif pers > p2:
                            p2, y2_q4 = pers, ym_q4
                parent[younger] = elder
                if elder != sent:
                    area[elder] += area[younger]
                    ysum[elder] += ysum[younger]
            p = next_p

    v_shift = (half << 4) - y1_q4
    f2_uf = ((p1 * v_shift) >> 7) + p2
    return {
        "f0_gap": f0_gap,
        "f1_ep": f1_ep,
        "f2_uf": f2_uf,
        "r_top": r_top,
        "r_bot": r_bot,
        "new_loop_area": max_gain,
        "ep_best_top": best_top,
        "ep_best_bot": best_bot,
        "ep_count": n_ep,
        "uf_p1": p1,
        "uf_p2": p2,
        "uf_y1_q4": y1_q4,
        "uf_y2_q4": y2_q4,
    }


def fwht_512_int(vec: Sequence[int]) -> List[int]:
    a = list(vec)
    step = 1
    while step < 512:
        jump = step << 1
        i = 0
        while i < 512:
            j = i
            lim = i + step
            while j < lim:
                u = a[j]
                v = a[j + step]
                a[j] = u + v
                a[j + step] = u - v
                j += 1
            i += jump
        step = jump
    for i in range(512):
        a[i] >>= 5
    return a


def lift_zebra_fwht_int(base512: Sequence[int], total_dim: int, seed: int) -> List[int]:
    out = list(base512[:total_dim])
    if total_dim <= 512:
        return out
    st = seed & 0xFFFFFFFFFFFFFFFF
    bidx = 0
    prev_h: List[int] = []
    while len(out) < total_dim:
        signed = [0] * 512
        for k in range(0, 512, 64):
            st, bits = _splitmix64_step(st)
            for b in range(64):
                v = base512[k + b]
                signed[k + b] = -v if ((bits >> b) & 1) else v
        h = fwht_512_int(signed)
        need = total_dim - len(out)
        take = need if need < 512 else 512
        if (bidx & 1) == 0:
            for j in range(take):
                hv = h[j]
                if hv > 511:
                    hv = 511
                out.append(hv if hv > 0 else 0)
            prev_h = h
        else:
            for j in range(take):
                pr = (h[j] * prev_h[j]) >> 7
                if pr > 511:
                    pr = 511
                elif pr < -511:
                    pr = -511
                out.append(pr)
        bidx += 1
    return out


def base512_to_kwta128_int(base512: Sequence[int]) -> int:
    """Exact bit-exact match to zebra_base512_to_kwta128 (k=32 greedy argmax tie-break)."""
    sc = [
        base512[g << 2] + base512[(g << 2) + 1] + base512[(g << 2) + 2] + base512[(g << 2) + 3]
        for g in range(128)
    ]
    used = [0] * 128
    mask = 0
    for _ in range(32):
        best_g = -1
        best_v = -2147483647
        for g in range(128):
            if not used[g] and sc[g] > best_v:
                best_v = sc[g]
                best_g = g
        if best_g < 0:
            break
        used[best_g] = 1
        mask |= 1 << best_g
    return mask


def pack_int3_rows(rows: Sequence[Sequence[int]]) -> bytes:
    buf = bytearray()
    for row in rows:
        n = len(row)
        i = 0
        while i < n:
            pack24 = 0
            for k in range(8):
                v = (row[i + k] + 4) & 7 if (i + k) < n else 4
                pack24 |= v << (k * 3)
            buf.append(pack24 & 255)
            buf.append((pack24 >> 8) & 255)
            buf.append((pack24 >> 16) & 255)
            i += 8
    return bytes(buf)


def unpack_int3_rows(blob: bytes, n_rows: int, dim: int) -> List[List[int]]:
    row_bytes = ((dim + 7) >> 3) * 3
    rows: List[List[int]] = []
    pos = 0
    for _ in range(n_rows):
        r = [0] * dim
        i = 0
        b = pos
        while i < dim:
            pack24 = blob[b] | (blob[b + 1] << 8) | (blob[b + 2] << 16)
            b += 3
            for k in range(8):
                if i + k < dim:
                    r[i + k] = ((pack24 >> (k * 3)) & 7) - 4
            i += 8
        pos += row_bytes
        rows.append(r)
    return rows


def pack_int4_rows(rows: Sequence[Sequence[int]]) -> bytes:
    buf = bytearray()
    for row in rows:
        n = len(row)
        i = 0
        while i + 1 < n:
            a = row[i] + 8
            b = row[i + 1] + 8
            if a < 0:
                a = 0
            elif a > 15:
                a = 15
            if b < 0:
                b = 0
            elif b > 15:
                b = 15
            buf.append((a & 15) | ((b & 15) << 4))
            i += 2
        if i < n:
            buf.append((row[i] + 8) & 15)
    return bytes(buf)


def unpack_int4_rows(blob: bytes, n_rows: int, dim: int) -> List[List[int]]:
    row_bytes = (dim + 1) >> 1
    rows: List[List[int]] = []
    pos = 0
    for _ in range(n_rows):
        r = [0] * dim
        i = 0
        for b_idx in range(row_bytes):
            byte = blob[pos + b_idx]
            r[i] = (byte & 15) - 8
            i += 1
            if i < dim:
                r[i] = ((byte >> 4) & 15) - 8
                i += 1
        pos += row_bytes
        rows.append(r)
    return rows


def pack_int6_rows(rows: Sequence[Sequence[int]]) -> bytes:
    buf = bytearray()
    for row in rows:
        n = len(row)
        i = 0
        while i < n:
            v0 = (row[i] + 32) & 63
            v1 = (row[i + 1] + 32) & 63 if i + 1 < n else 32
            v2 = (row[i + 2] + 32) & 63 if i + 2 < n else 32
            v3 = (row[i + 3] + 32) & 63 if i + 3 < n else 32
            pack24 = v0 | (v1 << 6) | (v2 << 12) | (v3 << 18)
            buf.append(pack24 & 255)
            buf.append((pack24 >> 8) & 255)
            buf.append((pack24 >> 16) & 255)
            i += 4
    return bytes(buf)


def unpack_int6_rows(blob: bytes, n_rows: int, dim: int) -> List[List[int]]:
    row_bytes = ((dim + 3) >> 2) * 3
    rows: List[List[int]] = []
    pos = 0
    for _ in range(n_rows):
        r = [0] * dim
        i = 0
        b = pos
        while i < dim:
            pack24 = blob[b] | (blob[b + 1] << 8) | (blob[b + 2] << 16)
            b += 3
            r[i] = (pack24 & 63) - 32
            if i + 1 < dim:
                r[i + 1] = ((pack24 >> 6) & 63) - 32
            if i + 2 < dim:
                r[i + 2] = ((pack24 >> 12) & 63) - 32
            if i + 3 < dim:
                r[i + 3] = ((pack24 >> 18) & 63) - 32
            i += 4
        pos += row_bytes
        rows.append(r)
    return rows


class ZebraCoreModel:
    """Strictly zero-float, zero-division pure-integer Zebra-Core model & binary codec."""

    def __init__(
        self,
        *,
        img_h: int = 28,
        img_w: int = 28,
        canon_sz: int = 28,
        total_dim: int = 3072,
        weight_bits: int = 3,
        flags: int = ZEBRA_FAM_ALL,
        fwht_seed: int = 0x517CC1B727220A95,
    ) -> None:
        self.img_h: int = int(img_h)
        self.img_w: int = int(img_w)
        self.canon_sz: int = int(canon_sz)
        self.total_dim: int = int(total_dim)
        self.weight_bits: int = int(weight_bits)
        self.flags: int = int(flags)
        self.fwht_seed: int = int(fwht_seed) & 0xFFFFFFFFFFFFFFFF
        self.classes: List[int] = []
        self.weights: List[List[int]] = []
        self.biases: List[int] = []
        self.canon_lo: List[int] = [0] * 6
        self.canon_hi: List[int] = [1000] * 6
        self.tau_margin: int = 0
        self.tau_stage2: int = 0
        self.tau_ood_score: int = -1000000
        self.tau_proto_min: int = 0
        self.tau_proto_diff: int = -32
        self.calib_margin_med: int = 0
        self.calib_margin_iqr: int = 1
        self.kwta_protos: Dict[int, int] = {}
        # Optional Stage-2 pairwise resolver: list of (w0, w1, w2, b0) per unordered pair (a < b)
        self.stage2_pairs: Optional[List[Tuple[int, int, int, int]]] = None

    def to_binary_bytes(self) -> bytes:
        n_cls = len(self.classes)
        flags = self.flags & (~ZEBRA_FLAG_STAGE2)
        if self.stage2_pairs is not None:
            flags |= ZEBRA_FLAG_STAGE2
        hdr = struct.pack(
            "<4sBBBBBBHQ",
            ZEBRA_MAGIC,
            self.img_h,
            self.img_w,
            self.canon_sz,
            self.weight_bits,
            n_cls,
            flags,
            self.total_dim,
            self.fwht_seed,
        )
        cls_b = struct.pack(f"<{n_cls}B", *self.classes)
        bias_b = struct.pack(f"<{n_cls}i", *self.biases)
        calib_b = struct.pack(
            "<6h6hiiihhhh",
            *self.canon_lo,
            *self.canon_hi,
            self.tau_margin,
            self.tau_stage2,
            self.tau_ood_score,
            self.tau_proto_min,
            self.tau_proto_diff,
            self.calib_margin_med,
            self.calib_margin_iqr,
        )
        proto_b = bytearray()
        for cid in self.classes:
            pm = self.kwta_protos.get(cid, 0)
            proto_b.extend(pm.to_bytes(16, "little"))
        if self.weight_bits == 3:
            w_b = pack_int3_rows(self.weights)
        elif self.weight_bits == 6:
            w_b = pack_int6_rows(self.weights)
        else:
            w_b = pack_int4_rows(self.weights)
        s2_b = bytearray()
        if self.stage2_pairs is not None:
            for w0, w1, w2, b0 in self.stage2_pairs:
                s2_b.extend(struct.pack("<4b", w0, w1, w2, b0))
        return hdr + cls_b + bias_b + calib_b + bytes(proto_b) + w_b + bytes(s2_b)

    @classmethod
    def from_binary_bytes(cls, blob: bytes) -> "ZebraCoreModel":
        magic, img_h, img_w, canon_sz, wbits, n_cls, flags, total_dim, seed = struct.unpack_from(
            "<4sBBBBBBHQ", blob, 0
        )
        if magic != ZEBRA_MAGIC:
            raise ValueError("Invalid Zebra-Core binary magic")
        off = 20
        classes = list(struct.unpack_from(f"<{n_cls}B", blob, off))
        off += n_cls
        biases = list(struct.unpack_from(f"<{n_cls}i", blob, off))
        off += 4 * n_cls
        cal = struct.unpack_from("<6h6hiiihhhh", blob, off)
        off += 44
        protos: Dict[int, int] = {}
        for cid in classes:
            protos[cid] = int.from_bytes(blob[off : off + 16], "little")
            off += 16
        if wbits == 3:
            row_b = ((total_dim + 7) >> 3) * 3
            weights = unpack_int3_rows(blob[off : off + n_cls * row_b], n_cls, total_dim)
        elif wbits == 6:
            row_b = ((total_dim + 3) >> 2) * 3
            weights = unpack_int6_rows(blob[off : off + n_cls * row_b], n_cls, total_dim)
        else:
            row_b = (total_dim + 1) >> 1
            weights = unpack_int4_rows(blob[off : off + n_cls * row_b], n_cls, total_dim)
        off += n_cls * row_b
        s2_pairs: Optional[List[Tuple[int, int, int, int]]] = None
        if flags & ZEBRA_FLAG_STAGE2:
            n_pairs = (n_cls * (n_cls - 1)) >> 1
            s2_pairs = []
            for _ in range(n_pairs):
                s2_pairs.append(struct.unpack_from("<4b", blob, off))
                off += 4
        m = cls(
            img_h=img_h,
            img_w=img_w,
            canon_sz=canon_sz,
            total_dim=total_dim,
            weight_bits=wbits,
            flags=flags,
            fwht_seed=seed,
        )
        m.classes = classes
        m.weights = weights
        m.biases = biases
        m.canon_lo = list(cal[0:6])
        m.canon_hi = list(cal[6:12])
        m.tau_margin = int(cal[12])
        m.tau_stage2 = int(cal[13])
        m.tau_ood_score = int(cal[14])
        m.tau_proto_min = int(cal[15])
        m.tau_proto_diff = int(cal[16])
        m.calib_margin_med = int(cal[17])
        m.calib_margin_iqr = int(cal[18])
        m.kwta_protos = protos
        m.stage2_pairs = s2_pairs
        return m

    def to_compact_json_bytes(self) -> bytes:
        payload = {"v": 1, "b": base64.b85encode(self.to_binary_bytes()).decode("ascii")}
        return json.dumps(payload, separators=(",", ":")).encode("ascii")

    @classmethod
    def from_compact_json_bytes(cls, raw: bytes) -> "ZebraCoreModel":
        obj = json.loads(raw.decode("ascii"))
        return cls.from_binary_bytes(base64.b85decode(obj["b"].encode("ascii")))

    def predict_one_int(self, raw_img: Sequence[int]) -> Dict[str, int]:
        """Bit-exact pure-Python integer inference matching zebra_infer_packed_one."""
        base512, img, cstats, raw_oob = extract_zebra_base512_int(
            raw_img, self.img_h, self.img_w, self.canon_sz, self.flags
        )
        oob_canon = 0
        for k in range(6):
            lo = self.canon_lo[k]
            hi = self.canon_hi[k]
            span = hi - lo
            if span < 8:
                span = 8
            if cstats[k] < lo:
                oob_canon += int_div_nonneg((lo - cstats[k]) << 4, span) + 1
            elif cstats[k] > hi:
                oob_canon += int_div_nonneg((cstats[k] - hi) << 4, span) + 1

        feat = lift_zebra_fwht_int(base512, self.total_dim, self.fwht_seed)
        n_cls = len(self.classes)
        scores = [0] * n_cls
        best_ci = 0
        sec_ci = 1
        best_s = -2147483647
        sec_s = -2147483647
        for c in range(n_cls):
            w_row = self.weights[c]
            acc = self.biases[c]
            for j in range(self.total_dim):
                acc += w_row[j] * feat[j]
            scores[c] = acc
            if acc > best_s:
                sec_s = best_s
                sec_ci = best_ci
                best_s = acc
                best_ci = c
            elif acc > sec_s:
                sec_s = acc
                sec_ci = c

        margin = best_s - sec_s
        final_ci = best_ci
        stage2_used = 0
        s2_f0 = 0
        s2_f1 = 0
        s2_f2 = 0

        if self.stage2_pairs is not None and margin < self.tau_stage2:
            a = best_ci if best_ci < sec_ci else sec_ci
            b = sec_ci if best_ci < sec_ci else best_ci
            pair_idx = ((a * (2 * n_cls - 1 - a)) >> 1) + (b - a - 1)
            w0, w1, w2, b0 = self.stage2_pairs[pair_idx]
            if w0 != 0 or w1 != 0 or w2 != 0 or b0 != 0:
                sf = extract_stage2_feats_int(img, self.canon_sz)
                s2_f0 = sf["f0_gap"]
                s2_f1 = sf["f1_ep"]
                s2_f2 = sf["f2_uf"]
                m_ab = scores[a] - scores[b]
                m_den = self.tau_stage2 if self.tau_stage2 > 16 else 16
                m_ab_norm = int_div_signed(m_ab << 7, m_den)
                s2_delta = ((w0 * s2_f0 + w1 * s2_f1 + w2 * s2_f2) >> 5) + b0
                comb = m_ab_norm + s2_delta
                final_ci = a if comb >= 0 else b
                stage2_used = 1

        qmask = base512_to_kwta128_int(base512)
        proto_pred = 0
        proto_comp = 0
        for c in range(n_cls):
            pm = self.kwta_protos.get(self.classes[c], 0)
            ov = (qmask & pm).bit_count()
            if c == final_ci:
                proto_pred = ov
            elif ov > proto_comp:
                proto_comp = ov
        proto_diff = proto_pred - proto_comp

        ood_score = (
            best_s
            + margin
            + proto_pred * 1024
            + proto_diff * 1536
            - oob_canon * 8192
            - (1000000 if raw_oob else 0)
        )
        rej = ZEBRA_REJ_NONE
        if raw_oob:
            rej |= ZEBRA_REJ_RAW_RANGE
        if oob_canon > 6:
            rej |= ZEBRA_REJ_CANON_ENV
        if margin < self.tau_margin:
            rej |= ZEBRA_REJ_MARGIN
        if proto_pred < self.tau_proto_min:
            rej |= ZEBRA_REJ_PROTO_MIN
        if proto_diff < self.tau_proto_diff:
            rej |= ZEBRA_REJ_PROTO_DIFF
        if ood_score < self.tau_ood_score:
            rej |= ZEBRA_REJ_OOD_SCORE

        return {
            "pred": self.classes[final_ci],
            "stage1_pred": self.classes[best_ci],
            "runner_up": self.classes[sec_ci],
            "top1_score": best_s,
            "top2_score": sec_s,
            "margin": margin,
            "proto_pred": proto_pred,
            "proto_comp": proto_comp,
            "oob_canon": oob_canon,
            "ood_score": ood_score,
            "abstain": 1 if rej != ZEBRA_REJ_NONE else 0,
            "stage2_used": stage2_used,
            "reject_reason": rej,
            "s2_f0": s2_f0,
            "s2_f1": s2_f1,
            "s2_f2": s2_f2,
        }


AUDITED_ZERO_FLOAT_SYMBOLS = (
    isqrt_int,
    int_div_nonneg,
    int_div_signed,
    _splitmix64_step,
    fh_edt_1d_int,
    fh_edt_2d_int,
    dial_minimax_hole_field_int,
    canonicalize_glyph_int,
    extract_zebra_base512_int,
    _count_enclosed_halves_py,
    extract_stage2_feats_int,
    fwht_512_int,
    lift_zebra_fwht_int,
    base512_to_kwta128_int,
    pack_int3_rows,
    unpack_int3_rows,
    pack_int4_rows,
    unpack_int4_rows,
    pack_int6_rows,
    unpack_int6_rows,
    ZebraCoreModel,
)
