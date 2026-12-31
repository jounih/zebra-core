"""Self-contained verification suite for the standalone MIT `zebra-core` package."""

from __future__ import annotations

import numpy as np
import pytest

from zebra_core import (
    ZEBRA_FAM_ALL,
    ZEBRA_FAM_CAVITIES,
    ZEBRA_FAM_HESSIAN,
    ZEBRA_FAM_HOLE,
    ZEBRA_FAM_INTENSITY,
    ZEBRA_FAM_SDF,
    ZEBRA_FLAG_PIXELS512,
    ZebraCoreModel,
    audit_embedded_c99_binary,
    audit_zero_float_all,
    dial_minimax_hole_field_int,
    exact_mcnemar_pvalue,
    extract_stage2_feats_int,
    fh_edt_2d_int,
    fit_zebra_core_c99,
    infer_packed_c99,
    isqrt_int,
    wilson_ci_95,
)


def test_embedded_c99_audit_zero_float_zero_div_ubsan_sram() -> None:
    rep = audit_embedded_c99_binary()
    assert rep["passed"] is True, rep
    assert rep["workspace_bytes"] < 16384, rep
    assert rep["infer_div_instructions"] == 0, rep
    assert rep["infer_float_instructions"] == 0, rep
    assert rep["ubsan_passed"] is True, rep


def test_fh_edt_exact_vs_bruteforce() -> None:
    rng = np.random.default_rng(2340)
    for _ in range(25):
        h, w = 11, 13
        mask = (rng.random((h, w)) < 0.25).astype(int)
        mask[0, 0] = 1
        got = fh_edt_2d_int(mask.ravel().tolist(), h, w)
        seeds = [(r, c) for r in range(h) for c in range(w) if mask[r, c]]
        for r in range(h):
            for c in range(w):
                bf = min((r - sr) ** 2 + (c - sc) ** 2 for sr, sc in seeds)
                assert got[r * w + c] == bf


def test_minimax_stability_theorem_and_sharpness() -> None:
    """Verify ||B(I)-B(J)||_inf <= ||I-J||_inf and ||H(I)-H(J)||_inf <= 2||I-J||_inf + sharpness."""
    rng = np.random.default_rng(2340)
    for _ in range(200):
        h, w = 14, 14
        img_i = rng.integers(0, 256, size=h * w).tolist()
        eps = int(rng.integers(1, 35))
        delta = rng.integers(-eps, eps + 1, size=h * w).tolist()
        img_j = [max(0, min(255, img_i[k] + delta[k])) for k in range(h * w)]
        linf_ij = max(abs(img_i[k] - img_j[k]) for k in range(h * w))

        bi, hi = dial_minimax_hole_field_int(img_i, h, w)
        bj, hj = dial_minimax_hole_field_int(img_j, h, w)
        linf_b = max(abs(bi[k] - bj[k]) for k in range(h * w))
        linf_h = max(abs(hi[k] - hj[k]) for k in range(h * w))
        assert linf_b <= linf_ij
        assert linf_h <= 2 * linf_ij

    # Sharpness construction: ring wall +eps, interior pixel -eps achieves exact 2*eps!
    h, w = 9, 9
    eps = 20
    img_i = [0] * (h * w)
    for r in range(2, 7):
        for c in range(2, 7):
            if r in (2, 6) or c in (2, 6):
                img_i[r * w + c] = 150
            else:
                img_i[r * w + c] = 40
    img_j = list(img_i)
    for r in range(2, 7):
        for c in range(2, 7):
            if r in (2, 6) or c in (2, 6):
                img_j[r * w + c] = 150 + eps
            else:
                img_j[r * w + c] = 40 - eps
    bi, hi = dial_minimax_hole_field_int(img_i, h, w)
    bj, hj = dial_minimax_hole_field_int(img_j, h, w)
    assert max(abs(bi[k] - bj[k]) for k in range(h * w)) == eps
    assert max(abs(hi[k] - hj[k]) for k in range(h * w)) == 2 * eps


def test_stage2_geometric_features_semantics() -> None:
    """Verify gap-closing radius, endpoint continuation, and union-find persistence on rings & broken rings."""
    s = 28
    # Closed double-loop '8'
    fig8 = [0] * (s * s)
    for r in range(4, 24):
        fig8[r * s + 9] = 240
        fig8[r * s + 18] = 240
    for c in range(9, 19):
        fig8[4 * s + c] = 240
        fig8[13 * s + c] = 240
        fig8[23 * s + c] = 240
    sf8 = extract_stage2_feats_int(fig8, s)
    assert sf8["r_top"] == 0 and sf8["r_bot"] == 0
    assert sf8["uf_p1"] == 240 and sf8["uf_p2"] == 240

    # Broken top-loop '9'-like ring (2-px gap at top -> closes at r=1!)
    broken = [0] * (s * s)
    for r in range(4, 15):
        broken[r * s + 9] = 240
        broken[r * s + 18] = 240
    for c in range(9, 19):
        broken[14 * s + c] = 240
        if c not in (13, 14):
            broken[4 * s + c] = 240
    sf_b = extract_stage2_feats_int(broken, s)
    assert sf_b["r_top"] in (1, 2)
    assert sf_b["new_loop_area"] > 0
    assert sf_b["ep_best_top"] > 0


@pytest.mark.parametrize("wbits", [3, 4, 6])
def test_bit_exact_c99_vs_python_packed_inference_and_stage2(wbits: int) -> None:
    rng = np.random.default_rng(100 + wbits)
    # Synthetic 4-class glyph dataset (rings, vertical bars, top-loops, bottom-loops)
    imgs = []
    labels = []
    for cls in range(4):
        for k in range(16):
            g = np.zeros((28, 28), dtype=np.int32)
            dx = int(rng.integers(-2, 3))
            dy = int(rng.integers(-2, 3))
            if cls == 0:
                g[6 + dy : 22 + dy, 8 + dx] = 220
                g[6 + dy : 22 + dy, 19 + dx] = 220
                g[6 + dy, 8 + dx : 20 + dx] = 220
                g[21 + dy, 8 + dx : 20 + dx] = 220
            elif cls == 1:
                g[4 + dy : 24 + dy, 13 + dx : 16 + dx] = 230
            elif cls == 2:
                g[5 + dy : 14 + dy, 9 + dx] = 220
                g[5 + dy : 23 + dy, 18 + dx] = 220
                g[5 + dy, 9 + dx : 19 + dx] = 220
                g[13 + dy, 9 + dx : 19 + dx] = 220
            else:
                g[5 + dy : 23 + dy, 9 + dx] = 220
                g[14 + dy : 23 + dy, 18 + dx] = 220
                g[14 + dy, 9 + dx : 19 + dx] = 220
                g[22 + dy, 9 + dx : 19 + dx] = 220
            imgs.append(g.ravel())
            labels.append(cls)
    X = np.stack(imgs, axis=0)
    y = np.array(labels, dtype=np.int32)

    model, info = fit_zebra_core_c99(
        X, y, img_h=28, img_w=28, canon_sz=28, total_dim=1024, weight_bits=wbits,
        n_sweeps_gs=10, fit_stage2=True, oof_folds=4, seed=42,
    )
    # Force at least one non-zero Stage-2 pair and high tau_stage2 to exercise Stage-2 parity bit-for-bit!
    model.tau_stage2 = 1 << 28
    model.stage2_pairs = [(3, -2, 1, 0) for _ in range(6)]

    blob = model.to_binary_bytes()
    reloaded = ZebraCoreModel.from_binary_bytes(blob)
    reloaded_json = ZebraCoreModel.from_compact_json_bytes(model.to_compact_json_bytes())
    assert reloaded.to_binary_bytes() == blob
    assert reloaded_json.to_binary_bytes() == blob

    # 3-layer zero-float audit
    rep = audit_zero_float_all([reloaded], strict_assert=True)
    assert rep["passed"] is True

    # Adversarial float-smuggling must be caught!
    bad = ZebraCoreModel.from_binary_bytes(blob)
    bad.tau_margin = 1.5  # type: ignore[assignment]
    bad_rep = audit_zero_float_all([bad], strict_assert=False)
    assert bad_rep["passed"] is False and len(bad_rep["runtime_violations"]) > 0

    # Bit-exact C99 vs Pure-Python parity on all 16 test samples (including Stage-2 & OOD gate!)
    c_res, _ = infer_packed_c99(reloaded, X[:16], single_core=True)
    for i in range(16):
        py_r = reloaded.predict_one_int(X[i].tolist())
        cr = c_res[i]
        assert py_r["pred"] == cr.pred
        assert py_r["stage1_pred"] == cr.stage1_pred
        assert py_r["runner_up"] == cr.runner_up
        assert py_r["top1_score"] == cr.top1_score
        assert py_r["top2_score"] == cr.top2_score
        assert py_r["margin"] == cr.margin
        assert py_r["proto_pred"] == cr.proto_pred
        assert py_r["proto_comp"] == cr.proto_comp
        assert py_r["oob_canon"] == cr.oob_canon
        assert py_r["ood_score"] == cr.ood_score
        assert py_r["abstain"] == cr.abstain
        assert py_r["stage2_used"] == cr.stage2_used == 1
        assert py_r["reject_reason"] == cr.reject_reason
        assert py_r["s2_f0"] == cr.s2_f0
        assert py_r["s2_f1"] == cr.s2_f1
        assert py_r["s2_f2"] == cr.s2_f2
    _ = info


def test_ablation_flags_and_byte_budget_under_12kb() -> None:
    # Verify exact 10-class D=3072 int3 + 180B Stage-2 fits strictly <= 11,982 B < 12,000 B!
    m = ZebraCoreModel(img_h=28, img_w=28, canon_sz=28, total_dim=3072, weight_bits=3, flags=ZEBRA_FAM_ALL)
    m.classes = list(range(10))
    m.weights = [[0] * 3072 for _ in range(10)]
    m.biases = [0] * 10
    m.kwta_protos = {c: 0 for c in range(10)}
    s1_bytes = len(m.to_binary_bytes())
    assert s1_bytes == 11794
    m.stage2_pairs = [(0, 0, 0, 0) for _ in range(45)]
    s2_bytes = len(m.to_binary_bytes())
    assert s2_bytes == 11974
    assert s2_bytes - s1_bytes == 180
    assert s2_bytes <= 11982 < 12000

    # Verify stats helpers
    lo, hi = wilson_ci_95(9910, 10000)
    assert 0.9885 < lo < 0.9900 and 0.9920 < hi < 0.9935
    assert exact_mcnemar_pvalue(40, 0) < 1e-10
    assert isqrt_int(123456789) == 11111

    # Verify ablation flags & PIXELS512 mode run cleanly with bit-exact C99 vs Python parity
    img = np.zeros((1, 784), dtype=np.int32)
    img[0, 100:200] = 200
    for fl in (
        ZEBRA_FAM_ALL & ~ZEBRA_FAM_SDF,
        ZEBRA_FAM_ALL & ~ZEBRA_FAM_HOLE,
        ZEBRA_FAM_ALL & ~ZEBRA_FAM_CAVITIES,
        ZEBRA_FAM_ALL & ~ZEBRA_FAM_HESSIAN,
        ZEBRA_FAM_INTENSITY,
        ZEBRA_FLAG_PIXELS512,
    ):
        mf = ZebraCoreModel(img_h=28, img_w=28, canon_sz=28, total_dim=512, weight_bits=3, flags=fl)
        mf.classes = [0, 1]
        mf.weights = [[1] * 512, [-1] * 512]
        mf.biases = [0, 0]
        mf.kwta_protos = {0: 0xFFFF, 1: 0xFFFF0000}
        cr, _ = infer_packed_c99(mf, img, single_core=True)
        py_r = mf.predict_one_int(img[0].tolist())
        assert cr[0].top1_score == py_r["top1_score"]
        assert cr[0].margin == py_r["margin"]
