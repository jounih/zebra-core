"""Learn-Then-Test (LTT) Risk-Coverage Calibration, Exact Statistics & Continual Slot Routing.

Implements:
  - Exact one-sided Clopper-Pearson upper confidence bound for binomial selective error risk
  - Learn-Then-Test (Angelopoulos et al. 2021) FWER-controlled threshold selection on a strictly
    held-out calibration split
  - Exact Wilson 95% confidence interval and exact two-sided McNemar binomial test
  - Training-only normalized continual routing across immutable slots (fixing unnormalized margin bias)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple


def _comb_log(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def binom_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial CDF P(Bin(n, p) <= k) using log-space summation (zero scipy dep)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp = math.log(p)
    lq = math.log(1.0 - p)
    terms = [_comb_log(n, i) + i * lp + (n - i) * lq for i in range(k + 1)]
    m = max(terms)
    return min(1.0, sum(math.exp(t - m) for t in terms) * math.exp(m))


def clopper_pearson_upper(k_err: int, n_acc: int, delta: float) -> float:
    """Exact one-sided Clopper-Pearson (1 - delta) upper bound on true error probability."""
    if n_acc <= 0:
        return 1.0
    if k_err >= n_acc:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if binom_cdf(k_err, n_acc, mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def wilson_ci_95(k_ok: int, n: int) -> Tuple[float, float]:
    """95% Wilson score interval for binomial proportion k_ok / n."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = k_ok / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (n01, n10)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p_tail = binom_cdf(k, n, 0.5)
    return min(1.0, 2.0 * p_tail)


def ltt_select_thresholds(
    margins: Sequence[int],
    proto_preds: Sequence[int],
    proto_diffs: Sequence[int],
    oob_canons: Sequence[int],
    ood_scores: Sequence[int],
    is_correct: Sequence[int],
    *,
    alpha: float = 0.002,
    delta: float = 0.05,
) -> Dict[str, Any]:
    """Learn-Then-Test (Bonferroni FWER-controlled) threshold calibration on held-out split.

    Tests a fixed discrete grid of candidate pure-integer operating points on the calibration
    split and selects the highest-coverage valid configuration whose Clopper-Pearson UCB
    (with Bonferroni-corrected delta_adj = delta / |Lambda|) is <= alpha.
    """
    n = len(is_correct)
    assert n > 0
    s_m = sorted(margins)
    s_o = sorted(ood_scores)
    # Discrete candidate grid Lambda (fixed a priori before inspecting data)
    m_quants = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
    o_quants = (0.0, 0.005, 0.01, 0.02, 0.04, 0.07)
    pmin_grid = (8, 10, 12)
    pdiff_grid = (-4, -2, 0)

    candidates: List[Tuple[int, int, int, int]] = []
    for mq in m_quants:
        tm = int(s_m[min(n - 1, int(mq * n))]) if mq > 0.0 else 0
        for oq in o_quants:
            to = int(s_o[min(n - 1, int(oq * n))]) if oq > 0.0 else -1000000
            for pm in pmin_grid:
                for pd in pdiff_grid:
                    candidates.append((tm, to, pm, pd))

    delta_adj = delta / max(1, len(candidates))
    best_valid: Dict[str, Any] | None = None
    best_fallback: Dict[str, Any] | None = None

    for tm, to, pm, pd in candidates:
        n_acc = 0
        n_err = 0
        for i in range(n):
            if (
                oob_canons[i] <= 6
                and margins[i] >= tm
                and ood_scores[i] >= to
                and proto_preds[i] >= pm
                and proto_diffs[i] >= pd
            ):
                n_acc += 1
                if not is_correct[i]:
                    n_err += 1
        if n_acc < max(10, int(0.5 * n)):
            continue
        ucb = clopper_pearson_upper(n_err, n_acc, delta_adj)
        cov = n_acc / n
        emp_err = n_err / n_acc
        rec = {
            "tau_margin": tm,
            "tau_ood_score": to,
            "tau_proto_min": pm,
            "tau_proto_diff": pd,
            "cal_coverage": cov,
            "cal_emp_error": emp_err,
            "cal_ucb": ucb,
            "n_acc": n_acc,
            "n_err": n_err,
            "ltt_valid": ucb <= alpha,
            "alpha": alpha,
            "delta": delta,
            "n_grid": len(candidates),
        }
        if ucb <= alpha:
            if best_valid is None or cov > best_valid["cal_coverage"]:
                best_valid = rec
        if best_fallback is None or ucb < best_fallback["cal_ucb"]:
            best_fallback = rec

    if best_valid is not None:
        return best_valid
    assert best_fallback is not None
    return best_fallback


def calibrated_slot_score_int(
    margin: int,
    proto_pred: int,
    proto_comp: int,
    oob_canon: int,
    calib_margin_med: int,
    calib_margin_iqr: int,
) -> int:
    """Training-only normalized pure-integer slot compatibility score for blind continual routing.

    Normalizes raw slot margin into a common Q8 z-score using ONLY that slot's own training
    median and IQR (stored in the immutable slot header), combined with in-slot k-WTA prototype
    agreement so out-of-slot digits cannot hijack routing via arbitrary margin scale!
    """
    iqr = calib_margin_iqr if calib_margin_iqr > 1 else 1
    m_scaled = margin >> 4
    z_m = ((m_scaled - calib_margin_med) * 256) // iqr
    # Combine scale-normalized margin z-score with zero-centered prototype margin & canonical envelope
    return int(z_m + (proto_pred - proto_comp) * 20 - oob_canon * 32)
