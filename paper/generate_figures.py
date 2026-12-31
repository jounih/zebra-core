"""Generate 3 publication-grade vector PDF figures for the Zebra-Core manuscript from verified JSON results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), gridspec_kw={"width_ratios": [1.28, 1.0]})

    abl = data["fixed_byte_geometry_ablations"]
    base_12 = data["embedded_baselines_12kb"]
    win = data["mnist_60k_10k"]["winner_frozen_eval"]
    b2338 = data["mnist_60k_10k"]["baseline_2338_repro"]

    label_map = {
        "full_zebra_core": "Full Zebra-Core (11.8 KB, 0-float)",
        "no_sdf": "  − SDF / Medial (11.8 KB)",
        "no_hole": "  − Minimax Hole (11.8 KB)",
        "no_cavities_rays": "  − 8-Ray Cavities (11.8 KB)",
        "no_hessian_og": "  − Hessian / OG (11.8 KB)",
        "pixels512_fwht_only": "Canonical Pixels + FWHT (11.8 KB)",
    }
    labels, errs, colors = [], [], []

    labels.append("Tiny-MLP INT8 (11.2 KB, float train)")
    errs.append(int(round((1.0 - base_12["tiny_mlp_784_14_10_int8"]["test_acc_int8"]) * 10000)))
    colors.append("#9aa0a6")

    labels.append("HOG-Linear INT8 (8.1 KB, float train)")
    errs.append(int(round((1.0 - base_12["hog_linear_int8"]["test_acc"]) * 10000)))
    colors.append("#7f8c8d")

    for row in reversed(abl):
        v = row["variant"]
        labels.append(label_map.get(v, v))
        errs.append(int(row["mnist_errors"]))
        if v == "full_zebra_core":
            colors.append("#0b5394")
        elif v == "pixels512_fwht_only":
            colors.append("#c0392b")
        else:
            colors.append("#3d85c6")

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, errs, color=colors, height=0.66, edgecolor="white", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("MNIST Test Errors (out of 10,000; lower is better)")
    ax1.set_title("(a) Fixed-Byte-Budget Ablation & ≤12 KB Baselines")
    ax1.set_xlim(0, max(errs) * 1.28)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, e in zip(bars, errs):
        acc = 100.0 * (1.0 - e / 10000.0)
        ax1.text(e + 7, bar.get_y() + bar.get_height() / 2, f"{e} ({acc:.2f}%)",
                 va="center", fontsize=8.0, fontweight="bold" if e == min(errs) else "normal")

    # Panel B: Zero-float MNIST progression with 95% Wilson CIs (labels placed strictly above error bars)
    stages = [
        ("Uniform\nRidge\n(11.8 KB)", b2338["stage1_acc"], b2338["stage1_wilson95"], "#5b9bd5"),
        ("Margin-RW\nStage-1\n(11.8 KB)", win["stage1_acc"], win["stage1_wilson95"], "#0b5394"),
        ("+180 B\nStage-2\n(12.0 KB)", win["stage2_acc"], win["stage2_wilson95"], "#1e8449"),
        (f"LTT Gate\n(α=0.002)\n{100*win['ltt_coverage']:.1f}% cov", win["ltt_accepted_acc"],
         [win["ltt_accepted_acc"], win["ltt_accepted_acc"]], "#7d3c98"),
    ]
    x_pos = np.arange(len(stages))
    vals = [100.0 * s[1] for s in stages]
    yerr_lo = [100.0 * (s[1] - s[2][0]) for s in stages]
    yerr_hi = [100.0 * (s[2][1] - s[1]) for s in stages]
    cols = [s[3] for s in stages]
    b2 = ax2.bar(x_pos, vals, color=cols, width=0.54, edgecolor="white", linewidth=0.8)
    ax2.errorbar(x_pos[:3], vals[:3], yerr=[yerr_lo[:3], yerr_hi[:3]], fmt="none", ecolor="#222222", capsize=4, lw=1.2)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([s[0] for s in stages], fontsize=7.8)
    ax2.set_ylabel("MNIST Test Accuracy (%)")
    ax2.set_ylim(98.8, 100.22)
    ax2.set_title("(b) Zero-Float Accuracy & LTT Selective Risk")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for idx, (bar, v) in enumerate(zip(b2, vals)):
        top_y = (v + yerr_hi[idx] + 0.045) if idx < 3 else (v + 0.05)
        ax2.text(bar.get_x() + bar.get_width() / 2, top_y, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.tight_layout(pad=1.3)
    fig.savefig(PAPER_DIR / "fig1_architecture_and_ablations.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1), gridspec_kw={"width_ratios": [1.0, 1.15]})
    st = data["stress_and_ood_suite"]
    rc = st["risk_coverage_curve"]
    win = data["mnist_60k_10k"]["winner_frozen_eval"]

    cov = [100.0 * r["mnist_cov"] for r in rc]
    m_err = [100.0 * r["mnist_err"] for r in rc]
    u_acc = [100.0 * r["usps_acc"] for r in rc]

    ax1.plot(cov, m_err, "-o", color="#0b5394", lw=2.0, markersize=4.5, label="MNIST Selective Error (%)")
    ax1.axvline(100.0 * win["ltt_coverage"], color="#1e8449", linestyle="--", lw=1.4,
                label=f"LTT Gate ({100*win['ltt_coverage']:.1f}% cov, {100*(1-win['ltt_accepted_acc']):.3f}% err)")
    ax1.set_xlabel("MNIST Coverage (%)")
    ax1.set_ylabel("MNIST Selective Error Rate (%)", color="#0b5394")
    ax1.tick_params(axis="y", labelcolor="#0b5394")
    ax1.set_xlim(62, 102)
    ax1.set_ylim(0, max(m_err) * 1.48)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.set_title("(a) Risk-Coverage & Cross-Domain USPS Transfer")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(cov, u_acc, "-s", color="#d35400", lw=1.8, markersize=4.0, label="USPS Zero-Shot Acc (%)")
    ax1_r.set_ylabel("USPS Accepted Accuracy (%)", color="#d35400")
    ax1_r.tick_params(axis="y", labelcolor="#d35400")
    ax1_r.set_ylim(94.4, 101.6)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, framealpha=0.95, fontsize=7.5)

    domains = [
        ("MNIST\n10k ID", st["mnist_10k"]["gate_acceptance"], "#0b5394"),
        ("USPS\n2,007", st["usps_2007_zero_shot"]["gate_acceptance"], "#2e86c1"),
        ("Print 0–9\n10 fonts", st["printed_digits_10fonts"]["gate_acceptance"], "#2874a6"),
        ("2-Row\nErased", st["mnist_2row_erased_all"]["gate_acceptance"], "#5dade2"),
        ("Print A–Z\nOOD", st["printed_capitals_10fonts_ood"]["gate_acceptance"], "#e67e22"),
        ("KMNIST\nOOD", st["kmnist_10k_ood"]["gate_acceptance"], "#c0392b"),
        ("Fashion\nOOD", st["fashion_mnist_10k_ood"]["gate_acceptance"], "#922b21"),
        ("Uniform\nNoise", st["uniform_noise_ood"]["gate_acceptance"], "#641e16"),
    ]
    x2 = np.arange(len(domains))
    vals2 = [100.0 * d[1] for d in domains]
    cols2 = [d[2] for d in domains]
    b_d = ax2.bar(x2, vals2, color=cols2, width=0.60, edgecolor="white", linewidth=0.7)
    ax2.axvline(3.5, color="#333333", linestyle=":", lw=1.2)
    ax2.text(1.5, 104.5, "Digits (Want High Accept)", ha="center", fontsize=8.0, color="#0b5394", fontweight="bold")
    ax2.text(5.5, 104.5, "OOD (Want Low Accept)", ha="center", fontsize=8.0, color="#922b21", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[0] for d in domains], fontsize=7.5)
    ax2.set_ylabel("Gate Acceptance Rate (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) Frozen Gate Across 8 Real & Synthetic Domains")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v in zip(b_d, vals2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6)

    fig.tight_layout(pad=1.3)
    fig.savefig(PAPER_DIR / "fig2_risk_coverage_and_ood.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.1))
    aud = data["embedded_c99_audit"]
    win = data["mnist_60k_10k"]["winner_frozen_eval"]
    cont = data["continual_learning_04_to_59"]

    mem_labels = [
        "Prior Stack +\nUnpacked W",
        "Zebra-Core\nSRAM Workspace",
        "Packed Model\n(S1 + 180 B S2)",
        "Compiled .text\n(-Os, 0 div/flt)",
    ]
    mem_kib = [
        593.0 + 30.0,
        aud["workspace_bytes"] / 1024.0,
        win["total_packed_bytes"] / 1024.0,
        aud["infer_os_text_bytes"] / 1024.0,
    ]
    mem_cols = ["#c0392b", "#1e8449", "#0b5394", "#5b9bd5"]
    x1 = np.arange(len(mem_labels))
    b1 = ax1.bar(x1, mem_kib, color=mem_cols, width=0.54, edgecolor="white", linewidth=0.8)
    ax1.set_yscale("log")
    ax1.axhline(16.0, color="#1e8449", linestyle="--", lw=1.1, alpha=0.85, label="16 KiB MCU SRAM Target")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(mem_labels, fontsize=8.0)
    ax1.set_ylabel("Memory Footprint (KiB, log scale)")
    ax1.set_ylim(2, 1800)
    ax1.set_title("(a) Embedded Memory & Binary Footprint (61× SRAM Cut)")
    ax1.grid(axis="y", which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0)
    for bar, v in zip(b1, mem_kib):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.2f} KiB", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    cats = ["Old Classes\n(0–4)", "New Classes\n(5–9)", "Joint 10-Class\n(0–9)"]
    iso_vals = [100.0 * cont["isolated_slot_a_04_after"], 100.0 * cont["isolated_slot_b_59"],
                100.0 * (0.5139 * cont["isolated_slot_a_04_after"] + 0.4861 * cont["isolated_slot_b_59"])]
    raw_vals = [100.0 * cont["blind_unnormalized_04_acc"], 100.0 * cont["blind_unnormalized_59_acc"],
                100.0 * cont["blind_unnormalized_joint_10_acc"]]
    cal_vals = [100.0 * cont["blind_calibrated_04_acc"], 100.0 * cont["blind_calibrated_59_acc"],
                100.0 * cont["blind_calibrated_joint_10_acc"]]

    x2 = np.arange(len(cats))
    w = 0.25
    b_iso = ax2.bar(x2 - w, iso_vals, width=w, color="#0b5394", label="Isolated Slots (0.00 pp forget)")
    b_raw = ax2.bar(x2, raw_vals, width=w, color="#e67e22", label="Blind Unnormalized Margin")
    b_cal = ax2.bar(x2 + w, cal_vals, width=w, color="#1e8449", label="Blind Training-Calibrated")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("MNIST Test Accuracy (%)")
    ax2.set_ylim(90.5, 103.6)
    ax2.set_title("(b) Zero-Replay Continual Learning (0–4 → 5–9)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.6, frameon=True, framealpha=0.94)
    for bars in (b_iso, b_raw, b_cal):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.16, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)

    fig.tight_layout(pad=1.3)
    fig.savefig(PAPER_DIR / "fig3_embedded_sram_and_continual.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 generate_figures.py <results.json>")
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    _setup_style()
    make_fig1(data)
    make_fig2(data)
    make_fig3(data)
    print("Generated polished fig1, fig2, fig3 vector PDFs cleanly in", PAPER_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
