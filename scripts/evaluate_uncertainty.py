"""Uncertainty visualization for Evidential CGCNN predictions.

Loads predictions saved by train_evidential.py and generates:
  1. Predicted vs Actual scatter (colored by epistemic uncertainty)
  2. Error vs Uncertainty calibration plot
  3. Uncertainty histogram (aleatoric vs epistemic)
  4. Sorted reliability diagram (how often high-confidence = lower error)

Usage
-----
  cd D:/ZZK/Documents/WorkBuddy/Claw/CrystalGNN

  python scripts/evaluate_uncertainty.py \\
      --npz checkpoints/matbench_mp_e_form_evidential_cgcnn_best_predictions.npz \\
      --task matbench_mp_e_form \\
      --out_dir figures/uncertainty
"""

from __future__ import annotations

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz",  type=str,
                   default="checkpoints/matbench_mp_e_form_evidential_cgcnn_best_predictions.npz",
                   help="Path to predictions .npz from train_evidential.py")
    p.add_argument("--task", type=str, default="matbench_mp_e_form")
    p.add_argument("--out_dir", type=str, default="figures/uncertainty")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting helpers
# ─────────────────────────────────────────────────────────────────────────────

UNITS = {
    "matbench_mp_e_form": "eV/atom",
    "matbench_mp_gap":    "eV",
    "matbench_phonons":   "THz",
    "matbench_dielectric": "(unitless)",
}


def fig1_scatter_uncertainty(y_true, y_pred, y_epist, task, out_dir):
    """Scatter plot: Predicted vs Actual, points colored by epistemic uncertainty."""
    unit = UNITS.get(task, "")
    lo, hi = y_true.min(), y_true.max()
    pad = (hi - lo) * 0.05

    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(y_true, y_pred, c=y_epist, cmap="plasma",
                    alpha=0.4, s=6, rasterized=True)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.2, label="y = x")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Epistemic uncertainty", fontsize=11)

    # stats
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r2   = float(1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2))

    ax.set_xlabel(f"DFT ({unit})", fontsize=13)
    ax.set_ylabel(f"Predicted ({unit})", fontsize=13)
    ax.set_title(f"{task}\nMAE={mae:.4f}  R²={r2:.3f}", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    path = os.path.join(out_dir, "scatter_uncertainty.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def fig2_error_vs_uncertainty(y_true, y_pred, y_aleat, y_epist, out_dir):
    """Calibration: absolute error vs total predicted uncertainty."""
    error = np.abs(y_true - y_pred)
    total_unc = np.sqrt(np.clip(y_aleat + y_epist, 0, None))  # std-like

    # Pearson correlation
    r, p = stats.pearsonr(total_unc, error)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: scatter
    ax = axes[0]
    ax.scatter(total_unc, error, alpha=0.25, s=5, rasterized=True, color="#3a86ff")
    # fit line
    m, b = np.polyfit(total_unc, error, 1)
    x_fit = np.linspace(total_unc.min(), total_unc.max(), 100)
    ax.plot(x_fit, m * x_fit + b, "r-", lw=1.5)
    ax.set_xlabel("Predicted uncertainty (√(aleat + epist))", fontsize=11)
    ax.set_ylabel("Absolute error", fontsize=11)
    ax.set_title(f"Error vs Uncertainty\n(Pearson r={r:.3f}, p={p:.2e})", fontsize=11)
    ax.grid(True, alpha=0.3)

    # Right: binned reliability
    ax2 = axes[1]
    n_bins = 10
    quantiles = np.quantile(total_unc, np.linspace(0, 1, n_bins + 1))
    bin_centers, bin_errors = [], []
    for i in range(n_bins):
        mask = (total_unc >= quantiles[i]) & (total_unc < quantiles[i + 1])
        if mask.sum() > 0:
            bin_centers.append((quantiles[i] + quantiles[i + 1]) / 2)
            bin_errors.append(np.mean(error[mask]))
    ax2.plot(bin_centers, bin_errors, "o-", color="#ff6b35", lw=2, ms=7)
    ax2.set_xlabel("Mean uncertainty (binned)", fontsize=11)
    ax2.set_ylabel("Mean absolute error (bin)", fontsize=11)
    ax2.set_title("Reliability diagram\n(higher uncertainty → higher error?)", fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "calibration.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def fig3_uncertainty_histogram(y_aleat, y_epist, out_dir):
    """Stacked histogram of aleatoric vs epistemic uncertainty."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Clip extreme outliers for display
    a_clip = np.clip(y_aleat, 0, np.percentile(y_aleat, 99))
    e_clip = np.clip(y_epist, 0, np.percentile(y_epist, 99))

    for ax, data, label, color, mean_v in [
        (axes[0], a_clip, "Aleatoric (data noise)", "#ef476f", np.mean(y_aleat)),
        (axes[1], e_clip, "Epistemic (model uncertainty)", "#118ab2", np.mean(y_epist)),
    ]:
        ax.hist(data, bins=60, color=color, alpha=0.75, edgecolor="white", lw=0.4)
        ax.axvline(mean_v, color="black", ls="--", lw=1.5,
                   label=f"Mean = {mean_v:.4e}")
        ax.set_xlabel("Variance", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(label, fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Uncertainty decomposition", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "uncertainty_histogram.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def fig4_sorted_reliability(y_true, y_pred, y_epist, out_dir):
    """MAE when keeping only the N% most confident predictions."""
    # Sort by epistemic uncertainty ascending (most confident first)
    order = np.argsort(y_epist)
    error = np.abs(y_true - y_pred)
    n = len(order)

    fracs = np.linspace(0.1, 1.0, 50)
    maes = []
    for frac in fracs:
        k = max(1, int(frac * n))
        top_k = order[:k]
        maes.append(np.mean(error[top_k]))

    # Baseline: random ordering
    rand_maes = []
    rng = np.random.default_rng(0)
    for frac in fracs:
        k = max(1, int(frac * n))
        rand_idx = rng.choice(n, k, replace=False)
        rand_maes.append(np.mean(error[rand_idx]))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fracs * 100, maes,      "b-o", ms=4, lw=1.8, label="Evidential (confident-first)")
    ax.plot(fracs * 100, rand_maes, "r--",         lw=1.5, label="Random baseline")
    ax.set_xlabel("% of test samples used (most confident first)", fontsize=12)
    ax.set_ylabel("MAE", fontsize=12)
    ax.set_title("Selective Prediction: does confidence correlate with accuracy?", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, "selective_prediction.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def fig5_summary_panel(y_true, y_pred, y_aleat, y_epist, task, out_dir):
    """4-panel summary figure for presentation / README."""
    unit = UNITS.get(task, "")
    lo, hi = y_true.min(), y_true.max()
    pad = (hi - lo) * 0.04
    error = np.abs(y_true - y_pred)
    total_unc = np.sqrt(np.clip(y_aleat + y_epist, 0, None))
    r, _ = stats.pearsonr(total_unc, error)
    mae   = float(np.mean(error))
    r2    = float(1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - y_true.mean())**2))

    fig = plt.figure(figsize=(14, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.35)

    # ── Panel A: scatter ──────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    sc  = ax0.scatter(y_true, y_pred, c=y_epist, cmap="plasma",
                      alpha=0.35, s=5, rasterized=True)
    ax0.plot([lo-pad, hi+pad], [lo-pad, hi+pad], "k--", lw=1.2)
    cb = fig.colorbar(sc, ax=ax0, fraction=0.04, pad=0.03)
    cb.set_label("Epistemic unc.", fontsize=9)
    ax0.set_xlabel(f"DFT ({unit})", fontsize=10)
    ax0.set_ylabel(f"Predicted ({unit})", fontsize=10)
    ax0.set_title(f"(A) Predicted vs Actual\nMAE={mae:.4f}  R²={r2:.3f}", fontsize=10)
    ax0.set_xlim(lo-pad, hi+pad); ax0.set_ylim(lo-pad, hi+pad)
    ax0.set_aspect("equal"); ax0.grid(True, alpha=0.25)

    # ── Panel B: error vs uncertainty ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.scatter(total_unc, error, alpha=0.2, s=4, rasterized=True, color="#3a86ff")
    m, b = np.polyfit(total_unc, error, 1)
    x_fit = np.linspace(total_unc.min(), total_unc.max(), 100)
    ax1.plot(x_fit, m*x_fit+b, "r-", lw=1.5)
    ax1.set_xlabel("√(aleatoric + epistemic)", fontsize=10)
    ax1.set_ylabel("Absolute error", fontsize=10)
    ax1.set_title(f"(B) Error vs Uncertainty\nPearson r = {r:.3f}", fontsize=10)
    ax1.grid(True, alpha=0.25)

    # ── Panel C: uncertainty distributions ───────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    a99 = np.percentile(y_aleat, 99)
    e99 = np.percentile(y_epist, 99)
    ax2.hist(np.clip(y_aleat, 0, a99), bins=50, alpha=0.65, color="#ef476f", label="Aleatoric")
    ax2.hist(np.clip(y_epist, 0, e99), bins=50, alpha=0.65, color="#118ab2", label="Epistemic")
    ax2.set_xlabel("Variance", fontsize=10)
    ax2.set_ylabel("Count", fontsize=10)
    ax2.set_title("(C) Uncertainty Distributions", fontsize=10)
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.25, axis="y")

    # ── Panel D: selective prediction ─────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    order = np.argsort(y_epist)
    n = len(order)
    fracs = np.linspace(0.1, 1.0, 40)
    maes_sel = [np.mean(error[order[:max(1, int(f*n))]]) for f in fracs]
    rng = np.random.default_rng(0)
    maes_rand = [np.mean(error[rng.choice(n, max(1, int(f*n)), replace=False)]) for f in fracs]
    ax3.plot(fracs*100, maes_sel,  "b-o", ms=4, lw=1.8, label="Confident-first")
    ax3.plot(fracs*100, maes_rand, "r--",         lw=1.5, label="Random")
    ax3.set_xlabel("% samples used", fontsize=10)
    ax3.set_ylabel("MAE", fontsize=10)
    ax3.set_title("(D) Selective Prediction", fontsize=10)
    ax3.legend(fontsize=9); ax3.grid(True, alpha=0.25)

    fig.suptitle(
        f"CrystalGNN — Deep Evidential Regression\n{task}",
        fontsize=13, fontweight="bold"
    )

    path = os.path.join(out_dir, "uncertainty_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data = np.load(args.npz)
    y_true  = data["y_true"]
    y_pred  = data["y_pred"]
    y_aleat = data["y_aleatoric"]
    y_epist = data["y_epistemic"]

    print(f"Loaded {len(y_true)} test samples from {args.npz}")
    print(f"  MAE        = {np.mean(np.abs(y_true - y_pred)):.4f}")
    print(f"  R²         = {1 - np.sum((y_true-y_pred)**2)/np.sum((y_true-y_true.mean())**2):.4f}")
    print(f"  Aleatoric  = {np.mean(y_aleat):.4e}  (mean variance)")
    print(f"  Epistemic  = {np.mean(y_epist):.4e}  (mean variance)")

    fig1_scatter_uncertainty(y_true, y_pred, y_epist, args.task, args.out_dir)
    fig2_error_vs_uncertainty(y_true, y_pred, y_aleat, y_epist, args.out_dir)
    fig3_uncertainty_histogram(y_aleat, y_epist, args.out_dir)
    fig4_sorted_reliability(y_true, y_pred, y_epist, args.out_dir)
    fig5_summary_panel(y_true, y_pred, y_aleat, y_epist, args.task, args.out_dir)

    print(f"\nAll figures saved to: {args.out_dir}/")


if __name__ == "__main__":
    main()
