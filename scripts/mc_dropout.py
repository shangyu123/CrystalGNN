"""MC Dropout Uncertainty Quantification for CGCNN.

Loads a trained CGCNN checkpoint, runs T forward passes with dropout enabled,
and computes mean prediction + uncertainty (variance) for each test sample.

Usage
-----
  cd D:/ZZK/Documents/WorkBuddy/Claw/CrystalGNN

  # Formation energy (uses best checkpoint automatically)
  python scripts/mc_dropout.py --task matbench_mp_e_form --num_samples 30

  # Custom checkpoint
  python scripts/mc_dropout.py --checkpoint path/to/model.pt --num_samples 50
"""

from __future__ import annotations

import os
import sys
import argparse
import json
import warnings

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.matbench_dataset import MatBenchDataset, get_dataloader, split_dataset
from src.models import get_model
from src.utils import set_seed, setup_logger, compute_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",  type=str, default=None,
                   help="Path to checkpoint .pt (default: auto-resolve by task)")
    p.add_argument("--task",        type=str, default="matbench_mp_e_form")
    p.add_argument("--num_samples", type=int, default=30,
                   help="Number of MC forward passes (T)")
    p.add_argument("--batch_size",  type=int, default=128)
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--device",      type=str, default="auto")
    p.add_argument("--output_dir",  type=str, default="figures/uncertainty")
    p.add_argument("--num_workers", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def mc_dropout_predict(model, loader, num_samples: int, device: torch.device, per_atom: bool = True):
    """Run MC Dropout inference over a DataLoader.

    Returns
    -------
    y_true:   np.ndarray [N]
    y_mean:   np.ndarray [N]  — mean across T samples
    y_std:    np.ndarray [N]  — std  across T samples
    """
    # Enable dropout while keeping BatchNorm in eval mode
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    all_preds = []
    all_targets = []

    for batch in loader:
        batch = batch.to(device)

        # Per-atom denominator (same for all T passes)
        na = None
        if per_atom and hasattr(batch, "num_atoms") and batch.num_atoms is not None:
            na = batch.num_atoms.cpu().numpy()
            if na.ndim > 1:
                na = na.squeeze(-1)

        # Run T forward passes for this batch
        T_preds = []
        for _ in range(num_samples):
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                        num_atoms=batch.num_atoms if hasattr(batch, "num_atoms") else None)
            out = out.cpu().numpy().squeeze(-1)  # [batch_size, 1] -> [batch_size]
            if na is not None:
                out = out / na  # Normalize pred to per-atom (same as training)
            T_preds.append(out)
        # Stack: [T, batch_size]
        T_preds = np.stack(T_preds, axis=0)

        # Collect targets — also normalize per-atom (same normalization)
        target = batch.y.detach().cpu().numpy()
        if target.ndim > 1:
            target = target.squeeze(-1)
        if na is not None:
            target = target / na

        all_preds.append(T_preds)
        all_targets.append(target)

    # [T, N]
    all_preds = np.concatenate(all_preds, axis=1)
    y_true = np.concatenate(all_targets, axis=0)
    y_mean = np.mean(all_preds, axis=0)
    y_std  = np.std(all_preds, axis=0)
    return y_true, y_mean, y_std


def get_checkpoint_path(task: str, ckpt_dir: str = "checkpoints") -> str:
    """Auto-resolve checkpoint path from task name."""
    # Map task names
    mapping = {
        "matbench_mp_e_form":   "matbench_mp_e_form_cgcnn_best.pt",
        "matbench_mp_gap":      "matbench_mp_gap_cgcnn_best.pt",
        "matbench_mp_is_metal": "matbench_mp_is_metal_cgcnn_best.pt",
        "matbench_mp_phonons":  "matbench_mp_phonons_cgcnn_best.pt",
        "matbench_mp_dielectric": "matbench_mp_dielectric_cgcnn_best.pt",
    }
    fname = mapping.get(task)
    if fname is None:
        raise ValueError(f"No auto-resolve for task '{task}'. Use --checkpoint.")
    return os.path.join(ckpt_dir, fname)


# ─────────────────────────────────────────────────────────────────────────────
#  Plotting helpers (adapted from evaluate_uncertainty.py)
# ─────────────────────────────────────────────────────────────────────────────

def plot_scatter(y_true, y_pred, y_std, save_path):
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(y_true, y_pred, c=y_std, cmap="viridis_r", alpha=0.5, s=8)
    plt.colorbar(sc, label="MC std dev (eV/atom)")
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lim, lim, "r--", lw=1, alpha=0.7)
    plt.xlabel("DFT (eV/atom)")
    plt.ylabel("Predicted (eV/atom)")
    plt.title(f"MC Dropout — Pred vs DFT\nMAE={np.abs(y_true-y_pred).mean():.4f}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_uncertainty_histogram(y_std, save_path):
    plt.figure(figsize=(6, 4))
    plt.hist(y_std, bins=80, color="steelblue", edgecolor="none", alpha=0.8)
    plt.xlabel("MC std dev (eV/atom)")
    plt.ylabel("Count")
    plt.title("MC Dropout — Uncertainty Distribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_selective_prediction(y_true, y_pred, y_std, save_path):
    """Show MAE vs fraction of kept samples when filtering by confidence."""
    idx = np.argsort(y_std)  # most confident first
    mae = np.abs(y_true - y_pred)
    sorted_mae = mae[idx]
    cumulative_mae = np.cumsum(sorted_mae) / np.arange(1, len(sorted_mae) + 1)
    baseline = mae.mean()

    fracs = np.linspace(0, 1, 100)
    curve = np.interp(fracs * len(sorted_mae), np.arange(len(sorted_mae)), cumulative_mae)

    plt.figure(figsize=(6, 4))
    plt.plot(fracs, curve, "b-", lw=2, label="Confident-first")
    plt.axhline(baseline, color="gray", ls="--", lw=1, label=f"Random (MAE={baseline:.4f})")
    plt.xlabel("Fraction of samples kept (most confident first)")
    plt.ylabel("MAE (eV/atom)")
    plt.title("Selective Prediction — High-Confidence Samples")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_calibration(y_true, y_pred, y_std, save_path):
    """Reliability diagram: bin by predicted std, show actual error within each bin."""
    n_bins = 10
    order = np.argsort(y_std)
    bins = np.array_split(order, n_bins)

    bin_std = []
    bin_mae = []
    for b in bins:
        bin_std.append(y_std[b].mean())
        bin_mae.append(np.abs(y_true[b] - y_pred[b]).mean())

    plt.figure(figsize=(5, 4))
    plt.plot(bin_std, bin_mae, "o-", color="crimson", lw=2)
    plt.xlabel("Mean predicted std dev (eV/atom)")
    plt.ylabel("Actual MAE (eV/atom)")
    plt.title("Uncertainty Calibration")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_summary(y_true, y_pred, y_std, save_dir):
    """4-panel summary figure."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # 1. Scatter
    sc = axes[0, 0].scatter(y_true, y_pred, c=y_std, cmap="viridis_r", alpha=0.5, s=6)
    plt.colorbar(sc, ax=axes[0, 0], label="MC std")
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0, 0].plot(lim, lim, "r--", lw=1, alpha=0.7)
    axes[0, 0].set_xlabel("DFT"); axes[0, 0].set_ylabel("Pred")
    axes[0, 0].set_title(f"Pred vs DFT (MAE={np.abs(y_true-y_pred).mean():.4f})")

    # 2. Histogram
    axes[0, 1].hist(y_std, bins=60, color="steelblue", edgecolor="none", alpha=0.8)
    axes[0, 1].set_xlabel("MC std"); axes[0, 1].set_ylabel("Count")
    axes[0, 1].set_title("Uncertainty Distribution")

    # 3. Calibration
    n_bins = 10
    order = np.argsort(y_std)
    bins = np.array_split(order, n_bins)
    bin_std = [y_std[b].mean() for b in bins]
    bin_mae = [np.abs(y_true[b] - y_pred[b]).mean() for b in bins]
    axes[1, 0].plot(bin_std, bin_mae, "o-", color="crimson", lw=2)
    axes[1, 0].set_xlabel("Mean predicted std")
    axes[1, 0].set_ylabel("Actual MAE")
    axes[1, 0].set_title("Calibration")
    axes[1, 0].grid(alpha=0.3)

    # 4. Selective Prediction
    idx = np.argsort(y_std)
    mae = np.abs(y_true - y_pred)
    sorted_mae = mae[idx]
    cumulative_mae = np.cumsum(sorted_mae) / np.arange(1, len(sorted_mae) + 1)
    baseline = mae.mean()
    fracs = np.linspace(0, 1, 100)
    curve = np.interp(fracs * len(sorted_mae), np.arange(len(sorted_mae)), cumulative_mae)
    axes[1, 1].plot(fracs, curve, "b-", lw=2, label="Confident-first")
    axes[1, 1].axhline(baseline, color="gray", ls="--", lw=1, label=f"Random={baseline:.4f}")
    axes[1, 1].set_xlabel("Fraction kept (confident-first)")
    axes[1, 1].set_ylabel("MAE")
    axes[1, 1].set_title("Selective Prediction")
    axes[1, 1].legend(fontsize=8)

    plt.suptitle("MC Dropout Uncertainty — 4-panel Summary", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(save_dir, "mc_dropout_summary.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    args = parse_args()
    set_seed(args.seed)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Resolve checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = get_checkpoint_path(args.task)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    print(f"Checkpoint: {ckpt_path}")

    # Load checkpoint & get config
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args_saved = ckpt.get("args", {})

    # Load model — use saved args with fallbacks for missing keys
    model = get_model(
        name=args_saved.get("model", "cgcnn"),
        hidden_dim=args_saved.get("hidden_dim", 128),
        num_layers=args_saved.get("num_layers", 4),
        output_dim=1,  # regression default
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"Model: {model.__class__.__name__} | Params: {model.num_params:,}")

    # Load dataset
    print(f"Loading {args.task}...")
    dataset = MatBenchDataset(
        task_name=args.task,
        cutoff=args_saved.get("cutoff", 6.0),
        atom_features=args_saved.get("atom_features", "onehot"),
        preload=False,  # Prevents OOM on 132K structures
    )
    _, _, test_set = split_dataset(
        dataset,
        val_ratio=args_saved.get("val_ratio", 0.1),
        test_ratio=args_saved.get("test_ratio", 0.1),
        seed=args_saved.get("seed", 42),
    )
    test_loader = get_dataloader(
        test_set,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
    )
    print(f"Test samples: {len(test_set)}")

    # Per-atom normalization (for formation energy, perovskites, glass)
    per_atom_tasks = ["e_form", "perovskites", "glass"]
    per_atom = any(t in args.task for t in per_atom_tasks)
    print(f"Per-atom normalization: {per_atom}")

    # ── Run MC Dropout ──
    print(f"\nRunning MC Dropout with T={args.num_samples} forward passes...")
    y_true, y_pred, y_std = mc_dropout_predict(model, test_loader, args.num_samples, device, per_atom)

    # Metrics
    mae = np.abs(y_true - y_pred).mean()
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
    r2 = 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()
    print(f"\n  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R²   = {r2:.4f}")
    print(f"  Mean MC std = {y_std.mean():.6f}")
    print(f"  Std  MC std = {y_std.std():.6f}")

    # Save predictions
    os.makedirs("checkpoints", exist_ok=True)
    task_short = args.task.replace("matbench_", "")
    npz_path = f"checkpoints/{task_short}_mc_dropout_predictions.npz"
    np.savez(npz_path,
             y_true=y_true, y_pred=y_pred, y_std=y_std,
             num_samples=args.num_samples)
    print(f"Predictions saved to: {npz_path}")

    # ── Generate plots ──
    os.makedirs(args.output_dir, exist_ok=True)
    print()
    plot_scatter(y_true, y_pred, y_std, os.path.join(args.output_dir, "mc_dropout_scatter.png"))
    plot_uncertainty_histogram(y_std, os.path.join(args.output_dir, "mc_dropout_histogram.png"))
    plot_selective_prediction(y_true, y_pred, y_std, os.path.join(args.output_dir, "mc_dropout_selective.png"))
    plot_calibration(y_true, y_pred, y_std, os.path.join(args.output_dir, "mc_dropout_calibration.png"))
    plot_summary(y_true, y_pred, y_std, args.output_dir)

    print(f"\nAll figures saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
