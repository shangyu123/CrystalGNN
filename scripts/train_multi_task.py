"""Multi-task training script for CrystalGNN.

Trains MultiTaskCGCNN with uncertainty-weighted loss on:
  - matbench_mp_e_form   (regression, per-atom)
  - matbench_mp_gap      (regression)
  - matbench_mp_is_metal (classification)

Usage
-----
  cd D:/ZZK/Documents/WorkBuddy/Claw/CrystalGNN

  # Full training (86K train / 10.6K val / 10.6K test)
  python scripts/train_multi_task.py --epochs 100

  # Quick smoke-test
  python scripts/train_multi_task.py --epochs 5 --max_samples 5000
"""

from __future__ import annotations

import os
import sys
import argparse
import time
import warnings
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.multi_task_dataset import (
    MultiTaskDataset,
    split_dataset,
    get_dataloader,
)
from src.models.multi_task_cgcnn import MultiTaskCGCNN
from src.utils import set_seed, setup_logger


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=64)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--hidden_dim",   type=int,   default=128)
    p.add_argument("--num_layers",   type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--device",       type=str,   default="auto")
    p.add_argument("--cutoff",       type=float, default=6.0)
    p.add_argument("--val_ratio",    type=float, default=0.1)
    p.add_argument("--test_ratio",   type=float, default=0.1)
    p.add_argument("--scheduler",    type=str,   default="cosine")
    p.add_argument("--max_samples",  type=int,   default=None,
                   help="Limit dataset size for quick testing")
    p.add_argument("--num_workers",  type=int,   default=0)
    p.add_argument("--log_dir",      type=str,   default="logs")
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    return p.parse_args()


def compute_metrics_regression(y_true, y_pred):
    """MAE, RMSE, R²."""
    mae = np.abs(y_true - y_pred).mean()
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
    r2 = 1 - ((y_true - y_pred) ** 2).sum() / ((y_true - y_true.mean()) ** 2).sum()
    return {"MAE": mae, "RMSE": rmse, "R²": r2}


def compute_metrics_classification(y_true_np, y_logits_np):
    """AUC, accuracy, F1."""
    y_prob = 1.0 / (1.0 + np.exp(-y_logits_np))
    y_pred = (y_prob > 0.5).astype(np.float32)
    try:
        auc = roc_auc_score(y_true_np, y_prob)
    except ValueError:
        auc = float("nan")
    acc = accuracy_score(y_true_np, y_pred)
    f1 = f1_score(y_true_np, y_pred, zero_division=0)
    return {"AUC": auc, "Accuracy": acc, "F1": f1}


def format_metrics(metrics, tag=""):
    """Format metrics dict into a log string."""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.4f}")
        else:
            parts.append(f"{k}={v}")
    return f"  {tag}: {'  |  '.join(parts)}"


def train_one_epoch(model, loader, optimizer, device, per_atom):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward
        pred_e, pred_g, pred_m = model(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch,
            num_atoms=batch.num_atoms if hasattr(batch, "num_atoms") else None,
        )

        # Targets: batch.y is [batch_size, 3]
        target_e = batch.y[:, 0]
        target_g = batch.y[:, 1]
        target_m = batch.y[:, 2]

        # Loss
        na = batch.num_atoms if hasattr(batch, "num_atoms") else None
        loss, task_losses, task_weights = model.compute_loss(
            pred_e, pred_g, pred_m,
            target_e, target_g, target_m,
            per_atom=per_atom, num_atoms=na,
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device, per_atom):
    """Evaluate on all tasks, return metrics dict + arrays for plotting."""
    model.eval()
    all_e_pred, all_e_true = [], []
    all_g_pred, all_g_true = [], []
    all_m_pred, all_m_true = [], []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = batch.to(device)
        pred_e, pred_g, pred_m = model(
            batch.x, batch.edge_index, batch.edge_attr, batch.batch,
            num_atoms=batch.num_atoms if hasattr(batch, "num_atoms") else None,
        )

        target_e = batch.y[:, 0]
        target_g = batch.y[:, 1]
        target_m = batch.y[:, 2]

        na = batch.num_atoms if hasattr(batch, "num_atoms") else None
        loss, _, _ = model.compute_loss(
            pred_e, pred_g, pred_m,
            target_e, target_g, target_m,
            per_atom=per_atom, num_atoms=na,
        )
        total_loss += loss.item()
        n_batches += 1

        # Per-atom normalisation for metrics
        if per_atom and na is not None:
            target_e = target_e / na
            pred_e = pred_e / na

        all_e_pred.append(pred_e.cpu().numpy())
        all_e_true.append(target_e.cpu().numpy())
        all_g_pred.append(pred_g.cpu().numpy())
        all_g_true.append(target_g.cpu().numpy())
        all_m_pred.append(pred_m.cpu().numpy())
        all_m_true.append(target_m.cpu().numpy())

    e_true = np.concatenate(all_e_true)
    e_pred = np.concatenate(all_e_pred)
    g_true = np.concatenate(all_g_true)
    g_pred = np.concatenate(all_g_pred)
    m_true = np.concatenate(all_m_true)
    m_pred = np.concatenate(all_m_pred)

    metrics = {}
    metrics.update({f"e_form/{k}": v for k, v in compute_metrics_regression(e_true, e_pred).items()})
    metrics.update({f"gap/{k}": v for k, v in compute_metrics_regression(g_true, g_pred).items()})
    metrics.update({f"is_metal/{k}": v for k, v in compute_metrics_classification(m_true, m_pred).items()})
    metrics["loss"] = total_loss / max(n_batches, 1)

    return metrics, (e_true, e_pred), (g_true, g_pred), (m_true, m_pred)


def main():
    args = parse_args()
    set_seed(args.seed)
    setup_logger(args.log_dir,
        f"multi_task_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device: {device}")

    # Data
    logger.info("Loading multi-task dataset (e_form + gap + is_metal)...")
    dataset = MultiTaskDataset(
        cutoff=args.cutoff, atom_features="onehot", preload=False,
    )
    if args.max_samples is not None:
        from torch.utils.data import Subset
        dataset = Subset(dataset, list(range(min(args.max_samples, len(dataset)))))
        logger.info(f"Subsampled to {len(dataset)} samples for testing.")

    # Split
    train_set, val_set, test_set = split_dataset(
        dataset, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed,
    )
    train_loader = get_dataloader(train_set, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader   = get_dataloader(val_set,   args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader  = get_dataloader(test_set,  args.batch_size, shuffle=False, num_workers=args.num_workers)

    # Model
    nf = dataset.dataset.num_atom_features if hasattr(dataset, 'dataset') else dataset.num_atom_features
    ef = dataset.dataset.num_edge_features if hasattr(dataset, 'dataset') else dataset.num_edge_features
    model = MultiTaskCGCNN(
        node_dim=nf, edge_dim=ef,
        hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        loss_mode="fixed",  # balanced fixed weights (gap:2×, metal:2×)
    ).to(device)

    logger.info(f"MultiTaskCGCNN | Params: {model.num_params:,}")
    logger.info(f"  Shared backbone: {model.e_form_head[0].in_features} → {args.hidden_dim}")
    logger.info(f"  Loss mode: {model.loss_mode}")

    # Per-atom: only for e_form
    per_atom = True  # e_form is in eV/atom, need per-atom normalisation

    # Optimiser & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    # ── Training loop ──
    best_val_score = float("inf")
    experiment_name = f"multi_task_cgcnn"
    best_ckpt_path = os.path.join(args.checkpoint_dir, f"{experiment_name}_best.pt")

    logger.info("=" * 60)
    logger.info(f"Training MultiTaskCGCNN — {args.epochs} epochs")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, device, per_atom)
        val_metrics, *_ = evaluate(model, val_loader, device, per_atom)

        epoch_time = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        # Log
        log_line = (
            f"Epoch {epoch:3d}/{args.epochs} | {epoch_time:.1f}s | LR: {lr:.2e}\n"
            f"  Train: loss={train_loss:.4f}\n"
            f"  Val:   loss={val_metrics['loss']:.4f}"
        )
        log_line += (
            f"  | e_form MAE={val_metrics['e_form/MAE']:.4f}"
            f"  R²={val_metrics['e_form/R²']:.4f}"
        )
        log_line += (
            f"  | gap MAE={val_metrics['gap/MAE']:.4f}"
            f"  R²={val_metrics['gap/R²']:.4f}"
        )
        log_line += (
            f"  | metal AUC={val_metrics['is_metal/AUC']:.4f}"
            f"  Acc={val_metrics['is_metal/Accuracy']:.4f}"
        )
        logger.info(log_line)

        # Task weights
        if model.loss_mode == "fixed":
            logger.info(f"    Task weights: e_form=0.5  gap=1.0  metal=1.0 (fixed)")
        else:
            with torch.no_grad():
                w = torch.exp(-model.log_sigma).cpu().numpy()
            logger.info(f"    Task weights: e_form={w[0]:.3f}  gap={w[1]:.3f}  metal={w[2]:.3f}")

        # Save best (by sum of normalised errors)
        val_score = (
            val_metrics["e_form/MAE"] / 0.02 +   # normalise by baseline
            val_metrics["gap/MAE"] / 0.34 +
            (1 - val_metrics["is_metal/AUC"]) / 0.1
        )
        if val_score < best_val_score:
            best_val_score = val_score
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "args": vars(args),
            }, best_ckpt_path)
            logger.info(f"  >>> Best model saved (val_score={val_score:.4f})")

        scheduler.step()

    # ── Final test evaluation ──
    logger.info("=" * 60)
    logger.info("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, (e_true, e_pred), (g_true, g_pred), (m_true, m_pred) = \
        evaluate(model, test_loader, device, per_atom)

    logger.info("Test Results:")
    logger.info(f"  E_form: MAE={test_metrics['e_form/MAE']:.4f}  R²={test_metrics['e_form/R²']:.4f}  RMSE={test_metrics['e_form/RMSE']:.4f}")
    logger.info(f"  Gap:    MAE={test_metrics['gap/MAE']:.4f}  R²={test_metrics['gap/R²']:.4f}  RMSE={test_metrics['gap/RMSE']:.4f}")
    logger.info(f"  Metal:  AUC={test_metrics['is_metal/AUC']:.4f}  Acc={test_metrics['is_metal/Accuracy']:.4f}  F1={test_metrics['is_metal/F1']:.4f}")
    logger.info(f"Checkpoint saved to: {best_ckpt_path}")

    # Save predictions
    npz_path = os.path.join(args.checkpoint_dir, f"{experiment_name}_predictions.npz")
    np.savez(npz_path,
             e_true=e_true, e_pred=e_pred,
             g_true=g_true, g_pred=g_pred,
             m_true=m_true, m_pred=m_pred)
    logger.info(f"Predictions saved to: {npz_path}")


if __name__ == "__main__":
    main()
