"""Training script for Evidential CGCNN (Deep Evidential Regression).

Trains a CGCNN backbone with an Evidential output head that predicts a
Normal-Inverse-Gamma distribution over the target property.  Each prediction
comes with decomposed aleatoric + epistemic uncertainty estimates.

Usage
-----
  cd D:/ZZK/Documents/WorkBuddy/Claw/CrystalGNN

  # Quick smoke-test (small data)
  python scripts/train_evidential.py --task matbench_mp_e_form --epochs 5 --max_samples 2000

  # Full run on formation energy
  python scripts/train_evidential.py --task matbench_mp_e_form --epochs 100

  # Any other MatBench regression task
  python scripts/train_evidential.py --task matbench_mp_gap --epochs 100

Reference
---------
  Amini et al., "Deep Evidential Regression", NeurIPS 2020.
"""

from __future__ import annotations

import os
import sys
import argparse
import time

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.matbench_dataset import MatBenchDataset, get_dataloader, split_dataset
from src.models.evidential_cgcnn import EvidentialCGCNN
from src.utils import set_seed, setup_logger, compute_metrics, format_metrics

# ─────────────────────────────────────────────────────────────────────────────
#  NIG Loss
# ─────────────────────────────────────────────────────────────────────────────

def nig_loss(
    y: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    lam: float = 0.1,
) -> torch.Tensor:
    """Normal-Inverse-Gamma negative log-likelihood + regularisation.

    Parameters
    ----------
    y     : ground-truth targets  [B]
    gamma : predicted mean        [B, 1]
    nu    : virtual obs count     [B, 1]
    alpha : NIG shape (> 1)       [B, 1]
    beta  : NIG scale (> 0)       [B, 1]
    lam   : regularisation weight (controls evidence penalty)

    Returns
    -------
    scalar loss
    """
    y = y.unsqueeze(-1)                    # [B, 1]

    two_beta  = 2.0 * beta
    two_alpha = 2.0 * alpha - 1.0

    # NIG NLL (Eq. 9 in Amini et al.)
    nll = (
        0.5 * torch.log(torch.pi / nu)
        - alpha * torch.log(two_beta)
        + (alpha + 0.5) * torch.log(nu * (y - gamma) ** 2 + two_beta)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )

    # Evidence regulariser: penalise wrong high-confidence predictions
    error = torch.abs(y - gamma)
    evidence = 2.0 * nu + alpha          # total evidence
    reg = error * evidence

    loss = (nll + lam * reg).mean()
    return loss


# ─────────────────────────────────────────────────────────────────────────────
#  Args
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task",         type=str,   default="matbench_mp_e_form")
    p.add_argument("--epochs",       type=int,   default=100)
    p.add_argument("--batch_size",   type=int,   default=64)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--hidden_dim",   type=int,   default=128)
    p.add_argument("--num_layers",   type=int,   default=4)
    p.add_argument("--lam",          type=float, default=0.1,
                   help="Evidence regularisation weight in NIG loss")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--device",       type=str,   default="auto")
    p.add_argument("--cutoff",       type=float, default=6.0)
    p.add_argument("--val_ratio",    type=float, default=0.1)
    p.add_argument("--test_ratio",   type=float, default=0.1)
    p.add_argument("--num_workers",  type=int,   default=0)
    p.add_argument("--log_dir",      type=str,   default="logs")
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    p.add_argument("--max_samples",  type=int,   default=None,
                   help="Limit dataset size for quick testing")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Train / Eval helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, device, per_atom, lam):
    model.train()
    total_loss = 0.0
    all_targets, all_means = [], []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        gamma, nu, alpha, beta = model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )

        target = batch.y.float().to(device)
        if per_atom:
            na = batch.num_atoms.float().to(device)
            target = target / na
            gamma  = gamma.squeeze(-1) / na
        else:
            target = target
            gamma  = gamma.squeeze(-1)

        nu_s    = nu.squeeze(-1)
        alpha_s = alpha.squeeze(-1)
        beta_s  = beta.squeeze(-1)

        loss = nig_loss(target, gamma, nu_s, alpha_s, beta_s, lam=lam)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        all_targets.extend(target.detach().cpu().numpy())
        all_means.extend(gamma.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(np.array(all_targets), np.array(all_means), "regression")
    return {"loss": avg_loss, **metrics}


@torch.no_grad()
def evaluate(model, loader, device, per_atom, lam):
    model.eval()
    total_loss = 0.0
    all_targets, all_means = [], []
    all_aleats, all_epists = [], []

    for batch in loader:
        batch = batch.to(device)

        gamma, nu, alpha, beta = model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )

        target = batch.y.float().to(device)
        if per_atom:
            na    = batch.num_atoms.float().to(device)
            target = target / na
            gamma  = gamma.squeeze(-1) / na
        else:
            gamma = gamma.squeeze(-1)

        nu_s    = nu.squeeze(-1)
        alpha_s = alpha.squeeze(-1)
        beta_s  = beta.squeeze(-1)

        loss = nig_loss(target, gamma, nu_s, alpha_s, beta_s, lam=lam)
        total_loss += loss.item() * batch.num_graphs

        mean, aleat, epist = EvidentialCGCNN.predict_with_uncertainty(
            gamma.unsqueeze(-1), nu, alpha, beta
        )

        all_targets.extend(target.cpu().numpy())
        all_means.extend(mean.squeeze(-1).cpu().numpy())
        all_aleats.extend(aleat.squeeze(-1).cpu().numpy())
        all_epists.extend(epist.squeeze(-1).cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(np.array(all_targets), np.array(all_means), "regression")
    return {
        "loss": avg_loss,
        **metrics,
        "aleatoric_mean": float(np.mean(all_aleats)),
        "epistemic_mean": float(np.mean(all_epists)),
    }, np.array(all_targets), np.array(all_means), np.array(all_aleats), np.array(all_epists)


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    from loguru import logger

    set_seed(args.seed)
    exp_name = f"{args.task}_evidential_cgcnn"
    setup_logger(args.log_dir, exp_name)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if args.device == "auto" else torch.device(args.device)
    logger.info(f"Device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────
    logger.info(f"Loading {args.task}...")
    dataset = MatBenchDataset(
        task_name=args.task,
        cutoff=args.cutoff,
        atom_features="onehot",
        preload=False,
    )

    # Optional: limit size for smoke-testing
    if args.max_samples and args.max_samples < len(dataset):
        import random
        random.seed(args.seed)
        indices = random.sample(range(len(dataset)), args.max_samples)
        from torch.utils.data import Subset
        dataset = Subset(dataset, indices)
        # attach task_type for compatibility
        dataset.task_type = "regression"
        logger.info(f"Using {args.max_samples} samples (smoke-test mode)")

    train_set, val_set, test_set = split_dataset(
        dataset, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    train_loader = get_dataloader(train_set, args.batch_size, shuffle=True,  num_workers=args.num_workers)
    val_loader   = get_dataloader(val_set,   args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader  = get_dataloader(test_set,  args.batch_size, shuffle=False, num_workers=args.num_workers)

    # ── Model ────────────────────────────────────────────────────────────
    base = dataset.dataset if hasattr(dataset, "dataset") else dataset
    model = EvidentialCGCNN(
        node_dim   = base.num_atom_features,
        edge_dim   = base.num_edge_features,
        hidden_dim = args.hidden_dim,
        num_layers = args.num_layers,
    ).to(device)
    logger.info(f"EvidentialCGCNN | Params: {model.num_params:,}")

    # ── Optimizer / Scheduler ────────────────────────────────────────────
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # ── Per-atom flag ────────────────────────────────────────────────────
    per_atom_tasks = ["e_form", "perovskites", "glass"]
    per_atom = any(t in args.task for t in per_atom_tasks)
    logger.info(f"Per-atom: {per_atom}")

    # ── Training loop ────────────────────────────────────────────────────
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    ckpt_path  = os.path.join(args.checkpoint_dir, f"{exp_name}_best.pt")
    best_val_mae = float("inf")

    logger.info("=" * 60)
    logger.info(f"Training EvidentialCGCNN on {args.task}")
    logger.info(f"Epochs: {args.epochs} | λ(NIG reg): {args.lam}")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_loader, optimizer, device, per_atom, args.lam)
        val_m, *_ = evaluate(model, val_loader, device, per_atom, args.lam)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} | {elapsed:.1f}s | LR: {current_lr:.2e}\n"
            f"  Train: {format_metrics(train_m, 'train')}\n"
            f"  Val:   {format_metrics(val_m,   'val')}"
        )

        if val_m["MAE"] < best_val_mae:
            best_val_mae = val_m["MAE"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": val_m,
                "args": vars(args),
            }, ckpt_path)
            logger.info(f"  >>> Best saved (val MAE={best_val_mae:.4f})")

    # ── Final test ───────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Loading best checkpoint for test evaluation...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_m, y_true, y_pred, y_aleat, y_epist = evaluate(model, test_loader, device, per_atom, args.lam)

    logger.info(f"Test: {format_metrics(test_m, 'test')}")
    logger.info(f"  Mean aleatoric σ² = {test_m['aleatoric_mean']:.4e}")
    logger.info(f"  Mean epistemic  σ² = {test_m['epistemic_mean']:.4e}")
    logger.info(f"Checkpoint: {ckpt_path}")

    # ── Save predictions for visualisation ───────────────────────────────
    npz_path = ckpt_path.replace(".pt", "_predictions.npz")
    np.savez(npz_path,
             y_true=y_true,
             y_pred=y_pred,
             y_aleatoric=y_aleat,
             y_epistemic=y_epist)
    logger.info(f"Predictions saved to: {npz_path}")

    return test_m


if __name__ == "__main__":
    main()
