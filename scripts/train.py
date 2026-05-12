"""Training script for CrystalGNN.

Usage:
    python scripts/train.py --task matbench_mp_e_form --model cgcnn --epochs 100
    python scripts/train.py --task matbench_mp_gap --model schnet --epochs 100
    python scripts/train.py --config configs/default.yaml
"""

from __future__ import annotations

import os
import sys
import argparse
import yaml
import time

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader as PyGDataLoader

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.matbench_dataset import MatBenchDataset, get_dataloader, split_dataset
from src.models import get_model
from src.utils import set_seed, setup_logger, TensorBoardLogger, compute_metrics, format_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train CrystalGNN models")

    # Task & Model
    parser.add_argument("--task", type=str, default="matbench_mp_e_form",
                        help="MatBench task name")
    parser.add_argument("--model", type=str, default="cgcnn",
                        choices=["cgcnn", "schnet", "dimenet"],
                        help="Model architecture")

    # Data
    parser.add_argument("--cutoff", type=float, default=6.0,
                        help="Neighbor cutoff distance (Angstroms)")
    parser.add_argument("--atom_features", type=str, default="onehot",
                        choices=["onehot", "pymatgen", "embedding"],
                        help="Atom feature strategy")
    parser.add_argument("--val_ratio", type=float, default=0.1,
                        help="Validation set ratio")
    parser.add_argument("--test_ratio", type=float, default=0.1,
                        help="Test set ratio")
    parser.add_argument("--fold", type=int, default=None,
                        help="MatBench fold number (for official benchmark)")

    # Training
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5,
                        help="Weight decay")
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "step", "none"],
                        help="LR scheduler type")
    parser.add_argument("--hidden_dim", type=int, default=128,
                        help="Model hidden dimension")
    parser.add_argument("--num_layers", type=int, default=4,
                        help="Number of GNN layers")

    # System
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (auto, cpu, cuda, cuda:0)")
    parser.add_argument("--log_dir", type=str, default="logs",
                        help="Log directory")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Checkpoint directory")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Experiment name")
    parser.add_argument("--config", type=str, default=None,
                        help="YAML config file path")

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def build_model(args, dataset: MatBenchDataset, device: torch.device) -> nn.Module:
    """Build model with proper dimensions."""
    node_dim = dataset.num_atom_features
    edge_dim = dataset.num_edge_features
    task_type = dataset.task_type
    output_dim = 1  # binary classification (BCE) or regression

    model_kwargs = dict(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        output_dim=output_dim,
    )
    model = get_model(args.model, **model_kwargs)
    model = model.to(device)

    total_params = model.num_params
    from loguru import logger
    logger.info(
        f"Model: {args.model} | Params: {total_params:,} | "
        f"Node dim: {node_dim} | Edge dim: {edge_dim}"
    )
    return model


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    task_type: str = "regression",
    per_atom_target: bool = False,
) -> dict:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    all_targets = []
    all_preds = []

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward
        out = model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )

        target = batch.y.to(device)
        if task_type == "regression":
            target = target.unsqueeze(-1) if target.dim() == 1 else target
            if per_atom_target:
                # Per-atom properties (e.g. formation energy eV/atom)
                num_atoms = batch.num_atoms.float().to(device).unsqueeze(-1)
                out_norm = out.squeeze(-1) / num_atoms.squeeze(-1)
                target_norm = target.squeeze(-1) / num_atoms.squeeze(-1)
            else:
                # Bulk properties (e.g. band gap eV)
                out_norm = out.squeeze(-1)
                target_norm = target.squeeze(-1)
        else:
            # Classification
            out_norm = torch.sigmoid(out.squeeze(-1))
            target_norm = target.squeeze(-1)

        loss = criterion(out_norm, target_norm)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        all_targets.extend(target_norm.detach().cpu().numpy())
        all_preds.extend(out_norm.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_prob = np.array(all_preds) if task_type == "classification" else None
    metrics = compute_metrics(np.array(all_targets), np.array(all_preds), task_type, y_prob=y_prob)

    return {"loss": avg_loss, **metrics}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    task_type: str = "regression",
    per_atom_target: bool = False,
) -> dict:
    """Evaluate model."""
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_preds = []

    for batch in loader:
        batch = batch.to(device)
        out = model(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )

        target = batch.y.to(device)
        if task_type == "regression":
            target = target.unsqueeze(-1) if target.dim() == 1 else target
            if per_atom_target:
                num_atoms = batch.num_atoms.float().to(device).unsqueeze(-1)
                out_norm = out.squeeze(-1) / num_atoms.squeeze(-1)
                target_norm = target.squeeze(-1) / num_atoms.squeeze(-1)
            else:
                out_norm = out.squeeze(-1)
                target_norm = target.squeeze(-1)
        else:
            out_norm = torch.sigmoid(out.squeeze(-1))
            target_norm = target.squeeze(-1)

        loss = criterion(out_norm, target_norm)
        total_loss += loss.item() * batch.num_graphs
        all_targets.extend(target_norm.cpu().numpy())
        all_preds.extend(out_norm.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_prob = np.array(all_preds) if task_type == "classification" else None
    metrics = compute_metrics(np.array(all_targets), np.array(all_preds), task_type, y_prob=y_prob)

    return {"loss": avg_loss, **metrics}


def main():
    args = parse_args()
    from loguru import logger

    # Load config file if provided (overrides CLI args)
    if args.config:
        cfg = load_config(args.config)
        for key, value in cfg.get("training", {}).items():
            if hasattr(args, key) and value is not None:
                setattr(args, key, value)
        for key, value in cfg.get("data", {}).items():
            if hasattr(args, key) and value is not None:
                setattr(args, key, value)
        for key, value in cfg.get("model", {}).items():
            if hasattr(args, key) and value is not None:
                setattr(args, key, value)

    # Setup
    set_seed(args.seed)
    experiment_name = args.experiment_name or f"{args.task}_{args.model}"
    setup_logger(args.log_dir, experiment_name)
    tb_logger = TensorBoardLogger(args.log_dir, experiment_name)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device: {device}")

    # Load dataset
    logger.info(f"Loading MatBench task: {args.task}")
    dataset = MatBenchDataset(
        task_name=args.task,
        cutoff=args.cutoff,
        atom_features=args.atom_features,
        preload=False,
    )

    # Split dataset
    train_set, val_set, test_set = split_dataset(
        dataset,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_loader = get_dataloader(
        train_set, args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = get_dataloader(
        val_set, args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = get_dataloader(
        test_set, args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    # Build model
    model = build_model(args, dataset, device)

    # Loss
    if dataset.task_type == "regression":
        criterion = nn.MSELoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Scheduler
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = None

    # Log hyperparameters
    tb_logger.log_hyperparams({
        "model": args.model,
        "task": args.task,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "dataset_size": len(dataset),
        "num_params": model.num_params,
    })

    # Training loop
    best_val_score = float("inf") if dataset.task_type == "regression" else float("-inf")
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.checkpoint_dir, f"{experiment_name}_best.pt")

    logger.info("=" * 60)
    logger.info(f"Training {args.model} on {args.task}")
    logger.info(f"Epochs: {args.epochs} | LR: {args.lr} | Batch: {args.batch_size}")
    logger.info("=" * 60)

    # Determine if target is per-atom (formation energy) or bulk property
    per_atom_tasks = ["e_form", "perovskites", "glass"]
    per_atom_target = any(t in args.task for t in per_atom_tasks)
    logger.info(f"Per-atom normalization: {per_atom_target}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, dataset.task_type, per_atom_target
        )

        # Validate
        val_metrics = evaluate(
            model, val_loader, criterion, device, dataset.task_type, per_atom_target
        )

        # Update scheduler
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        elapsed = time.time() - t0

        # Log
        tb_logger.log_scalars("train", train_metrics, epoch)
        tb_logger.log_scalars("val", val_metrics, epoch)
        tb_logger.log_scalar("lr", current_lr, epoch)

        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Time: {elapsed:.1f}s | LR: {current_lr:.2e}\n"
            f"  Train: {format_metrics(train_metrics, 'train')}\n"
            f"  Val:   {format_metrics(val_metrics, 'val')}"
        )

        # Save best model
        val_key = "MAE" if dataset.task_type == "regression" else "auc"
        val_score = val_metrics.get(val_key, float("inf") if dataset.task_type == "regression" else float("-inf"))

        if (dataset.task_type == "regression" and val_score < best_val_score) or \
           (dataset.task_type == "classification" and val_score > best_val_score):
            best_val_score = val_score
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "args": vars(args),
            }, best_ckpt_path)
            logger.info(f"  >>> Best model saved (val {val_key}={val_score:.4f})")

    # ── Final evaluation on test set ────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Loading best model for test evaluation...")
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, criterion, device, dataset.task_type, per_atom_target)

    logger.info(f"Test Results: {format_metrics(test_metrics, 'test')}")
    logger.info(f"Checkpoint saved to: {best_ckpt_path}")

    # Log final
    tb_logger.log_scalars("test", test_metrics, args.epochs)
    tb_logger.flush()
    tb_logger.close()

    return test_metrics


if __name__ == "__main__":
    main()
