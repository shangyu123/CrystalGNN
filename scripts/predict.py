"""Inference script for trained CrystalGNN models.

Usage:
    python scripts/predict.py --checkpoint checkpoints/matbench_mp_e_form_cgcnn_best.pt \
        --task matbench_mp_e_form --model cgcnn
"""

from __future__ import annotations

import os
import sys
import argparse
import json

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data.matbench_dataset import MatBenchDataset, get_dataloader
from src.models import get_model
from src.utils import compute_metrics, format_metrics, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference with CrystalGNN")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--task", type=str, default=None,
                        help="MatBench task name (overrides checkpoint config)")
    parser.add_argument("--model", type=str, default=None,
                        choices=["cgcnn", "schnet", "dimenet"],
                        help="Model name (overrides checkpoint config)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save prediction results (JSON)")
    args = parser.parse_args()
    return args


def main():
    from loguru import logger
    args = parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    logger.info(f"Device: {device}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_args = ckpt.get("args", {})
    model_name = args.model or saved_args.get("model", "cgcnn")
    task_name = args.task or saved_args.get("task", "matbench_mp_e_form")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Task: {task_name} | Model: {model_name}")

    set_seed(saved_args.get("seed", 42))

    # Load dataset
    dataset = MatBenchDataset(
        task_name=task_name,
        cutoff=saved_args.get("cutoff", 6.0),
        atom_features=saved_args.get("atom_features", "onehot"),
        preload=True,
    )

    # Build model
    node_dim = dataset.num_atom_features
    edge_dim = dataset.num_edge_features
    output_dim = 1 if dataset.task_type == "regression" else 2

    model = get_model(model_name)(
        node_dim=node_dim,
        edge_dim=edge_dim,
        hidden_dim=saved_args.get("hidden_dim", 128),
        num_layers=saved_args.get("num_layers", 4),
        output_dim=output_dim,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    logger.info(f"Model loaded. Params: {model.num_params:,}")

    # Run inference
    loader = get_dataloader(dataset, args.batch_size, shuffle=False)
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(
                x=batch.x,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
                batch=batch.batch,
            )

            if dataset.task_type == "regression":
                per_atom_tasks = ["e_form", "perovskites", "glass"]
                if any(t in task_name for t in per_atom_tasks):
                    num_atoms = batch.num_atoms.float().to(device).unsqueeze(-1)
                    out = out.squeeze(-1) / num_atoms.squeeze(-1)
                else:
                    out = out.squeeze(-1)
            else:
                out = torch.sigmoid(out.squeeze(-1))

            all_targets.extend(batch.y.cpu().numpy())
            all_preds.extend(out.cpu().numpy())

    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)

    # Compute metrics
    metrics = compute_metrics(all_targets, all_preds, dataset.task_type)
    logger.info(f"Results: {format_metrics(metrics)}")

    # Save results
    if args.output:
        results = {
            "task": task_name,
            "model": model_name,
            "checkpoint": args.checkpoint,
            "metrics": {k: float(v) for k, v in metrics.items()},
            "predictions": {
                "targets": all_targets.tolist(),
                "predicted": all_preds.tolist(),
            },
        }
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
