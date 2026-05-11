"""Evaluation metrics for material property prediction."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    accuracy_score,
    f1_score,
)
from typing import Dict, Optional


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute standard regression metrics.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
    y_pred : array-like, shape (n_samples,)

    Returns
    -------
    dict with keys: mae, rmse, r2, mape
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    # MAPE (avoid division by zero)
    mask = np.abs(y_true) > 1e-8
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = float("inf")

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute classification metrics.

    Parameters
    ----------
    y_true : array-like, shape (n_samples,)
    y_pred : array-like, shape (n_samples,) — predicted class labels
    y_prob : array-like, shape (n_samples,) — predicted probabilities (for AUC)

    Returns
    -------
    dict with keys: accuracy, f1, auc (if y_prob provided)
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="binary"),
    }

    if y_prob is not None:
        y_prob = np.array(y_prob).flatten()
        try:
            metrics["auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["auc"] = 0.0

    return metrics


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_type: str = "regression",
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute metrics based on task type.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    task_type : str
        ``"regression"`` or ``"classification"``
    y_prob : optional
        Class probabilities for AUC computation.
    """
    if task_type == "regression":
        return compute_regression_metrics(y_true, y_pred)
    elif task_type == "classification":
        y_pred_class = (y_pred >= 0.5).astype(float)
        return compute_classification_metrics(y_true, y_pred_class, y_prob)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format metrics dict into a readable string."""
    items = []
    for k, v in metrics.items():
        name = f"{prefix}/{k}" if prefix else k
        if isinstance(v, float):
            items.append(f"{name}: {v:.4f}")
        else:
            items.append(f"{name}: {v}")
    return "  |  ".join(items)
