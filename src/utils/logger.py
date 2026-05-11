"""Logging utilities with TensorBoard support."""

from __future__ import annotations

import os
import sys
from loguru import logger
from datetime import datetime
from typing import Optional

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


def setup_logger(log_dir: str = "logs", name: str = "crystalgnn") -> list:
    """Configure loguru logger with file output.

    Parameters
    ----------
    log_dir : str
        Directory to store log files.
    name : str
        Experiment name prefix.

    Returns
    -------
    List of file sink IDs for cleanup.
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"{name}_{timestamp}.log")

    # Remove default handler
    logger.remove()

    # Console handler
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
        level="INFO",
    )

    # File handler
    logger.add(
        log_file,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} - {message}",
        level="DEBUG",
        rotation="10 MB",
        retention="30 days",
    )

    logger.info(f"Log file: {log_file}")
    return [log_file]


class TensorBoardLogger:
    """Wrapper around TensorBoard SummaryWriter."""

    def __init__(self, log_dir: str = "logs", experiment_name: str = "default"):
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = None

        if HAS_TB:
            self.writer = SummaryWriter(self.log_dir)
        else:
            logger.warning("TensorBoard not available. Install with: pip install tensorboard")

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value."""
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int):
        """Log multiple scalars under a main tag."""
        if self.writer is not None:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_hyperparams(self, param_dict: dict, metrics: Optional[dict] = None):
        """Log hyperparameters."""
        if self.writer is not None:
            from torch.utils.tensorboard.summary import hparams as tb_hparams
            # Flatten nested dicts
            flat_hparams = {}
            for k, v in param_dict.items():
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        flat_hparams[f"{k}/{kk}"] = vv
                else:
                    flat_hparams[k] = v
            self.writer.add_hparams(flat_hparams, metrics or {})

    def flush(self):
        """Flush writer to disk."""
        if self.writer is not None:
            self.writer.flush()

    def close(self):
        """Close writer."""
        if self.writer is not None:
            self.writer.close()

    def __del__(self):
        self.close()
