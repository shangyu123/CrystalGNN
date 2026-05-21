"""Multi-Task CGCNN: shared backbone with 3 task-specific heads.

Predicts formation energy (regression), band gap (regression),
and metal/insulator classification simultaneously.

Two loss modes:
  - "uncertainty": Kendall & Gal 2018 uncertainty-weighted loss (learned weights)
  - "fixed":       Baseline-normalised fixed weights. Gap/metal get 2× weight
                   to compensate for e_form's naturally smaller loss scale.

Architecture:
  Shared CGCNN backbone (4 conv layers + pooling)
           │
      ┌────┴────┐
      │ Shared  │  graph_repr [batch_size, hidden_dim]
      └────┬────┘
           │
    ┌──────┼──────┐
    │      │      │
  e_form  gap  is_metal
  (reg)  (reg)  (class)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.utils import scatter
from typing import Optional

from .cgcnn import CGCNNConv


class MultiTaskCGCNN(nn.Module):
    """Multi-task CGCNN with configurable loss weighting.

    Parameters
    ----------
    node_dim : int
        Input atom feature dimension.
    edge_dim : int
        Edge (bond) feature dimension.
    hidden_dim : int
        Hidden dimension for conv layers and task heads.
    num_layers : int
        Number of CGCNN convolution layers (shared).
    pooling : str
        Graph readout: "mean", "sum", or "max".
    loss_mode : str
        "uncertainty" or "fixed" (recommended for balanced training).
    """

    def __init__(
        self,
        node_dim: int = 119,
        edge_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 4,
        pooling: str = "mean",
        loss_mode: str = "fixed",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pooling = pooling
        self.loss_mode = loss_mode

        # ── Shared CGCNN backbone ──
        self.atom_embedding = nn.Linear(node_dim, hidden_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(CGCNNConv(hidden_dim, edge_dim, hidden_dim))

        # ── Task-specific heads ──
        self.e_form_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
        # Gap gets wider head (128→256→1) to extract electronic structure info
        self.gap_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
        )
        self.is_metal_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

        # ── Uncertainty weighting (Kendall & Gal, 2018) ──
        self.log_sigma = nn.Parameter(torch.zeros(3))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        num_atoms: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass — returns (e_form, gap, is_metal) logits.

        Returns
        -------
        e_form:   raw total formation energy (no per-atom division)
        gap:      raw band gap
        is_metal: logits (before sigmoid)
        """
        h = self.atom_embedding(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)

        # Graph-level pooling
        if batch is not None:
            if self.pooling == "mean":
                graph_repr = global_mean_pool(h, batch)
            elif self.pooling == "sum":
                graph_repr = scatter(h, batch, dim=0, reduce="sum")
            elif self.pooling == "max":
                graph_repr = global_max_pool(h, batch)
            else:
                raise ValueError(f"Unknown pooling: {self.pooling}")
        else:
            graph_repr = h.mean(dim=0, keepdim=True)

        e_form = self.e_form_head(graph_repr).squeeze(-1)
        gap = self.gap_head(graph_repr).squeeze(-1)
        is_metal = self.is_metal_head(graph_repr).squeeze(-1)

        return e_form, gap, is_metal

    def compute_loss(
        self,
        pred_e_form: torch.Tensor,
        pred_gap: torch.Tensor,
        pred_is_metal: torch.Tensor,
        target_e_form: torch.Tensor,
        target_gap: torch.Tensor,
        target_is_metal: torch.Tensor,
        per_atom: bool = False,
        num_atoms: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Multi-task loss with configurable weighting mode.

        Returns
        -------
        total_loss
        task_losses : [loss_e, loss_g, loss_c]
        task_weights : [w_e, w_g, w_c]  (for logging)
        """
        # Per-atom normalisation for formation energy
        t_e = target_e_form
        p_e = pred_e_form
        if per_atom and num_atoms is not None:
            t_e = t_e / num_atoms
            p_e = p_e / num_atoms

        # Per-task losses
        loss_e = F.l1_loss(p_e, t_e, reduction="mean")
        loss_g = F.l1_loss(pred_gap, target_gap, reduction="mean")
        loss_c = F.binary_cross_entropy_with_logits(
            pred_is_metal, target_is_metal, reduction="mean"
        )
        task_losses = torch.stack([loss_e, loss_g, loss_c])

        if self.loss_mode == "fixed":
            # Fixed weights: gap and metal get 2× e_form weight
            # e_form loss is naturally ~0.01 (small), gap is ~1.17 (100× larger)
            # Without reweighting, e_form contributes <1% of total loss → ignored!
            # Fixed weights = [0.5, 1.0, 1.0] give gap+metal ≈ 80% gradient share
            task_weights = torch.tensor(
                [0.5, 1.0, 1.0], device=task_losses.device
            )
            total_loss = (task_weights * task_losses).sum()

        else:
            # Uncertainty-weighted (Kendall & Gal 2018)
            precision = torch.exp(-self.log_sigma)
            total_loss = (precision * task_losses + self.log_sigma * 0.5).sum()
            task_weights = precision.detach()

        return total_loss, task_losses.detach(), task_weights

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
