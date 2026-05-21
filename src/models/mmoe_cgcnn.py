"""MMoE-CGCNN: Multi-gate Mixture-of-Experts for Crystal Property Prediction.

Architecture (Ma et al., KDD 2018):
  Shared CGCNN backbone → graph_repr [batch, hidden_dim]
         │
    ┌────┴────┐
    │ Experts  │  K=4 experts, each: Linear(hidden→hidden) → ReLU
    └────┬────┘
         │ expert_outs [batch, K, hidden]
         │
  ┌──────┼──────┐
  │      │      │
gate_e  gate_g  gate_m  ← per-task softmax gates
  │      │      │
  ▼      ▼      ▼
 repr_e repr_g repr_m   ← task-specific weighted expert combination
  │      │      │
  ▼      ▼      ▼
e_form  gap  is_metal   ← task-specific heads
(reg)  (reg)  (class)

This isolates task-specific feature extraction: each task learns
which experts to "borrow" from, preventing negative transfer.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.utils import scatter
from typing import Optional

from .cgcnn import CGCNNConv


class MMoECGCNN(nn.Module):
    """MMoE CGCNN with per-task gating over shared experts.

    Parameters
    ----------
    node_dim : int
        Input atom feature dimension.
    edge_dim : int
        Edge feature dimension.
    hidden_dim : int
        Hidden dimension for backbone, experts, and task heads.
    num_layers : int
        Number of CGCNN convolution layers (shared).
    num_experts : int
        Number of shared experts (default: 4).
    pooling : str
        Graph readout: "mean", "sum", or "max".
    """

    def __init__(
        self,
        node_dim: int = 119,
        edge_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_experts: int = 4,
        pooling: str = "mean",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.pooling = pooling

        # ── Shared CGCNN backbone ──
        self.atom_embedding = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(CGCNNConv(hidden_dim, edge_dim, hidden_dim))

        # ── Experts (K=4, each: hidden → hidden → ReLU) ──
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            for _ in range(num_experts)
        ])

        # ── Per-task softmax gates ──
        self.gate_e = nn.Sequential(
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1),
        )
        self.gate_g = nn.Sequential(
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1),
        )
        self.gate_m = nn.Sequential(
            nn.Linear(hidden_dim, num_experts),
            nn.Softmax(dim=-1),
        )

        # ── Task-specific heads ──
        self.e_form_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )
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

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear) and not isinstance(m, nn.modules.activation.Softmax):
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
        """Forward pass — returns (e_form, gap, is_metal) logits."""
        h = self.atom_embedding(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)

        # Graph-level pooling → shared representation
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
        # graph_repr: [N, hidden_dim]

        # Expert outputs: [N, num_experts, hidden_dim]
        expert_outs = torch.stack([e(graph_repr) for e in self.experts], dim=1)

        # Per-task gating
        gate_e = self.gate_e(graph_repr).unsqueeze(-1)  # [N, K, 1]
        gate_g = self.gate_g(graph_repr).unsqueeze(-1)
        gate_m = self.gate_m(graph_repr).unsqueeze(-1)

        # Weighted combination: [N, hidden_dim] each
        repr_e = (gate_e * expert_outs).sum(dim=1)
        repr_g = (gate_g * expert_outs).sum(dim=1)
        repr_m = (gate_m * expert_outs).sum(dim=1)

        e_form = self.e_form_head(repr_e).squeeze(-1)
        gap = self.gap_head(repr_g).squeeze(-1)
        is_metal = self.is_metal_head(repr_m).squeeze(-1)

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
        """Balanced fixed-weight loss (same as multi-task head experiment)."""
        t_e = target_e_form
        p_e = pred_e_form
        if per_atom and num_atoms is not None:
            t_e = t_e / num_atoms
            p_e = p_e / num_atoms

        loss_e = F.l1_loss(p_e, t_e, reduction="mean")
        loss_g = F.l1_loss(pred_gap, target_gap, reduction="mean")
        loss_c = F.binary_cross_entropy_with_logits(
            pred_is_metal, target_is_metal, reduction="mean"
        )
        task_losses = torch.stack([loss_e, loss_g, loss_c])

        # Balanced fixed weights (gap + metal dominate backbone gradients)
        task_weights = torch.tensor(
            [0.5, 1.0, 1.0], device=task_losses.device
        )
        total_loss = (task_weights * task_losses).sum()

        return total_loss, task_losses.detach(), task_weights

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_gate_weights(self, x, edge_index, edge_attr, batch=None):
        """Return per-task gate distributions for analysis (used after training)."""
        h = self.atom_embedding(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)
        if batch is not None:
            graph_repr = global_mean_pool(h, batch)
        else:
            graph_repr = h.mean(dim=0, keepdim=True)

        return {
            "e_form": self.gate_e(graph_repr).detach().cpu().numpy(),
            "gap": self.gate_g(graph_repr).detach().cpu().numpy(),
            "is_metal": self.gate_m(graph_repr).detach().cpu().numpy(),
        }
