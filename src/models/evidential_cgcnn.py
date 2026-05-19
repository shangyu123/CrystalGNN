"""Evidential CGCNN — Deep Evidential Regression for crystal property prediction.

Instead of predicting a single value, this model outputs the four parameters of a
Normal-Inverse-Gamma (NIG) distribution:
    γ  — predicted mean (epistemic center)
    ν  — virtual observation count (> 0)
    α  — NIG shape parameter (> 1)
    β  — NIG scale parameter (> 0)

The predictive uncertainty is then:
    aleatoric  (data noise)   = β / (α - 1)          # irreducible
    epistemic  (model unsure) = β / (ν * (α - 1))    # reducible with more data

Reference:
    Amini et al., "Deep Evidential Regression", NeurIPS 2020.
    https://arxiv.org/abs/1910.02600
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool
from torch_geometric.utils import scatter
from typing import Optional, Tuple

from .cgcnn import CGCNNConv


class EvidentialHead(nn.Module):
    """Output head that predicts NIG distribution parameters.

    Takes a graph-level representation and outputs (γ, ν, α, β).
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_gamma = nn.Linear(hidden_dim, 1)   # predicted mean
        self.fc_nu    = nn.Linear(hidden_dim, 1)   # virtual obs count
        self.fc_alpha = nn.Linear(hidden_dim, 1)   # shape
        self.fc_beta  = nn.Linear(hidden_dim, 1)   # scale

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """Return (γ, ν, α, β), each shape [B, 1]."""
        h = F.relu(self.fc1(h))
        gamma = self.fc_gamma(h)                          # unbounded
        nu    = F.softplus(self.fc_nu(h)) + 1e-6         # > 0
        alpha = F.softplus(self.fc_alpha(h)) + 1.0 + 1e-6  # > 1 (required by NIG)
        beta  = F.softplus(self.fc_beta(h)) + 1e-6       # > 0
        return gamma, nu, alpha, beta


class EvidentialCGCNN(nn.Module):
    """CGCNN backbone + Evidential output head.

    Shares the same conv stack as the original CGCNN, only replaces
    the readout with a 4-output EvidentialHead.

    Parameters
    ----------
    node_dim, edge_dim, hidden_dim, num_layers, pooling
        Same as CGCNN.
    """

    def __init__(
        self,
        node_dim: int = 119,
        edge_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 4,
        output_dim: int = 1,   # ignored (kept for API compatibility)
        pooling: str = "mean",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pooling = pooling

        self.atom_embedding = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList(
            [CGCNNConv(hidden_dim, edge_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.evidential_head = EvidentialHead(hidden_dim)

    # ------------------------------------------------------------------ #
    #  Forward                                                             #
    # ------------------------------------------------------------------ #

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        num_atoms: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (γ, ν, α, β) each shaped [B, 1]."""
        h = self.atom_embedding(x)
        for conv in self.convs:
            h = conv(h, edge_index, edge_attr)

        if batch is not None:
            if self.pooling == "mean":
                g = global_mean_pool(h, batch)
            elif self.pooling == "sum":
                g = scatter(h, batch, dim=0, reduce="sum")
            else:
                g = global_max_pool(h, batch)
        else:
            g = h.mean(dim=0, keepdim=True)

        return self.evidential_head(g)

    # ------------------------------------------------------------------ #
    #  Uncertainty decomposition helpers                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def predict_with_uncertainty(
        gamma: torch.Tensor,
        nu: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decompose NIG parameters into mean + uncertainty estimates.

        Returns
        -------
        mean         : predicted property value γ
        aleatoric    : β / (α - 1)          — data noise
        epistemic    : β / (ν * (α - 1))    — model uncertainty
        """
        mean = gamma
        var_aleatoric = beta / (alpha - 1)
        var_epistemic = beta / (nu * (alpha - 1))
        return mean, var_aleatoric, var_epistemic

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
