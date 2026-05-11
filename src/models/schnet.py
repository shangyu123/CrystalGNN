"""SchNet: Continuous-filter Convolutional Neural Network for crystal structures.

Reference: Schütt et al., "SchNet: A continuous-filter convolutional neural network
for modeling quantum interactions", NeurIPS 2017.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, SchNet as PyG_SchNet
from typing import Optional


class GaussianSmearing(nn.Module):
    """Gaussian radial basis function expansion of distances."""

    def __init__(self, cutoff: float = 5.0, num_rbf: int = 50):
        super().__init__()
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.register_buffer(
            "centers", torch.linspace(0, cutoff, num_rbf)
        )
        self.register_buffer(
            "gamma", torch.tensor(10.0 / num_rbf)
        )

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """Expand scalar distances to RBF features.

        Args:
            distances: [num_pairs] interatomic distances
        Returns:
            [num_pairs, num_rbf] RBF features
        """
        d = distances.unsqueeze(-1)
        return torch.exp(-self.gamma * (d - self.centers) ** 2)


class SchNetInteraction(nn.Module):
    """SchNet continuous-filter interaction block."""

    def __init__(self, hidden_dim: int, num_rbf: int, cutoff: float = 5.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_rbf = num_rbf

        # Distance filter network
        self.filter_net = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Atom-wise update
        self.atom_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.ln = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        rbf: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """One interaction block.

        Args:
            h: Node embeddings [num_atoms, hidden_dim]
            rbf: RBF-expanded edge distances [num_edges, num_rbf]
            edge_index: [2, num_edges]

        Returns:
            Updated node embeddings [num_atoms, hidden_dim]
        """
        # Compute filters
        W = self.filter_net(rbf)  # [E, hidden_dim]

        # Gather neighbor features
        row, col = edge_index
        h_neighbors = h[col]  # [E, hidden_dim]

        # Apply filter
        filtered = h_neighbors * W  # [E, hidden_dim]

        # Aggregate
        from torch_geometric.utils import scatter
        aggregated = scatter(filtered, row, dim=0, reduce="sum", dim_size=h.size(0))

        # Update
        V = self.atom_net(aggregated)
        out = self.ln(h + V)
        return out


class ShiftedSoftplus(nn.Module):
    """Shifted softplus activation: ln(1 + e^x) - ln(2) ≈ max(0, x) for large x."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softplus(x) - math.log(2.0)


class SchNet(nn.Module):
    """SchNet for crystal property prediction.

    Parameters
    ----------
    node_dim : int
        Input atom feature dimension.
    hidden_dim : int
        Hidden dimension for embeddings and filters.
    num_layers : int
        Number of interaction blocks.
    num_rbf : int
        Number of radial basis functions.
    cutoff : float
        Neighbor distance cutoff.
    output_dim : int
        Output dimension.
    """

    def __init__(
        self,
        node_dim: int = 119,
        edge_dim: int = 100,  # accepted for API compatibility, ignored internally
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_rbf: int = 100,
        cutoff: float = 6.0,
        output_dim: int = 1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cutoff = cutoff

        # Atom embedding
        self.atom_embedding = nn.Linear(node_dim, hidden_dim)

        # RBF expansion for edge distances
        self.rbf = GaussianSmearing(cutoff=cutoff, num_rbf=num_rbf)

        # Interaction blocks
        self.interactions = nn.ModuleList()
        for _ in range(num_layers):
            self.interactions.append(
                SchNetInteraction(hidden_dim, num_rbf, cutoff)
            )

        # Readout
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(hidden_dim, output_dim),
        )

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
    ) -> torch.Tensor:
        """
        Args:
            x: Atom features [N, node_dim]
            edge_index: [2, E]
            edge_attr: Pre-computed edge RBF features [E, edge_dim] (may be recomputed)
            batch: Graph batch vector [N]
            num_atoms: Atoms per graph
        """
        h = self.atom_embedding(x)

        # Note: edge_attr from dataset is RBF. For SchNet we may recompute.
        # We use the provided edge_attr directly for compatibility.
        rbf = edge_attr if edge_attr is not None else torch.zeros(
            edge_index.size(1), self.rbf.num_rbf, device=x.device
        )

        for interaction in self.interactions:
            h = interaction(h, rbf, edge_index)

        # Readout
        if batch is not None:
            graph_repr = global_mean_pool(h, batch)
        else:
            graph_repr = h.mean(dim=0, keepdim=True)

        out = self.readout(graph_repr)
        return out

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
