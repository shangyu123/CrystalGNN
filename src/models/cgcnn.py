"""Crystal Graph Convolutional Neural Network (CGCNN).

Reference: Xie & Grossman, "Crystal Graph Convolutional Neural Networks for an
Accurate and Interpretable Prediction of Material Properties",
Physical Review Letters, 2018.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_max_pool
from torch_geometric.utils import scatter
from typing import Optional, Tuple


class CGCNNConv(MessagePassing):
    """CGCNN convolution layer combining node features and edge attributes."""

    def __init__(
        self,
        in_node_dim: int,
        edge_dim: int,
        hidden_dim: int,
    ):
        super().__init__(aggr="add", node_dim=0)
        self.in_node_dim = in_node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # Combined edge+neighbor feature transformation
        self.fc = nn.Sequential(
            nn.Linear(in_node_dim + edge_dim, hidden_dim),
            nn.Sigmoid(),
            nn.Linear(hidden_dim, in_node_dim),
        )
        # Update gate
        self.update_fn = nn.Sequential(
            nn.Linear(2 * in_node_dim, in_node_dim),
            nn.BatchNorm1d(in_node_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [num_nodes, node_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
        """
        # Message passing
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        # Combine with original features
        combined = torch.cat([out, x], dim=-1)
        update = self.update_fn(combined)
        # Soft gating
        return F.softplus(x + update)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """Construct messages from neighbor features and edge attributes."""
        combined = torch.cat([x_j, edge_attr], dim=-1)
        return self.fc(combined)


class CGCNN(nn.Module):
    """Crystal Graph Convolutional Neural Network.

    Parameters
    ----------
    node_dim : int
        Dimension of input node (atom) features.
    edge_dim : int
        Dimension of edge (bond) features (RBF dimension).
    hidden_dim : int
        Hidden layer dimension.
    num_layers : int
        Number of CGCNN convolution layers.
    output_dim : int
        Output dimension (1 for regression, 2 for binary classification).
    pooling : str
        Readout strategy: ``"mean"``, ``"sum"``, or ``"max"``.
    """

    def __init__(
        self,
        node_dim: int = 119,
        edge_dim: int = 100,
        hidden_dim: int = 128,
        num_layers: int = 4,
        output_dim: int = 1,
        pooling: str = "mean",
    ):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pooling = pooling

        # Initial atom feature embedding
        self.atom_embedding = nn.Linear(node_dim, hidden_dim)

        # CGCNN convolution layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(CGCNNConv(hidden_dim, edge_dim, hidden_dim))

        # Readout MLP
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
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
        """Forward pass.

        Args:
            x: Node features [total_nodes, node_dim]
            edge_index: Edge indices [2, total_edges]
            edge_attr: Edge features [total_edges, edge_dim]
            batch: Batch assignment vector for graph-level output [total_nodes]
            num_atoms: Number of atoms per graph (for per-atom normalization)

        Returns:
            Predicted property [num_graphs, output_dim]
        """
        # Embed atom features
        h = self.atom_embedding(x)

        # Message passing layers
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
            # Single graph
            if self.pooling == "mean":
                graph_repr = h.mean(dim=0, keepdim=True)
            elif self.pooling == "sum":
                graph_repr = h.sum(dim=0, keepdim=True)
            elif self.pooling == "max":
                graph_repr = h.max(dim=0, keepdim=True).values
            else:
                raise ValueError(f"Unknown pooling: {self.pooling}")

        # Per-atom normalization (for formation energy prediction)
        if num_atoms is not None and batch is not None:
            # Normalize by number of atoms (for intensive properties)
            pass  # Applied in loss function instead

        # Readout
        out = self.readout(graph_repr)
        return out

    @property
    def num_params(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
