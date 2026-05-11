"""Quick demo: Build a crystal graph and run a forward pass.

Usage:
    python scripts/demo.py
"""

from __future__ import annotations

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from pymatgen.core import Structure, Lattice

from src.data.crystal_graph import CrystalGraphBuilder
from src.models import get_model


def main():
    from loguru import logger
    logger.info("=" * 50)
    logger.info("CrystalGNN Quick Demo")
    logger.info("=" * 50)

    # 1. Create a simple crystal structure (e.g., NaCl)
    lattice = Lattice.cubic(5.64)
    structure = Structure(
        lattice,
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    logger.info(f"Crystal: {structure.formula}")
    logger.info(f"  Lattice: {lattice.abc}")
    logger.info(f"  Sites: {len(structure)}")

    # 2. Build crystal graph
    builder = CrystalGraphBuilder(cutoff=6.0, atom_features="onehot")
    graph = builder.build(structure, target=-3.73)  # NaCl formation energy ~-3.73 eV/atom
    logger.info(f"  Nodes: {graph.num_atoms}")
    logger.info(f"  Edges: {graph.edge_index.shape[1]}")
    logger.info(f"  Node features: {graph.x.shape}")
    logger.info(f"  Edge features: {graph.edge_attr.shape}")

    # 3. Build model
    model = get_model("cgcnn", node_dim=graph.x.shape[1], edge_dim=graph.edge_attr.shape[1],
                      hidden_dim=64, num_layers=3, output_dim=1)
    logger.info(f"  Model params: {model.num_params:,}")

    # 4. Forward pass
    model.eval()
    with torch.no_grad():
        output = model(graph.x, graph.edge_index, graph.edge_attr)
    logger.info(f"  Predicted value (raw): {output.item():.4f}")
    logger.info(f"  Target formation energy: {graph.y.item():.4f} eV/atom")

    logger.info("=" * 50)
    logger.info("Demo complete!")


if __name__ == "__main__":
    main()
