"""MatBench dataset loading and PyTorch Geometric Data preparation."""

from __future__ import annotations

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from loguru import logger
from typing import Optional, Tuple, Dict, Any

from .crystal_graph import CrystalGraphBuilder


# Task metadata: task_id → (display name, metric type, description)
TASK_REGISTRY: Dict[str, Dict[str, str]] = {
    "matbench_mp_e_form": {
        "name": "MP Formation Energy",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "eV/atom",
    },
    "matbench_mp_gap": {
        "name": "MP PBE Band Gap",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "eV",
    },
    "matbench_mp_is_metal": {
        "name": "MP Is Metal",
        "metric": "ROC-AUC",
        "task_type": "classification",
        "unit": "binary",
    },
    "matbench_jdft2d": {
        "name": "JARVIS-DFT 2D Band Gap",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "eV",
    },
    "matbench_phonons": {
        "name": "Phonons (last phDOS peak)",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "THz",
    },
    "matbench_dielectric": {
        "name": "Dielectric Constant",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "",
    },
    "matbench_perovskites": {
        "name": "Perovskite Formation Energy",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "eV/atom",
    },
    "matbench_glass": {
        "name": "Glass Formation Energy",
        "metric": "MAE",
        "task_type": "regression",
        "unit": "eV/atom",
    },
}


class MatBenchDataset(Dataset):
    """Load a MatBench task and convert to PyG graph dataset.

    Parameters
    ----------
    task_name : str
        MatBench task identifier (e.g. ``"matbench_mp_e_form"``).
    cutoff : float
        Neighbor cutoff distance in Angstroms for graph construction.
    atom_features : str
        Atom feature strategy passed to CrystalGraphBuilder.
    preload : bool
        Whether to preload all graph data into memory.
    cache_dir : str
        Directory to cache processed graph data.
    """

    def __init__(
        self,
        task_name: str = "matbench_mp_e_form",
        cutoff: float = 6.0,
        atom_features: str = "onehot",
        preload: bool = True,
        cache_dir: str = "data/processed",
    ):
        self.task_name = task_name
        self.graph_builder = CrystalGraphBuilder(
            cutoff=cutoff, atom_features=atom_features
        )
        self.preload = preload
        self.cache_dir = cache_dir

        if task_name not in TASK_REGISTRY:
            raise ValueError(
                f"Unknown task '{task_name}'. "
                f"Available: {list(TASK_REGISTRY.keys())}"
            )
        self.task_info = TASK_REGISTRY[task_name]
        self.task_type = self.task_info["task_type"]

        # Load raw data
        self._structures = []
        self._targets = []
        self._load_matbench_data()

        # Optionally preload graphs
        self._graphs = []
        if self.preload:
            logger.info("Preloading all crystal graphs into memory...")
            for idx in range(len(self)):
                self._graphs.append(self._build_graph(idx))
            logger.info(f"Preloaded {len(self._graphs)} graphs.")

    @property
    def num_atom_features(self) -> int:
        """Return dimension of atom feature vectors."""
        dummy_structure = self._structures[0]
        dummy_graph = self.graph_builder.build(dummy_structure)
        return dummy_graph.x.shape[1]

    @property
    def num_edge_features(self) -> int:
        """Return dimension of edge feature vectors."""
        dummy_structure = self._structures[0]
        dummy_graph = self.graph_builder.build(dummy_structure)
        return dummy_graph.edge_attr.shape[1]

    def _load_matbench_data(self):
        """Load MatBench benchmark data via matminer."""
        try:
            from matminer.datasets import load_dataset
        except ImportError:
            raise ImportError(
                "matminer not installed. Install with: pip install matminer"
            )

        logger.info(f"Downloading/loading MatBench '{self.task_name}' via matminer...")
        df = load_dataset(self.task_name)
        target_col = df.columns[1]  # usually the target column (e.g. "e_form")

        from pymatgen.core import Structure

        struct_col = None
        for col in df.columns:
            # Detect the structure column (pymatgen Structure objects or CIF strings)
            sample = df[col].iloc[0]
            if isinstance(sample, Structure) or isinstance(sample, str):
                struct_col = col
                break

        if struct_col is None:
            raise ValueError(f"Cannot identify structure column in {list(df.columns)}")

        for _, row in df.iterrows():
            struct = row[struct_col]
            if isinstance(struct, str):
                struct = Structure.from_str(struct, fmt="cif")
            self._structures.append(struct)
            self._targets.append(float(row[target_col]))

        logger.info(
            f"Loaded MatBench '{self.task_name}': "
            f"{len(self)} structures, task_type={self.task_type}, "
            f"target_col='{target_col}'"
        )

    def _build_graph(self, idx: int):
        """Build PyG graph for a single structure."""
        if self.preload and idx < len(self._graphs) and self._graphs[idx] is not None:
            return self._graphs[idx]
        structure = self._structures[idx]
        target = self._targets[idx]
        return self.graph_builder.build(structure, target=target)

    def __len__(self) -> int:
        return len(self._structures)

    def __getitem__(self, idx: int):
        if self.preload:
            return self._graphs[idx]
        return self._build_graph(idx)


def collate_fn(batch):
    """Custom collate for PyG Data objects (handles variable-size graphs)."""
    return Batch.from_data_list(batch)


def get_dataloader(
    dataset: MatBenchDataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader for the given MatBench dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )


def split_dataset(
    dataset: MatBenchDataset,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[MatBenchDataset, MatBenchDataset, MatBenchDataset]:
    """Split dataset into train / val / test subsets.

    Note: For official MatBench evaluation, use the built-in fold
    mechanism (``mb_task.get_train_and_test_data(fold)``) instead.
    """
    n = len(dataset)
    indices = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_test - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)
    test_set = torch.utils.data.Subset(dataset, test_idx)

    logger.info(
        f"Dataset split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}"
    )
    return train_set, val_set, test_set
