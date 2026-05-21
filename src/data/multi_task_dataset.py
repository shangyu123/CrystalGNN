"""Multi-task dataset that aligns structures with 3 labels from MatBench.

Loads matbench_mp_e_form, matbench_mp_gap, matbench_mp_is_metal
and returns (graph, target_e_form, target_gap, target_is_metal) for each
material that appears in ALL three tasks.

The tasks share overlapping MP structures:
  - e_form: 132,752 structures
  - gap:    106,113 structures
  - is_metal: 106,113 structures
  - Overlap: ~106,113 structures (intersection of all three)
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from loguru import logger
from typing import Optional

from .matbench_dataset import MatBenchDataset
from .matbench_dataset import collate_fn


TASK_NAMES = {
    "e_form": "matbench_mp_e_form",
    "gap": "matbench_mp_gap",
    "is_metal": "matbench_mp_is_metal",
}


class MultiTaskDataset(Dataset):
    """Dataset returning (graph, e_form, gap, is_metal) for aligned structures.

    Parameters
    ----------
    cutoff : float
        Neighbor cutoff for graph construction.
    atom_features : str
        Feature type for atoms.
    preload : bool
        Whether to preload all graphs into memory (may cause OOM on 106K).
    """

    def __init__(
        self,
        cutoff: float = 6.0,
        atom_features: str = "onehot",
        preload: bool = False,
    ):
        self.cutoff = cutoff
        self.atom_features = atom_features
        self.preload = preload
        self.task_info = {
            "e_form": {"task_type": "regression", "unit": "eV/atom"},
            "gap": {"task_type": "regression", "unit": "eV"},
            "is_metal": {"task_type": "classification", "unit": "binary"},
        }

        # Load raw dataframes to align by material ID
        from matminer.datasets import load_dataset

        logger.info("Loading matbench_mp_e_form...")
        df_form = load_dataset("matbench_mp_e_form")
        logger.info("Loading matbench_mp_gap...")
        df_gap = load_dataset("matbench_mp_gap")
        logger.info("Loading matbench_mp_is_metal...")
        df_metal = load_dataset("matbench_mp_is_metal")

        # Detect structure column in e_form (all share the same structure schema)
        from pymatgen.core import Structure

        struct_col = None
        for col in df_form.columns:
            sample = df_form[col].iloc[0]
            if isinstance(sample, Structure) or isinstance(sample, str):
                struct_col = col
                break
        if struct_col is None:
            raise ValueError("Cannot identify structure column in e_form dataset")

        # Find common indices (MP IDs) across all three tasks
        common_idx = df_form.index.intersection(df_gap.index).intersection(df_metal.index)
        logger.info(f"Common structures across 3 tasks: {len(common_idx)}")

        self.material_ids = list(common_idx)
        self.structures = []
        self.targets = []  # list of [e_form, gap, is_metal]

        for mid in self.material_ids:
            struct = df_form.loc[mid, struct_col]
            if isinstance(struct, str):
                from pymatgen.core import Structure
                struct = Structure.from_str(struct, fmt="cif")
            self.structures.append(struct)
            self.targets.append([
                float(df_form.loc[mid, df_form.columns[1]]),   # e_form
                float(df_gap.loc[mid, df_gap.columns[1]]),      # gap
                float(df_metal.loc[mid, df_metal.columns[1]]),  # is_metal
            ])

        self.targets = np.array(self.targets, dtype=np.float32)

        # Build graphs lazily (or preload)
        from .crystal_graph import CrystalGraphBuilder
        self.graph_builder = CrystalGraphBuilder(
            cutoff=cutoff, atom_features=atom_features
        )
        self._graphs: list = []
        if self.preload:
            logger.info("Preloading all multi-task graphs...")
            for i in range(len(self)):
                self._graphs.append(self._build_graph(i))
            logger.info(f"Preloaded {len(self._graphs)} graphs.")

    def _build_graph(self, idx: int):
        """Build PyG graph with all 3 targets as [1, 3] tensor."""
        structure = self.structures[idx]
        targets = self.targets[idx].tolist()  # [e_form, gap, is_metal]
        data = self.graph_builder.build(structure, target=targets)
        # Unsqueeze to [1, 3] so PyG Batch stacks to [N, 3] instead of cat to [N*3]
        if data.y.dim() == 1:
            data.y = data.y.unsqueeze(0)
        return data

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int):
        if self.preload and idx < len(self._graphs):
            return self._graphs[idx]
        return self._build_graph(idx)

    @property
    def num_atom_features(self) -> int:
        dummy_structure = self.structures[0]
        dummy_graph = self.graph_builder.build(dummy_structure)
        return dummy_graph.x.shape[1]

    @property
    def num_edge_features(self) -> int:
        dummy_structure = self.structures[0]
        dummy_graph = self.graph_builder.build(dummy_structure)
        return dummy_graph.edge_attr.shape[1]


def split_dataset(
    dataset: MultiTaskDataset,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple:
    """Split multi-task dataset into train/val/test subsets."""
    n = len(dataset)
    indices = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_test - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train: n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_set = torch.utils.data.Subset(dataset, train_idx)
    val_set = torch.utils.data.Subset(dataset, val_idx)
    test_set = torch.utils.data.Subset(dataset, test_idx)

    logger.info(
        f"Dataset split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}"
    )
    return train_set, val_set, test_set


def get_dataloader(
    dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
):
    """Create a DataLoader for multi-task data."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=False,
    )
