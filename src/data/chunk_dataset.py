"""Disk-based chunked dataset for training on cached graph chunks."""
from __future__ import annotations

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch, Data
from loguru import logger
from typing import List


class ChunkDataset(Dataset):
    """Dataset that loads pre-cached graph chunks from disk.
    
    Each chunk file contains a list of PyG Data objects.
    Loads one chunk at a time into memory.
    """

    def __init__(self, chunk_dir: str = "data/chunks"):
        self.chunk_dir = chunk_dir
        self.chunk_files = sorted([
            os.path.join(chunk_dir, f)
            for f in os.listdir(chunk_dir)
            if f.endswith(".pt")
        ])
        logger.info(f"ChunkDataset: {len(self.chunk_files)} chunk files found")

        # Build index mapping: (chunk_idx, within_chunk_idx)
        self._index_map = []
        self._chunk_sizes = []
        for chunk_idx, fpath in enumerate(self.chunk_files):
            data_list = torch.load(fpath, weights_only=False)
            size = len(data_list)
            self._chunk_sizes.append(size)
            for i in range(size):
                self._index_map.append((chunk_idx, i))
        logger.info(f"  Total samples: {len(self._index_map)}")

        # Current chunk cache
        self._current_chunk_idx = -1
        self._current_chunk_data: List[Data] = []

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Data:
        chunk_idx, within_idx = self._index_map[idx]
        if chunk_idx != self._current_chunk_idx:
            self._current_chunk_idx = chunk_idx
            self._current_chunk_data = torch.load(
                self.chunk_files[chunk_idx], weights_only=False
            )
        return self._current_chunk_data[within_idx]


def get_chunk_loader(
    chunk_dir: str = "data/chunks",
    batch_size: int = 64,
    shuffle: bool = True,
) -> DataLoader:
    """Create DataLoader for chunk-based dataset."""
    dataset = ChunkDataset(chunk_dir)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: Batch.from_data_list(batch),
        drop_last=False,
    )
