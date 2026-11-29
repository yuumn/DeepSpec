import os
from bisect import bisect_right
from itertools import accumulate

import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


class TokenCacheDataset(Dataset):
    """Random access to the unpadded token rows produced by train_data_to_cache_token."""

    columns = ("input_ids", "attention_mask", "loss_mask")

    def __init__(self, path):
        self.path = path
        with pq.ParquetFile(path) as parquet:
            missing = set(self.columns).difference(parquet.schema_arrow.names)
            if missing:
                raise ValueError(f"{path} is missing token columns: {sorted(missing)}")
            metadata = parquet.metadata
            sizes = (metadata.row_group(i).num_rows for i in range(metadata.num_row_groups))
            self.group_ends = list(accumulate(sizes))
        self._reader = None
        self._pid = None
        self._group = None
        self._group_index = None

    def __getstate__(self):
        # Spawned DataLoader workers open their own Parquet readers.
        return {**self.__dict__, "_reader": None, "_group": None}

    def __len__(self):
        return self.group_ends[-1] if self.group_ends else 0

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._reader is None or self._pid != os.getpid():
            self._reader = pq.ParquetFile(self.path)
            self._pid = os.getpid()
            self._group_index = None
        group_index = bisect_right(self.group_ends, index)
        if self._group_index != group_index:
            self._group = self._reader.read_row_group(
                group_index, columns=self.columns, use_threads=False
            )
            self._group_index = group_index
        row = index - (self.group_ends[group_index - 1] if group_index else 0)
        return {
            key: torch.tensor(self._group[key][row].values.to_numpy(), dtype=torch.long)
            for key in self.columns
        }
