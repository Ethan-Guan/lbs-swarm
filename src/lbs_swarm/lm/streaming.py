"""
SwarmLM v6.0 / v6.2 Contiguous Parallel Stream Batchers for Infinite-Horizon Stateful TBPTT.

- ParallelStreamBatcher: In-memory 1D torch.Tensor stream batcher (WikiText-2 / synthetic benchmarks).
- MemmapStreamBatcher (v6.2): Zero-RAM-blowup numpy.memmap binary shard batcher for multi-billion-token
  cloud pretraining (WikiText-103 103M tokens, FineWeb-Edu 2.5B+ tokens, PG-19 books) with native
  DDP multi-rank stream sharding and exact step-level resume!
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

import numpy as np
import torch


class ParallelStreamBatcher:
    """Contiguous parallel stream batcher for Stateful TBPTT & infinite-horizon evaluation."""

    def __init__(
        self,
        token_ids: torch.Tensor,
        batch_size: int,
        seq_len: int,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        self.token_ids = token_ids
        self.batch_size = batch_size
        self.seq_len = seq_len

        total_len = int(token_ids.numel())
        self.stream_len = total_len // batch_size
        self.num_steps = (self.stream_len - 1) // seq_len
        if self.num_steps < 1:
            raise ValueError(
                f"Not enough tokens ({total_len}) for batch_size={batch_size} and seq_len={seq_len}."
            )

    def __len__(self) -> int:
        return self.num_steps

    def iter_batches(
        self,
        random_offset: bool = False,
        rng: Optional[random.Random] = None,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Yield sequential contiguous batches (x, y) of shape (B, seq_len).

        When random_offset=True (training), shifts the global stream start by a random
        offset in [0, seq_len - 1] each epoch so window cuts vary while intra-epoch
        stream continuity remains 100% exact.
        """
        rng = rng if rng is not None else random.Random(42)
        max_off = min(
            self.seq_len - 1,
            max(0, int(self.token_ids.numel()) - self.batch_size * (self.seq_len + 1)),
        )
        offset = rng.randint(0, max_off) if (random_offset and max_off > 0) else 0
        usable_toks = self.token_ids[offset:]
        s_len = int(usable_toks.numel()) // self.batch_size
        n_steps = (s_len - 1) // self.seq_len
        usable_per_stream = n_steps * self.seq_len + 1

        streams = usable_toks[: self.batch_size * usable_per_stream].view(self.batch_size, usable_per_stream)
        for step in range(n_steps):
            start = step * self.seq_len
            x = streams[:, start : start + self.seq_len].contiguous()
            y = streams[:, start + 1 : start + self.seq_len + 1].contiguous()
            yield x, y


class MemmapStreamBatcher:
    """
    v6.2 Disk-backed Contiguous Parallel Stream Batcher for multi-GB pre-tokenized `.bin` datasets.

    Splits a flat `uint16` or `uint32` token file into `world_size * batch_size` disjoint contiguous
    parallel streams so every DDP rank owns `batch_size` unbroken streams with zero token duplication
    and exact cross-window continuity: `y_t[:, -1] == x_{t+1}[:, 0]`.
    """

    def __init__(
        self,
        bin_path: Union[str, Path],
        batch_size: int,
        seq_len: int,
        dtype: str = "uint16",
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")

        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Token binary shard not found: {self.bin_path}")
        self.np_dtype = np.uint16 if dtype == "uint16" else np.uint32
        self.data = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")

        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.global_streams = batch_size * world_size

        self.total_tokens = int(self.data.shape[0])
        self.stream_len = self.total_tokens // self.global_streams
        self.num_steps = (self.stream_len - 1) // seq_len
        if self.num_steps < 1:
            raise ValueError(
                f"Not enough tokens ({self.total_tokens}) in {self.bin_path} for "
                f"world_size={world_size}, batch_size={batch_size}, seq_len={seq_len}."
            )

    def __len__(self) -> int:
        return self.num_steps

    def iter_batches(
        self,
        random_offset: bool = False,
        rng: Optional[random.Random] = None,
        start_step: int = 0,
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Yield contiguous (x, y) LongTensors of shape (batch_size, seq_len) for this rank,
        starting at `start_step` for deterministic checkpoint resume.
        """
        rng = rng if rng is not None else random.Random(42)
        max_off = min(
            self.seq_len - 1,
            max(0, self.total_tokens - self.global_streams * (self.seq_len + 1)),
        )
        offset = rng.randint(0, max_off) if (random_offset and max_off > 0) else 0
        usable_total = self.total_tokens - offset
        s_len = usable_total // self.global_streams
        n_steps = (s_len - 1) // self.seq_len
        usable_per_stream = n_steps * self.seq_len + 1

        # Rank's contiguous slice of stream indices
        stream_start_idx = self.rank * self.batch_size
        stream_offsets = [
            offset + (stream_start_idx + b) * usable_per_stream
            for b in range(self.batch_size)
        ]

        x_buf = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        y_buf = np.empty((self.batch_size, self.seq_len), dtype=np.int64)

        for step in range(start_step, n_steps):
            pos = step * self.seq_len
            for b, s_off in enumerate(stream_offsets):
                chunk = self.data[s_off + pos : s_off + pos + self.seq_len + 1]
                x_buf[b] = chunk[:-1]
                y_buf[b] = chunk[1:]
            yield torch.from_numpy(x_buf.copy()), torch.from_numpy(y_buf.copy())
