"""
SwarmLM v6.0 Contiguous Parallel Stream Batching for Infinite-Horizon Stateful TBPTT.

Splits a 1D token stream of length N into B contiguous parallel streams of length N // B,
yielding sequential (x_t, y_t) windows of shape (B, seq_len) where stream b's window t+1
strictly follows window t with zero gap — enabling O(1)-memory persistent latent-blackboard
carry-over across arbitrarily long documents (256 -> 1024 -> 245K+ tokens).
"""

from __future__ import annotations

import random
from typing import Iterator, Tuple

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
        rng: random.Random = random.Random(42),
    ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Yield sequential contiguous batches (x, y) of shape (B, seq_len).

        When random_offset=True (training), shifts the global stream start by a random
        offset in [0, seq_len - 1] each epoch so window cuts vary while intra-epoch
        stream continuity remains 100% exact.
        """
        max_off = min(self.seq_len - 1, max(0, int(self.token_ids.numel()) - self.batch_size * (self.seq_len + 1)))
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
