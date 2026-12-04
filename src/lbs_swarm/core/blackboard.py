"""Differentiable Latent Blackboard initialization and observability snapshot types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn


@dataclass
class BlackboardSnapshot:
    """Immutable observability snapshot emitted after each deliberation step."""

    step: int
    agent_names: List[str]
    bid_weights: List[float]
    delta_norms: List[float]
    convergence_delta: float
    mean_pairwise_cos_sim: float
    masked_agent_id: Optional[int] = None
    intermediate_prediction: Optional[object] = None
    metadata: dict = field(default_factory=dict)


class BlackboardInitializer(nn.Module):
    """Initializes a fixed-size continuous blackboard B^(0) ∈ R^(B × S × d) from task context."""

    def __init__(
        self,
        d_model: int,
        num_slots: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots

        self.slot_queries = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)
        self.q_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        context: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            context: Task token representations of shape (B, L, d_model).
            ctx_padding_mask: Optional boolean mask of shape (B, L), True where padded.

        Returns:
            Initial blackboard state B^(0) of shape (B, S, d_model).
        """
        batch_size = context.shape[0]
        queries = self.slot_queries.expand(batch_size, -1, -1)
        q = self.q_norm(queries)
        kv = self.kv_norm(context)

        attn_out, _ = self.cross_attn(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=ctx_padding_mask,
            need_weights=False,
        )
        board = queries + attn_out
        board = board + self.ffn(self.ffn_norm(board))
        return self.out_norm(board)
