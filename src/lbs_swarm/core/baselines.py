"""Strictly parameter-matched monolithic Transformer baseline for fair comparison."""

from __future__ import annotations

from typing import Callable, Tuple

import torch
import torch.nn as nn

from lbs_swarm.core.blackboard import BlackboardInitializer


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count total (or trainable) parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


class MonolithicTransformerModel(nn.Module):
    """
    Standard Pre-LN Monolithic Transformer sharing the exact same encoder & readout head
    as NativeSwarmModel, replacing the heterogeneous swarm + blackboard with deep self-attention.
    """

    def __init__(
        self,
        encoder: nn.Module,
        head: nn.Module,
        d_model: int,
        num_slots: int,
        num_layers: int = 6,
        num_heads: int = 4,
        d_ff: int = 512,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.d_model = d_model
        self.num_slots = num_slots
        self.num_layers = num_layers
        self.d_ff = d_ff

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)
        # Pool processed sequence into S slots so the exact same task head applies.
        self.readout_pool = BlackboardInitializer(
            d_model=d_model,
            num_slots=num_slots,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(self, task_inputs: object) -> torch.Tensor:
        context, padding_mask = self.encoder(task_inputs)
        hidden = self.transformer(context, src_key_padding_mask=padding_mask)
        hidden = self.final_norm(hidden)
        pooled = self.readout_pool(hidden, ctx_padding_mask=padding_mask)
        return self.head(pooled)


def build_param_matched_monolithic(
    target_params: int,
    encoder_factory: Callable[[], nn.Module],
    head_factory: Callable[[], nn.Module],
    d_model: int,
    num_slots: int,
    num_heads: int = 4,
    dropout: float = 0.05,
    min_layers: int = 2,
    max_layers: int = 16,
) -> Tuple[MonolithicTransformerModel, float]:
    """
    Search (num_layers, d_ff) to construct a MonolithicTransformerModel whose parameter count
    matches target_params as closely as possible.

    Returns:
        (matched_model, relative_error)
    """
    best_cfg = (min_layers, d_model * 4)
    best_diff = float("inf")

    # Quick analytical search using cheap dummy instantiation.
    sample_base = MonolithicTransformerModel(
        encoder=encoder_factory(),
        head=head_factory(),
        d_model=d_model,
        num_slots=num_slots,
        num_layers=1,
        num_heads=num_heads,
        d_ff=d_model * 2,
        dropout=dropout,
    )
    one_layer_params = count_parameters(sample_base.transformer.layers[0])
    fixed_params = count_parameters(sample_base) - one_layer_params
    # Each TransformerEncoderLayer has: attn + norms + 2*d_model*d_ff + d_ff + d_model.
    attn_and_norm_per_layer = one_layer_params - (2 * d_model * (d_model * 2) + d_model * 2 + d_model)

    for num_layers in range(min_layers, max_layers + 1):
        rem = target_params - fixed_params - num_layers * (attn_and_norm_per_layer + d_model)
        if rem <= 0:
            continue
        # Solve num_layers * (2*d_model + 1) * d_ff ≈ rem
        est_dff = int(round(rem / (num_layers * (2 * d_model + 1))))
        # Keep d_ff in a sensible range [d_model, 8 * d_model] and aligned to multiples of 8.
        est_dff = max(d_model, min(d_model * 8, max(8, (est_dff // 8) * 8)))
        for cand_dff in (est_dff, est_dff + 8, max(8, est_dff - 8)):
            est_total = fixed_params + num_layers * (
                attn_and_norm_per_layer + d_model + (2 * d_model + 1) * cand_dff
            )
            diff = abs(est_total - target_params)
            if diff < best_diff:
                best_diff = diff
                best_cfg = (num_layers, cand_dff)

    model = MonolithicTransformerModel(
        encoder=encoder_factory(),
        head=head_factory(),
        d_model=d_model,
        num_slots=num_slots,
        num_layers=best_cfg[0],
        num_heads=num_heads,
        d_ff=best_cfg[1],
        dropout=dropout,
    )
    actual_params = count_parameters(model)
    rel_err = abs(actual_params - target_params) / max(target_params, 1)
    return model, rel_err
