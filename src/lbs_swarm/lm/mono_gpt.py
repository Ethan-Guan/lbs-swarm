"""Strictly parameter-matched Pre-LN RoPE + SwiGLU Monolithic Causal GPT baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from lbs_swarm.core.baselines import count_parameters
from lbs_swarm.lm.rope import CausalTransformerBlock


@dataclass
class MonoGPTConfig:
    vocab_size: int = 4096
    d_model: int = 256
    num_heads: int = 4
    num_layers: int = 8
    d_ff: int = 512
    dropout: float = 0.08
    use_grad_checkpointing: bool = False


class MonoGPT(nn.Module):
    """Modern Llama/GPT-style Pre-LN RoPE + SwiGLU causal language model with tied embeddings."""

    def __init__(self, config: MonoGPTConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    d_model=config.d_model,
                    num_heads=config.num_heads,
                    d_ff=config.d_ff,
                    dropout=config.dropout,
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb_drop(self.tok_emb(input_ids))
        use_ckpt = self.training and self.config.use_grad_checkpointing and torch.is_grad_enabled()
        for blk in self.blocks:
            if use_ckpt:
                h = grad_checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        return self.lm_head(self.final_norm(h))


def build_param_matched_gpt(
    target_params: int,
    vocab_size: int,
    d_model: int,
    num_heads: int,
    dropout: float = 0.08,
    min_layers: int = 4,
    max_layers: int = 24,
    use_grad_checkpointing: bool = False,
) -> Tuple[MonoGPT, float]:
    """Search (num_layers, d_ff) to construct a MonoGPT matching target_params within < 0.5%."""
    best_cfg = (min_layers, d_model * 2)
    best_diff = float("inf")

    probe = MonoGPT(
        MonoGPTConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=1,
            d_ff=d_model * 2,
            dropout=dropout,
        )
    )
    one_blk = count_parameters(probe.blocks[0])
    fixed = count_parameters(probe) - one_blk
    # SwiGLU(d_model, d_ff): w_gate_up (d_model -> 2*d_ff + 2*d_ff bias) + w_down (d_ff -> d_model + d_model bias)
    swiglu_at_2d = (d_model * (4 * d_model) + 4 * d_model) + ((2 * d_model) * d_model + d_model)
    attn_and_norms = one_blk - swiglu_at_2d

    for num_layers in range(min_layers, max_layers + 1):
        # Per layer params = attn_and_norms + d_model + (3 * d_model + 2) * d_ff
        rem = target_params - fixed - num_layers * (attn_and_norms + d_model)
        if rem <= 0:
            continue
        est_dff = int(round(rem / (num_layers * (3 * d_model + 2))))
        est_dff = max(d_model, min(d_model * 5, max(16, (est_dff // 8) * 8)))
        for cand_dff in (est_dff, est_dff + 8, max(16, est_dff - 8)):
            est_total = fixed + num_layers * (attn_and_norms + d_model + (3 * d_model + 2) * cand_dff)
            diff = abs(est_total - target_params)
            if diff < best_diff:
                best_diff = diff
                best_cfg = (num_layers, cand_dff)

    model = MonoGPT(
        MonoGPTConfig(
            vocab_size=vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=best_cfg[0],
            d_ff=best_cfg[1],
            dropout=dropout,
            use_grad_checkpointing=use_grad_checkpointing,
        )
    )
    actual = count_parameters(model)
    rel_err = abs(actual - target_params) / max(target_params, 1)
    return model, rel_err
