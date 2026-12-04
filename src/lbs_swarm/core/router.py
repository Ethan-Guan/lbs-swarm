"""v3.0 Dynamic Swarm Composition: Task-Conditioned Top-k Team Router with STE & load balancing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RouterOutput:
    """Outputs of per-instance dynamic team selection."""

    team_mask: torch.Tensor  # (B, K) straight-through sparse binary/weighted mask (exact 0 for inactive)
    router_probs: torch.Tensor  # (B, K) dense softmax selection probabilities
    active_indices: torch.Tensor  # (B, k_active) selected specialist indices per sample


class SwarmTeamRouter(nn.Module):
    """
    Task-Conditioned Dynamic Swarm Router (v3.0).

    Inspects the encoded task context H_ctx and initial blackboard B^(0) to dynamically select
    the optimal k_active sub-team out of K_pool heterogeneous specialist agents per input instance.
    Uses Straight-Through Top-k routing so inactive agents are strictly silenced in the forward pass
    while smooth gradients flow back into the router.
    """

    def __init__(
        self,
        d_model: int,
        num_agents: int,
        k_active: int = 4,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if not (1 <= k_active <= num_agents):
            raise ValueError(f"k_active={k_active} must be in [1, {num_agents}]")
        self.d_model = d_model
        self.num_agents = num_agents
        self.k_active = k_active
        self.temperature = temperature

        # Summarize task context + initial blackboard (mean + max pool) -> K_pool routing logits.
        self.router_net = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_agents),
        )

    def forward(
        self,
        context: torch.Tensor,
        initial_board: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
    ) -> RouterOutput:
        if ctx_padding_mask is not None:
            valid = (~ctx_padding_mask).unsqueeze(-1).float()  # (B, L, 1)
            ctx_mean = (context * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            masked_ctx = context.masked_fill(ctx_padding_mask.unsqueeze(-1), -1e4)
            ctx_max = masked_ctx.max(dim=1).values
        else:
            ctx_mean = context.mean(dim=1)
            ctx_max = context.max(dim=1).values

        board_mean = initial_board.mean(dim=1)
        summary = torch.cat([ctx_mean, ctx_max, board_mean], dim=-1)  # (B, 3*d)

        logits = self.router_net(summary) / max(self.temperature, 1e-3)  # (B, K)
        router_probs = F.softmax(logits, dim=-1)

        if self.k_active == self.num_agents:
            active_idx = (
                torch.arange(self.num_agents, device=context.device)
                .unsqueeze(0)
                .expand(context.shape[0], -1)
            )
            hard_mask = torch.ones_like(router_probs)
        else:
            _, active_idx = torch.topk(router_probs, k=self.k_active, dim=-1)  # (B, k_active)
            hard_mask = torch.zeros_like(router_probs)
            hard_mask.scatter_(1, active_idx, 1.0)

        # Straight-through estimator: forward uses exact sparse hard_mask (0 or 1),
        # backward passes gradient through router_probs.
        ste_mask = hard_mask + (router_probs - router_probs.detach())
        return RouterOutput(
            team_mask=ste_mask,
            router_probs=router_probs,
            active_indices=active_idx,
        )


def compute_router_load_balance_loss(
    router_probs: torch.Tensor,
    team_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Switch-Transformer style load-balancing loss: K * sum_i (f_i * P_i).
    Minimized at 1.0 when all specialists are utilized uniformly across the batch,
    preventing router collapse to a single static sub-team.
    """
    num_agents = router_probs.shape[-1]
    hard_dispatch = (team_mask.detach() > 0.5).float()
    # Fraction of active slots dispatched to each specialist i.
    f_i = hard_dispatch.mean(dim=0) / hard_dispatch.mean(dim=0).sum().clamp(min=1e-6)
    p_i = router_probs.mean(dim=0)
    return float(num_agents) * (f_i * p_i).sum()
