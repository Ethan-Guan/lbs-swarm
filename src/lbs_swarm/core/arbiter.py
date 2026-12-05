"""Budgeted Write Arbiter: novelty+confidence auction gate, early exit, and LOO masking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ArbiterStepOutput:
    """Outputs of a single blackboard arbitration & update step."""

    next_blackboard: torch.Tensor  # (B, S, d)
    bid_weights: torch.Tensor  # (B, K)
    bid_logits: torch.Tensor  # (B, K)
    convergence_delta: torch.Tensor  # (B,) relative Frobenius change
    delta_norms: torch.Tensor  # (B, K) RMS norm of each agent's proposal


class WriteArbiter(nn.Module):
    """
    Arbitrates concurrent agent writes to the shared latent blackboard via budgeted bidding
    plus a v2.1 slot-wise convergence gate for fixed-point equilibrium stability.
    """

    def __init__(
        self,
        d_model: int,
        num_agents: int,
        temperature: float = 1.0,
        residual_scale: float = 0.5,
        use_slot_gate: bool = True,
        num_slots: Optional[int] = None,
        use_multitimescale_slots: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_agents = num_agents
        self.temperature = temperature
        self.use_slot_gate = use_slot_gate
        self.use_multitimescale_slots = use_multitimescale_slots

        # Learnable residual gain initialized around residual_scale for smooth dynamics.
        self.residual_gain = nn.Parameter(torch.tensor(float(residual_scale)))

        # Bid scorer takes: [pooled_delta (d), pooled_board (d), novelty (1), rms_norm (1)].
        # Note: final scalar bias is shift-invariant under softmax(z + b) == softmax(z), so its exact
        # analytical gradient is identically 0; freeze it (keeping state_dict key for checkpoint compat).
        self.bid_net = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.bid_net[-1].bias)
        self.bid_net[-1].bias.requires_grad_(False)
        # v2.1 Slot-wise equilibrium update gate z^(t) ∈ (0, 1)^(B × S × d):
        # lets resolved slots lock in cleanly while unresolved slots continue deliberating.
        if use_slot_gate:
            self.slot_gate = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            # v2.2 neutral init (0.0 -> sigmoid = 0.5) encourages gradual incremental multi-step refinement.
            nn.init.constant_(self.slot_gate[-1].bias, 0.0)
        # v6.0 Multi-Timescale Asymmetric Slot Inertia:
        # Log-spaced learnable write-gate bias ladder from Fast Working (+0.8) to Slow Episodic (-2.4).
        if use_multitimescale_slots:
            if not use_slot_gate:
                raise ValueError("use_multitimescale_slots=True requires use_slot_gate=True.")
            if num_slots is None or num_slots < 2:
                raise ValueError("use_multitimescale_slots=True requires num_slots >= 2.")
            ladder = torch.linspace(0.8, -2.4, steps=num_slots).view(1, num_slots, 1)
            self.slot_write_bias: Optional[nn.Parameter] = nn.Parameter(ladder)
        else:
            self.slot_write_bias = None
        self.board_norm = nn.LayerNorm(d_model)

    def slot_timescale_summary(self) -> Optional[dict]:
        """Return learned per-slot write bias and effective base write rate sigmoid(bias)."""
        if self.slot_write_bias is None:
            return None
        b = self.slot_write_bias.detach().view(-1).cpu()
        rates = torch.sigmoid(b)
        return {
            "slot_write_bias": [round(float(x), 4) for x in b.tolist()],
            "slot_base_write_rate": [round(float(x), 4) for x in rates.tolist()],
        }

    def forward(
        self,
        blackboard: torch.Tensor,
        deltas: torch.Tensor,
        mask_agent_id: Optional[int] = None,
        team_mask: Optional[torch.Tensor] = None,
    ) -> ArbiterStepOutput:
        """
        Args:
            blackboard: Current blackboard B^(t-1) of shape (B, S, d).
            deltas: Candidate updates from K agents of shape (B, K, S, d).
            mask_agent_id: Optional agent index in [0, K-1] to silence (for LOO credit or fault injection).
            team_mask: Optional (B, K) straight-through team selection mask from v3.0 SwarmTeamRouter.
        """
        bsz, num_agents, num_slots, d_model = deltas.shape
        assert num_agents == self.num_agents, f"Expected {self.num_agents} agents, got {num_agents}"

        # Pool blackboard and proposals across slots.
        orig_dtype = blackboard.dtype
        board_pool = blackboard.mean(dim=1)  # (B, d)
        board_pool_exp = board_pool.unsqueeze(1).expand(bsz, num_agents, d_model)  # (B, K, d)
        delta_pool = deltas.mean(dim=2)  # (B, K, d)

        # Novelty & RMS energy in fp32 for bf16/fp16 AMP numerical stability.
        flat_board_f = blackboard.float().reshape(bsz, 1, num_slots * d_model)
        flat_deltas_f = deltas.float().reshape(bsz, num_agents, num_slots * d_model)
        cos_sim = F.cosine_similarity(flat_deltas_f, flat_board_f, dim=-1, eps=1e-6)  # (B, K)
        novelty = (1.0 - cos_sim).unsqueeze(-1).to(orig_dtype)  # (B, K, 1)

        delta_rms = torch.sqrt(flat_deltas_f.pow(2).mean(dim=-1) + 1e-6)  # (B, K) fp32
        energy = delta_rms.unsqueeze(-1).to(orig_dtype)  # (B, K, 1)

        bid_features = torch.cat([delta_pool, board_pool_exp, novelty, energy], dim=-1)
        bid_logits = self.bid_net(bid_features).squeeze(-1)  # (B, K)

        scaled_logits = bid_logits.float() / max(self.temperature, 1e-3)
        if team_mask is not None:
            inactive = team_mask.detach() < 0.5
            scaled_logits = scaled_logits.masked_fill(inactive, -1e9)
        if mask_agent_id is not None:
            if not (0 <= mask_agent_id < num_agents):
                raise ValueError(f"mask_agent_id={mask_agent_id} out of range [0, {num_agents - 1}]")
            mask = torch.zeros_like(scaled_logits, dtype=torch.bool)
            mask[:, mask_agent_id] = True
            scaled_logits = scaled_logits.masked_fill(mask, -1e9)

        bid_weights = F.softmax(scaled_logits, dim=-1)  # (B, K) fp32
        if team_mask is not None:
            # Multiply by STE team_mask so gradients flow smoothly back into SwarmTeamRouter!
            bid_weights = bid_weights * team_mask.float()
        if mask_agent_id is not None:
            zero_mask = torch.ones_like(bid_weights)
            zero_mask[:, mask_agent_id] = 0.0
            bid_weights = bid_weights * zero_mask

        if team_mask is not None or mask_agent_id is not None:
            bid_weights = bid_weights / (bid_weights.sum(dim=-1, keepdim=True) + 1e-8)
        bid_weights_cast = bid_weights.to(orig_dtype)

        # Weighted aggregation over agents: (B, K, 1, 1) * (B, K, S, d) -> (B, S, d).
        weighted_delta = (bid_weights_cast.unsqueeze(-1).unsqueeze(-1) * deltas).sum(dim=1)
        if self.use_multitimescale_slots and self.use_slot_gate:
            # v6.0 Selective Convex Memory Update (exact identity lock when z->0, full normalized write when z->1):
            # Compute gate in fp32 so slow-slot exponential decay bias (-2.4) stays exact under bf16 AMP.
            gate_logits = self.slot_gate(torch.cat([blackboard, weighted_delta], dim=-1))
            assert self.slot_write_bias is not None
            z_gate = torch.sigmoid(gate_logits.float() + self.slot_write_bias.float()).to(orig_dtype)
            cand_board = self.board_norm(blackboard + (0.65 + self.residual_gain) * weighted_delta).to(orig_dtype)
            next_blackboard = ((1.0 - z_gate) * blackboard + z_gate * cand_board).to(orig_dtype)
        elif self.use_slot_gate:
            z_gate = torch.sigmoid(self.slot_gate(torch.cat([blackboard, weighted_delta], dim=-1)).float()).to(orig_dtype)
            effective_delta = z_gate * weighted_delta
            next_blackboard = self.board_norm(blackboard + self.residual_gain * effective_delta).to(orig_dtype)
        else:
            effective_delta = weighted_delta
            next_blackboard = self.board_norm(blackboard + self.residual_gain * effective_delta).to(orig_dtype)

        # Relative Frobenius state change for adaptive compute early exit.
        diff_norm = (next_blackboard.float() - blackboard.float()).reshape(bsz, -1).norm(dim=-1)
        prev_norm = blackboard.float().reshape(bsz, -1).norm(dim=-1) + 1e-6
        convergence_delta = diff_norm / prev_norm

        return ArbiterStepOutput(
            next_blackboard=next_blackboard,
            bid_weights=bid_weights_cast,
            bid_logits=bid_logits,
            convergence_delta=convergence_delta,
            delta_norms=delta_rms.to(orig_dtype),
        )
