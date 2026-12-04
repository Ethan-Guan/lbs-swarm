"""Unified Pure Native LBS-Swarm model supporting dual testbeds and test-time scaling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lbs_swarm.core.agents import (
    BaseMicroAgent,
    CriticAgent,
    build_heterogeneous_agents,
    build_homogeneous_agents,
    build_v3_gene_pool,
)
from lbs_swarm.core.arbiter import WriteArbiter
from lbs_swarm.core.blackboard import BlackboardInitializer, BlackboardSnapshot
from lbs_swarm.core.router import SwarmTeamRouter


@dataclass
class SwarmConfig:
    """Hyperparameters for the Pure Native LBS-Swarm core."""

    d_model: int = 128
    num_slots: int = 16
    num_heads: int = 4
    num_steps: int = 4
    dropout: float = 0.05
    heterogeneous: bool = True
    spatial_2d: bool = False
    peer_aware_critic: bool = True
    use_slot_gate: bool = True
    # v3.0 Dynamic Swarm Composition
    dynamic_routing: bool = False
    k_active_agents: int = 4
    router_temperature: float = 1.0
    num_homogeneous_agents: int = 4
    arbiter_temperature: float = 1.0
    residual_scale: float = 0.5
    early_stop_eps: float = 0.02


@dataclass
class SwarmOutput:
    """Structured forward output for training, ablations, and live observability."""

    final_logits: torch.Tensor
    step_logits: List[torch.Tensor]
    step_deltas: List[torch.Tensor]  # each (B, K, S, d)
    step_alphas: List[torch.Tensor]  # each (B, K)
    step_convergence: List[torch.Tensor]  # each (B,) relative Frobenius change
    final_blackboard: torch.Tensor  # (B, S, d)
    steps_executed: int
    router_probs: Optional[torch.Tensor] = None  # (B, K) when v3.0 dynamic_routing=True
    team_mask: Optional[torch.Tensor] = None  # (B, K) when v3.0 dynamic_routing=True
    trace: List[BlackboardSnapshot] = field(default_factory=list)


def _mean_pairwise_cos_sim(deltas: torch.Tensor) -> float:
    """Compute mean off-diagonal cosine similarity across K agent deltas for diagnostics."""
    bsz, k, s, d = deltas.shape
    if k < 2:
        return 0.0
    flat = F.normalize(deltas.reshape(bsz, k, s * d), dim=-1, eps=1e-6)
    sim = torch.bmm(flat, flat.transpose(1, 2))  # (B, K, K)
    eye = torch.eye(k, device=deltas.device, dtype=torch.bool).unsqueeze(0)
    off_diag = sim.masked_select(~eye)
    return float(off_diag.mean().item())


class NativeSwarmModel(nn.Module):
    """
    Pure Native Latent-Blackboard Heterogeneous Swarm (Zero Pretrained Base Model).

    Pluggable architecture:
        - encoder: nn.Module mapping raw task input -> (context: (B, L, d), padding_mask: Optional[(B, L)])
        - head: nn.Module mapping blackboard (B, S, d) -> task logits (e.g., (B, 3) or (B, 36, C))
    """

    def __init__(
        self,
        config: SwarmConfig,
        encoder: nn.Module,
        head: nn.Module,
        agents: Optional[List[BaseMicroAgent]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.encoder = encoder
        self.head = head

        if agents is not None:
            agent_list = agents
        elif config.dynamic_routing:
            agent_list = build_v3_gene_pool(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                spatial_2d=config.spatial_2d,
            )
        elif config.heterogeneous:
            agent_list = build_heterogeneous_agents(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
                spatial_2d=config.spatial_2d,
            )
        else:
            agent_list = build_homogeneous_agents(
                num_agents=config.num_homogeneous_agents,
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout,
            )

        self.agents = nn.ModuleList(agent_list)
        self.num_agents = len(self.agents)
        self.agent_names = [a.name for a in self.agents]

        self.blackboard_init = BlackboardInitializer(
            d_model=config.d_model,
            num_slots=config.num_slots,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
        self.router: Optional[SwarmTeamRouter] = (
            SwarmTeamRouter(
                d_model=config.d_model,
                num_agents=self.num_agents,
                k_active=min(config.k_active_agents, self.num_agents),
                temperature=config.router_temperature,
            )
            if config.dynamic_routing
            else None
        )
        self.arbiter = WriteArbiter(
            d_model=config.d_model,
            num_agents=self.num_agents,
            temperature=config.arbiter_temperature,
            residual_scale=config.residual_scale,
            use_slot_gate=config.use_slot_gate,
        )

    def forward(
        self,
        task_inputs: object,
        num_steps: Optional[int] = None,
        mask_agent_id: Optional[int] = None,
        early_stop: bool = False,
        return_trace: bool = False,
        decode_fn: Optional[Callable[[torch.Tensor], object]] = None,
    ) -> SwarmOutput:
        """
        Execute multi-step latent blackboard deliberation.

        Note: The deliberation kernel is strictly time-invariant (Markovian over B^(t)),
        enabling seamless test-time scaling with num_steps > config.num_steps.
        """
        steps = num_steps if num_steps is not None else self.config.num_steps
        context, padding_mask = self.encoder(task_inputs)
        board = self.blackboard_init(context, ctx_padding_mask=padding_mask)

        router_probs: Optional[torch.Tensor] = None
        team_mask: Optional[torch.Tensor] = None
        if self.router is not None:
            r_out = self.router(context, board, ctx_padding_mask=padding_mask)
            router_probs = r_out.router_probs
            team_mask = r_out.team_mask

        step_logits: List[torch.Tensor] = []
        step_deltas: List[torch.Tensor] = []
        step_alphas: List[torch.Tensor] = []
        step_convergence: List[torch.Tensor] = []
        trace: List[BlackboardSnapshot] = []

        steps_executed = 0
        for step_idx in range(1, steps + 1):
            # Two-Phase Micro-Step (respecting both v3.0 dynamic team_mask and mask_agent_id):
            proposals: List[Optional[torch.Tensor]] = [None] * self.num_agents
            critic_indices: List[int] = []
            proposer_indices: List[int] = []

            for idx, agent in enumerate(self.agents):
                if self.config.peer_aware_critic and isinstance(agent, CriticAgent):
                    critic_indices.append(idx)
                else:
                    proposals[idx] = agent(board, context, ctx_padding_mask=padding_mask)
                    proposer_indices.append(idx)

            peer_consensus: Optional[torch.Tensor] = None
            if critic_indices and proposer_indices:
                peer_stack = torch.stack([proposals[i] for i in proposer_indices], dim=1)  # (B, P, S, d)
                peer_w = torch.ones(
                    (board.shape[0], len(proposer_indices)),
                    device=board.device,
                    dtype=board.dtype,
                )
                if team_mask is not None:
                    peer_w = peer_w * team_mask[:, proposer_indices]
                if mask_agent_id is not None and mask_agent_id in proposer_indices:
                    pos = proposer_indices.index(mask_agent_id)
                    peer_w[:, pos] = 0.0
                peer_w = peer_w / peer_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                peer_consensus = (peer_w.unsqueeze(-1).unsqueeze(-1) * peer_stack).sum(dim=1)

            for c_idx in critic_indices:
                critic_agent = self.agents[c_idx]
                assert isinstance(critic_agent, CriticAgent)
                proposals[c_idx] = critic_agent(
                    board,
                    context,
                    ctx_padding_mask=padding_mask,
                    peer_consensus_delta=peer_consensus,
                )

            deltas = torch.stack([p for p in proposals if p is not None], dim=1)  # (B, K, S, d)

            arb_out = self.arbiter(
                board, deltas, mask_agent_id=mask_agent_id, team_mask=team_mask
            )
            board = arb_out.next_blackboard
            logits = self.head(board)

            step_deltas.append(deltas)
            step_alphas.append(arb_out.bid_weights)
            step_convergence.append(arb_out.convergence_delta)
            step_logits.append(logits)
            steps_executed = step_idx

            if return_trace:
                with torch.no_grad():
                    inter_pred = decode_fn(logits) if decode_fn is not None else None
                    meta = {}
                    if router_probs is not None and team_mask is not None:
                        meta["router_probs"] = router_probs[0].detach().cpu().tolist()
                        meta["active_team"] = [
                            self.agent_names[i]
                            for i, v in enumerate(team_mask[0].detach().cpu().tolist())
                            if v > 0.5
                        ]
                    trace.append(
                        BlackboardSnapshot(
                            step=step_idx,
                            agent_names=list(self.agent_names),
                            bid_weights=arb_out.bid_weights[0].detach().cpu().tolist(),
                            delta_norms=arb_out.delta_norms[0].detach().cpu().tolist(),
                            convergence_delta=float(arb_out.convergence_delta.mean().item()),
                            mean_pairwise_cos_sim=_mean_pairwise_cos_sim(deltas),
                            masked_agent_id=mask_agent_id,
                            intermediate_prediction=inter_pred,
                            metadata=meta,
                        )
                    )

            if early_stop and not self.training and step_idx >= 2:
                if float(arb_out.convergence_delta.max().item()) < self.config.early_stop_eps:
                    break

        return SwarmOutput(
            final_logits=step_logits[-1],
            step_logits=step_logits,
            step_deltas=step_deltas,
            step_alphas=step_alphas,
            step_convergence=step_convergence,
            final_blackboard=board,
            steps_executed=steps_executed,
            router_probs=router_probs,
            team_mask=team_mask,
            trace=trace,
        )
