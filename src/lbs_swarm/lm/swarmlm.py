"""
SwarmLM v4.0: Dual-Clock Native Chunked Latent-Blackboard Autoregressive Language Model.

First-principles cognitive split inside a native causal LM (zero pretrained backbone):
  - Fast Clock (System-1 Surface Stem + Upper Decoder): RoPE + SwiGLU causal token layers.
  - Slow Clock (System-2 Heterogeneous Latent-Blackboard Swarm): Activates once per semantic chunk
    (e.g. C=32 tokens). Four independent specialists (Explorer, Formalizer, Memory, Peer-Aware Critic)
    deliberate for T steps over a persistent cross-chunk blackboard B^(c) -> B^(c+1),
    strictly causally guiding chunk c+1 tokens via per-chunk blackboard cross-attention.
  - Chunk-JEPA Multi-Token Lookahead Loss: Forces B^(c+1) to predict the semantic gist of chunk c+1,
    breaking standard GPT single-token myopia.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lbs_swarm.core.agents import (
    CriticAgent,
    ExplorerAgent,
    FormalizerAgent,
    MemoryAgent,
)
from lbs_swarm.core.arbiter import WriteArbiter
from lbs_swarm.lm.rope import BlackboardConditionedCausalBlock, CausalTransformerBlock
from lbs_swarm.training.losses import compute_budget_entropy_loss, compute_orthogonality_loss


@dataclass
class SwarmLMConfig:
    """Configuration for Dual-Clock Native SwarmLM v4.0 / v4.1."""

    vocab_size: int = 4096
    d_model: int = 192
    d_swarm: int = 0  # 0 => same as d_model (v4.0); >0 => Bottleneck Swarm subspace (v4.1, e.g. 128)
    num_heads: int = 4
    d_ff: int = 384
    stem_layers: int = 2
    upper_layers: int = 2
    chunk_size: int = 32
    num_slots: int = 8
    num_delib_steps: int = 2
    agent_roster: str = "quad"  # "quad"=[Explorer,Formalizer,Memory,Critic] (v4.0/4.1) | "triad"=[Formalizer,Memory,Critic] (v4.2)
    dropout: float = 0.08
    residual_scale: float = 0.35
    use_jepa: bool = True
    macro_jepa_chunks: int = 1  # 1 => single-chunk JEPA (v4.0); >1 => Multi-Horizon JEPA (v4.1, e.g. 4)
    # Joint loss weights
    lambda_jepa: float = 0.15
    lambda_orth: float = 0.03
    lambda_budget: float = 0.01
    lambda_cf: float = 0.08
    cf_margin: float = 0.005
    cf_prob: float = 0.25


@dataclass
class SwarmLMOutput:
    """Forward output of SwarmLM v4.0."""

    logits: torch.Tensor  # (B, L, V)
    jepa_loss: torch.Tensor  # scalar
    step_deltas: List[torch.Tensor]
    step_alphas: List[torch.Tensor]
    mean_bid_weights: Optional[Dict[str, float]] = None


class SwarmLM(nn.Module):
    """Native Dual-Clock Chunked Latent-Blackboard Autoregressive Language Model (v4.0)."""

    def __init__(self, config: SwarmLMConfig) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        ds = config.d_swarm if config.d_swarm > 0 else d
        self.d_swarm = ds
        self.use_bottleneck = ds != d

        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout)

        # Clock 1A: Fast Causal Surface Stem
        self.stem = nn.ModuleList(
            [
                CausalTransformerBlock(d, config.num_heads, config.d_ff, dropout=config.dropout)
                for _ in range(config.stem_layers)
            ]
        )

        # Optional v4.1 Bottleneck projection into compressed semantic Swarm subspace
        if self.use_bottleneck:
            self.swarm_down = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ds, bias=False))
        else:
            self.swarm_down = None

        # Clock 2: Persistent Cross-Chunk Heterogeneous Latent-Blackboard Swarm
        self.init_board = nn.Parameter(torch.randn(1, config.num_slots, ds) * 0.02)
        if config.agent_roster == "triad":
            # v4.2 Complementary Triad: prunes redundant Explorer (global attention already in fast RoPE layers)
            agent_list = [
                FormalizerAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Formalizer"),
                MemoryAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Memory"),
                CriticAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Critic"),
            ]
        elif config.agent_roster == "quad":
            agent_list = [
                ExplorerAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Explorer"),
                FormalizerAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Formalizer"),
                MemoryAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Memory"),
                CriticAgent(d_model=ds, num_heads=config.num_heads, dropout=config.dropout, name="Critic"),
            ]
        else:
            raise ValueError(f"Unknown agent_roster={config.agent_roster}. Expected 'quad' or 'triad'.")

        self.agents = nn.ModuleList(agent_list)
        self.num_agents = len(self.agents)
        self.agent_names = [a.name for a in self.agents]

        self.arbiter = WriteArbiter(
            d_model=ds,
            num_agents=self.num_agents,
            temperature=1.0,
            residual_scale=config.residual_scale,
            use_slot_gate=True,
        )

        # Chunk-JEPA Lookahead Predictor(s):
        # Short-horizon: B^(c+1) -> predicted semantic mean of next chunk c+1
        # Optional v4.1 Macro-horizon: B^(c+1) -> predicted mean of next M chunks (c+1 .. c+M)
        if config.use_jepa:
            self.jepa_predictor = nn.Sequential(
                nn.LayerNorm(ds),
                nn.Linear(ds, ds),
                nn.GELU(),
                nn.Linear(ds, ds),
            )
            if config.macro_jepa_chunks > 1:
                self.jepa_macro_predictor: Optional[nn.Module] = nn.Sequential(
                    nn.LayerNorm(ds),
                    nn.Linear(ds, ds),
                    nn.GELU(),
                    nn.Linear(ds, ds),
                )
            else:
                self.jepa_macro_predictor = None
        else:
            self.jepa_predictor = None
            self.jepa_macro_predictor = None

        # Clock 1B: Blackboard-Conditioned Causal Upper Decoder
        self.upper = nn.ModuleList(
            [
                BlackboardConditionedCausalBlock(
                    d, config.num_heads, config.d_ff, d_swarm=ds, dropout=config.dropout
                )
                for _ in range(config.upper_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, config.vocab_size, bias=False)
        # Weight tying (standard modern LM practice, identical to MonoGPT baseline)
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    def prune_agent(self, agent_name: str) -> int:
        """
        v4.3 Developmental Scaffold Pruning (Synaptic Pruning):
        Physically removes a retired specialist (e.g. 'Explorer') AFTER developmental bootstrap,
        preserving all trained weights of remaining agents, WriteArbiter, stem, upper, and JEPA!

        Returns:
            Number of parameters physically freed.
        """
        if agent_name not in self.agent_names:
            raise ValueError(f"Agent '{agent_name}' not found in {self.agent_names}")
        if self.num_agents <= 2:
            raise ValueError("Cannot prune below 2 agents.")
        if agent_name == "Critic":
            raise ValueError("Pruning the Peer-Aware Critic is unsupported by prune_agent().")

        idx = self.agent_names.index(agent_name)
        freed_params = sum(p.numel() for p in self.agents[idx].parameters())

        # Remove module from ModuleList and update roster metadata + arbiter count.
        # Note: WriteArbiter's bid_net is agent-agnostic (shared weights per agent), so it needs zero surgery!
        del self.agents[idx]
        self.num_agents = len(self.agents)
        self.agent_names = [a.name for a in self.agents]
        self.arbiter.num_agents = self.num_agents
        return freed_params

    def _deliberate_chunk(
        self,
        board: torch.Tensor,
        chunk_ctx: torch.Tensor,
        num_steps: int,
        mask_agent_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Run T steps of Two-Phase Heterogeneous Swarm deliberation over persistent board (quad or triad)."""
        deltas_list: List[torch.Tensor] = []
        alphas_list: List[torch.Tensor] = []

        critic_idx = self.num_agents - 1  # Critic is always the final specialist in both quad & triad
        for _ in range(num_steps):
            # Phase A: All non-critic proposers run concurrently
            proposer_props = [self.agents[i](board, chunk_ctx) for i in range(critic_idx)]

            # Unmasked peer consensus for Peer-Aware Critic
            active_peers = [
                p for idx, p in enumerate(proposer_props) if mask_agent_id is None or idx != mask_agent_id
            ]
            peer_cons = torch.stack(active_peers, dim=0).mean(dim=0)

            # Phase B: Peer-Aware Critic audits peer consensus against chunk_ctx
            critic = self.agents[critic_idx]
            assert isinstance(critic, CriticAgent)
            p_critic = critic(board, chunk_ctx, peer_consensus_delta=peer_cons)

            deltas = torch.stack(proposer_props + [p_critic], dim=1)  # (B, K, S, ds)
            arb_out = self.arbiter(board, deltas, mask_agent_id=mask_agent_id)
            board = arb_out.next_blackboard
            deltas_list.append(deltas)
            alphas_list.append(arb_out.bid_weights)

        return board, deltas_list, alphas_list

    def forward(
        self,
        input_ids: torch.Tensor,
        num_delib_steps: Optional[int] = None,
        mask_agent_id: Optional[int] = None,
    ) -> SwarmLMOutput:
        """
        Strictly causal forward pass:
          Chunk c tokens ONLY attend to past tokens (<= t) AND blackboard B^(c) computed from chunks < c.
        """
        bsz, seq_len = input_ids.shape
        c_size = self.config.chunk_size
        steps = num_delib_steps if num_delib_steps is not None else self.config.num_delib_steps

        # 1) Fast System-1 Causal Stem
        h = self.emb_drop(self.tok_emb(input_ids))
        for blk in self.stem:
            h = blk(h)

        # 2) Slow System-2 Persistent Cross-Chunk Swarm Deliberation (in compressed d_swarm subspace)
        h_swarm = self.swarm_down(h) if self.swarm_down is not None else h
        num_chunks = math.ceil(seq_len / c_size)
        board = self.init_board.expand(bsz, -1, -1).contiguous()
        boards_per_chunk: List[torch.Tensor] = [board]  # Chunk 0 sees B^(0) (ZERO future tokens!)

        all_deltas: List[torch.Tensor] = []
        all_alphas: List[torch.Tensor] = []
        chunk_summaries: List[torch.Tensor] = []

        # Precompute chunk slices strictly within valid token bounds
        for c_idx in range(num_chunks):
            c_start = c_idx * c_size
            c_end = min(seq_len, (c_idx + 1) * c_size)
            c_slice = h_swarm[:, c_start:c_end, :].contiguous()
            chunk_summaries.append(c_slice.mean(dim=1))

            # Update persistent blackboard AFTER chunk c_idx for chunk c_idx + 1
            if c_idx < num_chunks - 1:
                board, d_list, a_list = self._deliberate_chunk(
                    board, c_slice, num_steps=steps, mask_agent_id=mask_agent_id
                )
                boards_per_chunk.append(board)
                all_deltas.extend(d_list)
                all_alphas.extend(a_list)

        chunk_boards = torch.stack(boards_per_chunk, dim=1)  # (B, N_c, S, ds)

        # 3) Multi-Horizon Chunk-JEPA Lookahead Loss:
        #    - Short horizon: B^(c+1) predicts stop_grad(mean(chunk c+1))
        #    - Macro horizon (v4.1): B^(c+1) also predicts stop_grad(mean(chunks c+1 .. c+M))
        jepa_loss = torch.zeros((), device=input_ids.device, dtype=h.dtype)
        if self.jepa_predictor is not None and num_chunks > 1:
            board_means = [boards_per_chunk[c_idx].mean(dim=1) for c_idx in range(1, num_chunks)]
            pred_short = torch.stack([self.jepa_predictor(bm) for bm in board_means], dim=1)
            tgt_short = torch.stack(chunk_summaries[1:], dim=1).detach()
            short_loss = (1.0 - F.cosine_similarity(pred_short, tgt_short, dim=-1, eps=1e-6)).mean()
            jepa_loss = short_loss

            macro_m = self.config.macro_jepa_chunks
            if self.jepa_macro_predictor is not None and num_chunks > macro_m:
                macro_preds = []
                macro_tgts = []
                for idx_b, c_idx in enumerate(range(1, num_chunks - macro_m + 1)):
                    macro_preds.append(self.jepa_macro_predictor(board_means[idx_b]))
                    macro_win = torch.stack(chunk_summaries[c_idx : c_idx + macro_m], dim=0).mean(dim=0)
                    macro_tgts.append(macro_win.detach())
                mp = torch.stack(macro_preds, dim=1)
                mt = torch.stack(macro_tgts, dim=1)
                macro_loss = (1.0 - F.cosine_similarity(mp, mt, dim=-1, eps=1e-6)).mean()
                jepa_loss = 0.6 * short_loss + 0.4 * macro_loss

        # 4) Fast System-1 Blackboard-Conditioned Causal Upper Decoder
        for blk in self.upper:
            h = blk(h, chunk_boards=chunk_boards, chunk_size=c_size)

        logits = self.lm_head(self.final_norm(h))  # (B, L, V)

        mean_bids = None
        if all_alphas:
            avg_a = torch.stack(all_alphas, dim=0).mean(dim=(0, 1)).detach().cpu().tolist()
            mean_bids = {name: round(val, 4) for name, val in zip(self.agent_names, avg_a)}

        return SwarmLMOutput(
            logits=logits,
            jepa_loss=jepa_loss,
            step_deltas=all_deltas,
            step_alphas=all_alphas,
            mean_bid_weights=mean_bids,
        )


def compute_swarmlm_loss(
    model: SwarmLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    out: SwarmLMOutput,
    forced_cf_agent_id: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute NLL + Chunk-JEPA + Orthogonality + Budget + Zero-Centered Counterfactual LOO."""
    cfg = model.config
    nll = F.cross_entropy(out.logits.reshape(-1, out.logits.shape[-1]), targets.reshape(-1))

    orth = (
        compute_orthogonality_loss(out.step_deltas)
        if cfg.lambda_orth > 0 and out.step_deltas
        else torch.zeros_like(nll)
    )
    budget = (
        compute_budget_entropy_loss(out.step_alphas, target_entropy_ratio=0.75)
        if cfg.lambda_budget > 0 and out.step_alphas
        else torch.zeros_like(nll)
    )
    jepa = out.jepa_loss if cfg.use_jepa else torch.zeros_like(nll)

    cf_loss = torch.zeros_like(nll)
    run_cf = (
        cfg.lambda_cf > 0
        and out.step_alphas
        and (forced_cf_agent_id is not None or random.random() < cfg.cf_prob)
    )
    if run_cf:
        j = forced_cf_agent_id if forced_cf_agent_id is not None else random.randrange(model.num_agents)
        with torch.no_grad():
            cf_out = model(input_ids, mask_agent_id=j)
            cf_nll = F.cross_entropy(
                cf_out.logits.reshape(-1, cf_out.logits.shape[-1]), targets.reshape(-1)
            )
        u_j = cf_nll.detach() - nll
        margin_pen = F.relu(cfg.cf_margin - u_j)
        mean_alpha_j = torch.stack([a[:, j] for a in out.step_alphas], dim=0).mean()
        base_share = 1.0 / float(model.num_agents)
        target_alpha = torch.clamp(base_share + base_share * torch.tanh(4.0 * u_j.detach()), 0.08, 0.60)
        cf_loss = margin_pen + 0.5 * F.mse_loss(mean_alpha_j, target_alpha)

    total = (
        nll
        + cfg.lambda_jepa * jepa
        + cfg.lambda_orth * orth
        + cfg.lambda_budget * budget
        + cfg.lambda_cf * cf_loss
    )
    return total, {
        "loss_total": float(total.detach().item()),
        "nll": float(nll.detach().item()),
        "jepa": float(jepa.detach().item()),
        "orth": float(orth.detach().item()),
        "cf": float(cf_loss.detach().item()),
    }
