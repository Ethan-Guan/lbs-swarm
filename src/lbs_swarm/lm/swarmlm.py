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
    """Configuration for Dual-Clock Native SwarmLM v4.0."""

    vocab_size: int = 4096
    d_model: int = 256
    num_heads: int = 4
    d_ff: int = 512
    stem_layers: int = 2
    upper_layers: int = 2
    chunk_size: int = 32
    num_slots: int = 8
    num_delib_steps: int = 2
    dropout: float = 0.08
    residual_scale: float = 0.35
    use_jepa: bool = True
    # Joint loss weights
    lambda_jepa: float = 0.15
    lambda_orth: float = 0.03
    lambda_budget: float = 0.01
    lambda_cf: float = 0.08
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

        self.tok_emb = nn.Embedding(config.vocab_size, d)
        self.emb_drop = nn.Dropout(config.dropout)

        # Clock 1A: Fast Causal Surface Stem
        self.stem = nn.ModuleList(
            [
                CausalTransformerBlock(d, config.num_heads, config.d_ff, dropout=config.dropout)
                for _ in range(config.stem_layers)
            ]
        )

        # Clock 2: Persistent Cross-Chunk Heterogeneous Latent-Blackboard Swarm (4 specialists)
        self.init_board = nn.Parameter(torch.randn(1, config.num_slots, d) * 0.02)
        self.agents = nn.ModuleList(
            [
                ExplorerAgent(d_model=d, num_heads=config.num_heads, dropout=config.dropout, name="Explorer"),
                FormalizerAgent(d_model=d, num_heads=config.num_heads, dropout=config.dropout, name="Formalizer"),
                MemoryAgent(d_model=d, num_heads=config.num_heads, dropout=config.dropout, name="Memory"),
                CriticAgent(d_model=d, num_heads=config.num_heads, dropout=config.dropout, name="Critic"),
            ]
        )
        self.num_agents = len(self.agents)
        self.agent_names = [a.name for a in self.agents]

        self.arbiter = WriteArbiter(
            d_model=d,
            num_agents=self.num_agents,
            temperature=1.0,
            residual_scale=config.residual_scale,
            use_slot_gate=True,
        )

        # Chunk-JEPA Lookahead Predictor: B^(c+1) -> predicted semantic mean of chunk c+1
        if config.use_jepa:
            self.jepa_predictor = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, d),
            )
        else:
            self.jepa_predictor = None

        # Clock 1B: Blackboard-Conditioned Causal Upper Decoder
        self.upper = nn.ModuleList(
            [
                BlackboardConditionedCausalBlock(
                    d, config.num_heads, config.d_ff, dropout=config.dropout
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

    def _deliberate_chunk(
        self,
        board: torch.Tensor,
        chunk_ctx: torch.Tensor,
        num_steps: int,
        mask_agent_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Run T steps of Two-Phase Heterogeneous Swarm deliberation over persistent board."""
        deltas_list: List[torch.Tensor] = []
        alphas_list: List[torch.Tensor] = []

        for _ in range(num_steps):
            # Phase A: Proposers (Explorer, Formalizer, Memory)
            p0 = self.agents[0](board, chunk_ctx)
            p1 = self.agents[1](board, chunk_ctx)
            p2 = self.agents[2](board, chunk_ctx)
            proposer_props = [p0, p1, p2]

            # Unmasked peer consensus for Peer-Aware Critic
            active_peers = [
                p for idx, p in enumerate(proposer_props) if mask_agent_id is None or idx != mask_agent_id
            ]
            peer_cons = torch.stack(active_peers, dim=0).mean(dim=0)

            # Phase B: Peer-Aware Critic audits peer consensus against chunk_ctx
            critic = self.agents[3]
            assert isinstance(critic, CriticAgent)
            p3 = critic(board, chunk_ctx, peer_consensus_delta=peer_cons)

            deltas = torch.stack([p0, p1, p2, p3], dim=1)  # (B, 4, S, d)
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

        # 2) Slow System-2 Persistent Cross-Chunk Swarm Deliberation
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
            c_slice = h[:, c_start:c_end, :].contiguous()
            chunk_summaries.append(c_slice.mean(dim=1))

            # Update persistent blackboard AFTER chunk c_idx for chunk c_idx + 1
            if c_idx < num_chunks - 1:
                board, d_list, a_list = self._deliberate_chunk(
                    board, c_slice, num_steps=steps, mask_agent_id=mask_agent_id
                )
                boards_per_chunk.append(board)
                all_deltas.extend(d_list)
                all_alphas.extend(a_list)

        chunk_boards = torch.stack(boards_per_chunk, dim=1)  # (B, N_c, S, d)

        # 3) Chunk-JEPA Multi-Token Lookahead Loss: B^(c+1) predicts stop_grad(mean(chunk c+1))
        jepa_loss = torch.zeros((), device=input_ids.device, dtype=h.dtype)
        if self.jepa_predictor is not None and num_chunks > 1:
            pred_list = [
                self.jepa_predictor(boards_per_chunk[c_idx].mean(dim=1))
                for c_idx in range(1, num_chunks)
            ]
            preds = torch.stack(pred_list, dim=1)  # (B, N_c - 1, d)
            targets_jepa = torch.stack(chunk_summaries[1:], dim=1).detach()  # (B, N_c - 1, d)
            cos = F.cosine_similarity(preds, targets_jepa, dim=-1, eps=1e-6)
            jepa_loss = (1.0 - cos).mean()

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
        margin_pen = F.relu(0.01 - u_j)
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
