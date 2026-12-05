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
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from lbs_swarm.core.agents import (
    CriticAgent,
    ExplorerAgent,
    FormalizerAgent,
    MemoryAgent,
)
from lbs_swarm.core.arbiter import WriteArbiter
from lbs_swarm.lm.rope import BlackboardConditionedCausalBlock, CausalTransformerBlock
from lbs_swarm.lm.surprise_clock import ChunkClockTrace, SurpriseClockGate
from lbs_swarm.training.losses import compute_budget_entropy_loss, compute_orthogonality_loss


@dataclass
class SwarmLMConfig:
    """Configuration for Dual-Clock Native SwarmLM v4.0 / v4.1."""

    vocab_size: int = 4096
    d_model: int = 192
    d_swarm: int = 0  # 0 => same as d_model (v4.0); >0 => Bottleneck Swarm subspace (v4.1, e.g. 128)
    num_heads: int = 4
    swarm_num_heads: int = 0  # 0 => same as num_heads; >0 => independent Tensor-Core-aligned head count for Swarm subspace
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
    # v5.0 Surprise-Triggered Asynchronous Slow Clock
    use_surprise_clock: bool = False
    allow_deep_burst: bool = False  # False => T in {0, 1}; True => 3-speed T in {0, 1, 2}
    target_wake_rate: float = 0.50  # target avg Swarm steps per non-bootstrap chunk boundary
    lambda_wake: float = 0.25
    surprise_threshold: float = 0.50
    deep_burst_threshold: float = 0.50
    always_wake_first_chunk: bool = True
    # v6.0 Infinite-Horizon Multi-Timescale Streaming Blackboard
    use_multitimescale_slots: bool = False
    # v6.2 Scale-Ready Cloud Training (DDP / bf16 / torch.compile / 125M memory headroom)
    use_grad_checkpointing: bool = False


@dataclass
class SwarmLMOutput:
    """Forward output of SwarmLM v4.0–v6.0."""

    logits: torch.Tensor  # (B, L, V)
    jepa_loss: torch.Tensor  # scalar
    step_deltas: List[torch.Tensor]
    step_alphas: List[torch.Tensor]
    mean_bid_weights: Optional[Dict[str, float]] = None
    wake_loss: Optional[torch.Tensor] = None
    wake_rate: Optional[float] = None
    deep_burst_rate: Optional[float] = None
    avg_swarm_steps: Optional[float] = None
    chunk_clock_trace: Optional[List[ChunkClockTrace]] = None
    final_board: Optional[torch.Tensor] = None  # (B, S, ds) post-window persistent state for streaming
    final_chunk_gist: Optional[torch.Tensor] = None  # (B, ds) last chunk gist for cross-window drift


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
        swarm_heads = config.swarm_num_heads if config.swarm_num_heads > 0 else config.num_heads
        self.swarm_num_heads = swarm_heads
        self.init_board = nn.Parameter(torch.randn(1, config.num_slots, ds) * 0.02)
        if config.agent_roster == "triad":
            # v4.2 Complementary Triad: prunes redundant Explorer (global attention already in fast RoPE layers)
            agent_list = [
                FormalizerAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Formalizer"),
                MemoryAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Memory"),
                CriticAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Critic"),
            ]
        elif config.agent_roster == "quad":
            agent_list = [
                ExplorerAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Explorer"),
                FormalizerAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Formalizer"),
                MemoryAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Memory"),
                CriticAgent(d_model=ds, num_heads=swarm_heads, dropout=config.dropout, name="Critic"),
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
            num_slots=config.num_slots,
            use_multitimescale_slots=config.use_multitimescale_slots,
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

        # v5.0 Surprise-Triggered Asynchronous Slow Clock Controller
        if config.use_surprise_clock:
            if not config.use_jepa:
                raise ValueError("SwarmLM v5.0 use_surprise_clock=True requires use_jepa=True.")
            self.surprise_clock: Optional[SurpriseClockGate] = SurpriseClockGate(
                d_swarm=ds,
                allow_deep_burst=config.allow_deep_burst,
                always_wake_first_chunk=config.always_wake_first_chunk,
            )
        else:
            self.surprise_clock = None

        # Clock 1B: Blackboard-Conditioned Causal Upper Decoder
        self.upper = nn.ModuleList(
            [
                BlackboardConditionedCausalBlock(
                    d,
                    config.num_heads,
                    config.d_ff,
                    d_swarm=ds,
                    swarm_num_heads=swarm_heads,
                    dropout=config.dropout,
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
        clock_mode: str = "surprise",
        wake_threshold: Optional[float] = None,
        deep_threshold: Optional[float] = None,
        random_wake_prob: Optional[float] = None,
        return_clock_trace: bool = False,
        use_soft_gate: bool = False,
        init_board_state: Optional[torch.Tensor] = None,
        prev_chunk_gist: Optional[torch.Tensor] = None,
        warm_mask: Optional[torch.Tensor] = None,
        return_final_board: bool = False,
        collect_metrics: bool = True,
    ) -> SwarmLMOutput:
        """
        Strictly causal forward pass:
          Chunk c tokens ONLY attend to past tokens (<= t) AND blackboard B^(c) computed from chunks < c.
          When config.use_surprise_clock=True (v5.0), System-2 fires asynchronously based on causal
          JEPA predictive surprise & topic drift, with physical Gather-Scatter sparse execution at eval.
          When init_board_state / return_final_board are used (v6.0), the O(1) persistent blackboard
          streams seamlessly across arbitrarily many consecutive windows without KV-cache growth.
        """
        bsz, seq_len = input_ids.shape
        c_size = self.config.chunk_size
        steps = num_delib_steps if num_delib_steps is not None else self.config.num_delib_steps

        # 1) Fast System-1 Causal Stem
        h = self.emb_drop(self.tok_emb(input_ids))
        use_ckpt = self.training and self.config.use_grad_checkpointing and torch.is_grad_enabled()
        for blk in self.stem:
            if use_ckpt:
                h = grad_checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)

        # 2) Slow System-2 Persistent Cross-Chunk Swarm Deliberation (in compressed d_swarm subspace)
        h_swarm = self.swarm_down(h) if self.swarm_down is not None else h
        num_chunks = math.ceil(seq_len / c_size)
        cold_board = self.init_board.to(dtype=h_swarm.dtype).expand(bsz, -1, -1).contiguous()
        if init_board_state is not None:
            init_board_cast = init_board_state.to(device=cold_board.device, dtype=cold_board.dtype)
            if warm_mask is not None:
                wm = warm_mask.to(device=cold_board.device, dtype=cold_board.dtype).view(bsz, 1, 1)
                board = wm * init_board_cast + (1.0 - wm) * cold_board
            else:
                board = init_board_cast
        else:
            board = cold_board
        boards_per_chunk: List[torch.Tensor] = [board]  # Chunk 0 sees B^(0) (or carried prev_board)

        all_deltas: List[torch.Tensor] = []
        all_alphas: List[torch.Tensor] = []
        chunk_summaries: List[torch.Tensor] = []

        # v5.0 Surprise Clock telemetry
        soft_step_expectations: List[torch.Tensor] = []
        hard_wake_records: List[torch.Tensor] = []
        hard_deep_records: List[torch.Tensor] = []
        clock_traces: List[ChunkClockTrace] = []

        w_thr = wake_threshold if wake_threshold is not None else self.config.surprise_threshold
        d_thr = deep_threshold if deep_threshold is not None else self.config.deep_burst_threshold
        use_sparse_exec = (
            (not self.training)
            or (not torch.is_grad_enabled())
            or (clock_mode not in ("surprise", "warmup"))
        )

        # Precompute chunk slices strictly within valid token bounds
        for c_idx in range(num_chunks):
            c_start = c_idx * c_size
            c_end = min(seq_len, (c_idx + 1) * c_size)
            c_slice = h_swarm[:, c_start:c_end, :].contiguous()
            g_curr = c_slice.mean(dim=1)
            chunk_summaries.append(g_curr)

            # Update persistent blackboard AFTER chunk c_idx:
            # - For c_idx < num_chunks - 1: feeds chunk c_idx + 1 inside this window
            # - For c_idx == num_chunks - 1 with return_final_board=True: produces final_board for next window!
            need_update = (c_idx < num_chunks - 1) or return_final_board
            if need_update:
                if self.surprise_clock is None:
                    board, d_list, a_list = self._deliberate_chunk(
                        board, c_slice, num_steps=steps, mask_agent_id=mask_agent_id
                    )
                    if c_idx < num_chunks - 1:
                        boards_per_chunk.append(board)
                    all_deltas.extend(d_list)
                    all_alphas.extend(a_list)
                else:
                    assert self.jepa_predictor is not None
                    if c_idx > 0:
                        g_prev = chunk_summaries[-2]
                    elif prev_chunk_gist is not None:
                        g_prev = prev_chunk_gist
                    else:
                        g_prev = None
                    g_pred = self.jepa_predictor(board.mean(dim=1))
                    is_cold_first = (c_idx == 0) and (init_board_state is None)

                    p_wake, z_jepa, s_jepa, s_drift = self.surprise_clock.compute_wake_prob(
                        g_curr=g_curr,
                        g_pred=g_pred,
                        g_prev=g_prev,
                        is_first_chunk=is_cold_first,
                    )
                    if (
                        c_idx == 0
                        and init_board_state is not None
                        and warm_mask is not None
                        and self.config.always_wake_first_chunk
                    ):
                        wm_bool = warm_mask.to(device=p_wake.device, dtype=torch.bool)
                        p_wake = torch.where(wm_bool, p_wake, torch.ones_like(p_wake))

                    # Determine binary wake decision according to clock_mode
                    if clock_mode in ("always_on", "warmup"):
                        wake_mask = torch.ones_like(p_wake)
                    elif clock_mode == "always_off":
                        wake_mask = torch.zeros_like(p_wake)
                    elif clock_mode == "random":
                        if is_cold_first and self.config.always_wake_first_chunk and w_thr < 1.0:
                            wake_mask = torch.ones_like(p_wake)
                        else:
                            rp = random_wake_prob if random_wake_prob is not None else self.config.target_wake_rate
                            wake_mask = (torch.rand_like(p_wake) < rp).to(p_wake.dtype)
                    elif clock_mode == "inverted":
                        if is_cold_first and self.config.always_wake_first_chunk and w_thr < 1.0:
                            wake_mask = torch.ones_like(p_wake)
                        else:
                            wake_mask = ((1.0 - p_wake) > w_thr).to(p_wake.dtype)
                    elif clock_mode == "surprise":
                        wake_mask = (p_wake > w_thr).to(p_wake.dtype)
                    else:
                        raise ValueError(
                            f"Unknown clock_mode={clock_mode}. Expected surprise|warmup|always_on|always_off|random|inverted."
                        )

                    p_deep_val = torch.zeros_like(p_wake)
                    deep_mask = torch.zeros_like(p_wake)

                    if not use_sparse_exec:
                        # Training path: developmental warmup (100% sync + EMA calibration), soft-gate, or hard STE
                        b_step1, d1_list, a1_list = self._deliberate_chunk(
                            board, c_slice, num_steps=1, mask_agent_id=mask_agent_id
                        )
                        all_deltas.extend(d1_list)
                        all_alphas.extend(a1_list)

                        if clock_mode == "warmup":
                            board_after_1 = b_step1
                        else:
                            if use_soft_gate:
                                g_wake = p_wake.to(board.dtype).view(bsz, 1, 1)
                            else:
                                g_wake = (wake_mask - p_wake.detach() + p_wake).to(board.dtype).view(bsz, 1, 1)
                            board_after_1 = board + g_wake * (b_step1 - board)

                        if self.config.allow_deep_burst and clock_mode != "warmup":
                            p_deep_cond, _ = self.surprise_clock.compute_deep_prob(z_jepa, board, b_step1)
                            p_deep_val = p_wake * p_deep_cond
                            deep_mask = ((wake_mask > 0.5) & (p_deep_cond > d_thr)).to(p_wake.dtype)

                            # Candidate sparse Step-2 during training (avoids wasted compute on clearly sleeping items)
                            cand_idx = ((p_wake > 0.30) | (deep_mask > 0.5)).nonzero(as_tuple=True)[0]
                            if cand_idx.numel() == bsz:
                                b_step2, _, _ = self._deliberate_chunk(
                                    board_after_1, c_slice, num_steps=1, mask_agent_id=mask_agent_id
                                )
                            elif cand_idx.numel() > 0:
                                b_c_in = board_after_1.index_select(0, cand_idx).contiguous()
                                c_c_in = c_slice.index_select(0, cand_idx).contiguous()
                                b_c_out, _, _ = self._deliberate_chunk(
                                    b_c_in, c_c_in, num_steps=1, mask_agent_id=mask_agent_id
                                )
                                b_step2 = board_after_1.clone()
                                b_step2.index_copy_(0, cand_idx, b_c_out.to(b_step2.dtype))
                            else:
                                b_step2 = board_after_1

                            if use_soft_gate:
                                g_deep = p_deep_val.to(board.dtype).view(bsz, 1, 1)
                            else:
                                g_deep = (deep_mask - p_deep_val.detach() + p_deep_val).to(board.dtype).view(bsz, 1, 1)
                            board = board_after_1 + g_deep * (b_step2 - board_after_1)
                        else:
                            board = board_after_1

                        if clock_mode != "warmup" and not (is_cold_first and self.config.always_wake_first_chunk):
                            soft_step_expectations.append(p_wake + p_deep_val)
                    elif bsz == 1:
                        # Zero-sync B=1 streaming fast path: avoids .nonzero() / index_select / index_copy_
                        if float(wake_mask[0].item()) > 0.5:
                            b_sub1, d1_list, a1_list = self._deliberate_chunk(
                                board, c_slice, num_steps=1, mask_agent_id=mask_agent_id
                            )
                            all_deltas.extend(d1_list)
                            all_alphas.extend(a1_list)
                            if self.config.allow_deep_burst:
                                p_deep_cond_sub, _ = self.surprise_clock.compute_deep_prob(z_jepa, board, b_sub1)
                                p_deep_val = p_wake * p_deep_cond_sub
                                if clock_mode == "inverted":
                                    fire_deep = float((1.0 - p_deep_cond_sub[0]).item()) > d_thr
                                elif clock_mode == "random":
                                    fire_deep = random.random() < 0.25
                                elif clock_mode == "always_on" and d_thr <= 0.0:
                                    fire_deep = True
                                else:
                                    fire_deep = float(p_deep_cond_sub[0].item()) > d_thr
                                if fire_deep:
                                    b_sub2, _, a2_list = self._deliberate_chunk(
                                        b_sub1, c_slice, num_steps=1, mask_agent_id=mask_agent_id
                                    )
                                    board = b_sub2
                                    deep_mask.fill_(1.0)
                                    all_alphas.extend(a2_list)
                                else:
                                    board = b_sub1
                            else:
                                board = b_sub1
                    else:
                        # Physical Gather-Scatter Sparse Execution (zero Swarm compute for sleeping items!)
                        wake_idx = (wake_mask > 0.5).nonzero(as_tuple=True)[0]
                        if wake_idx.numel() > 0:
                            if wake_idx.numel() == bsz:
                                b_sub1, d1_list, a1_list = self._deliberate_chunk(
                                    board, c_slice, num_steps=1, mask_agent_id=mask_agent_id
                                )
                                board_before_sub = board
                                board_after_1 = b_sub1
                            else:
                                b_in = board.index_select(0, wake_idx).contiguous()
                                c_in = c_slice.index_select(0, wake_idx).contiguous()
                                b_sub1, d1_list, a1_list = self._deliberate_chunk(
                                    b_in, c_in, num_steps=1, mask_agent_id=mask_agent_id
                                )
                                board_before_sub = b_in
                                board_after_1 = board.clone()
                                board_after_1.index_copy_(0, wake_idx, b_sub1.to(board_after_1.dtype))

                            all_deltas.extend(d1_list)
                            all_alphas.extend(a1_list)

                            if self.config.allow_deep_burst:
                                z_sub = z_jepa.index_select(0, wake_idx)
                                p_deep_cond_sub, _ = self.surprise_clock.compute_deep_prob(
                                    z_sub, board_before_sub, b_sub1
                                )
                                p_deep_val = torch.zeros_like(p_wake)
                                p_deep_val.index_copy_(
                                    0,
                                    wake_idx,
                                    (p_wake.index_select(0, wake_idx) * p_deep_cond_sub).to(p_deep_val.dtype),
                                )

                                if clock_mode == "inverted":
                                    d_sub_mask = ((1.0 - p_deep_cond_sub) > d_thr).to(p_wake.dtype)
                                elif clock_mode == "random":
                                    d_sub_mask = (torch.rand_like(p_deep_cond_sub) < 0.25).to(p_wake.dtype)
                                elif clock_mode == "always_on" and d_thr <= 0.0:
                                    d_sub_mask = torch.ones_like(p_deep_cond_sub)
                                else:
                                    d_sub_mask = (p_deep_cond_sub > d_thr).to(p_wake.dtype)

                                deep_rel_idx = (d_sub_mask > 0.5).nonzero(as_tuple=True)[0]
                                if deep_rel_idx.numel() > 0:
                                    deep_global_idx = wake_idx.index_select(0, deep_rel_idx)
                                    b_d_in = b_sub1.index_select(0, deep_rel_idx).contiguous()
                                    c_d_in = c_slice.index_select(0, deep_global_idx).contiguous()
                                    b_sub2, _, a2_list = self._deliberate_chunk(
                                        b_d_in, c_d_in, num_steps=1, mask_agent_id=mask_agent_id
                                    )
                                    board = board_after_1.clone()
                                    board.index_copy_(0, deep_global_idx, b_sub2.to(board.dtype))
                                    deep_mask.index_fill_(0, deep_global_idx, 1.0)
                                    all_alphas.extend(a2_list)
                                else:
                                    board = board_after_1
                            else:
                                board = board_after_1

                    if c_idx < num_chunks - 1:
                        boards_per_chunk.append(board)
                    hard_wake_records.append(wake_mask.detach())
                    hard_deep_records.append(deep_mask.detach())

                    if return_clock_trace:
                        clock_traces.append(
                            ChunkClockTrace(
                                chunk_idx=c_idx,
                                jepa_surprise=round(float(s_jepa.detach().mean().item()), 4),
                                topic_drift=round(float(s_drift.detach().mean().item()), 4),
                                wake_prob=round(float(p_wake.detach().mean().item()), 4),
                                deep_prob=round(float(p_deep_val.detach().mean().item()), 4),
                                steps_taken=round(float((wake_mask + deep_mask).detach().mean().item()), 4),
                            )
                        )

        chunk_boards = torch.stack(boards_per_chunk, dim=1)  # (B, N_c, S, ds)
        final_board_out = board if return_final_board else None
        final_gist_out = chunk_summaries[-1].detach() if (return_final_board and chunk_summaries) else None

        # 3) Multi-Horizon Chunk-JEPA Lookahead Loss (computed in fp32 for bf16/fp16 AMP stability):
        #    - Short horizon: B^(c+1) predicts stop_grad(mean(chunk c+1))
        #    - Cross-window (v6.0): warm carried B^(0) also predicts chunk 0!
        #    - Macro horizon (v4.1): B^(c+1) also predicts stop_grad(mean(chunks c+1 .. c+M))
        jepa_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        if self.jepa_predictor is not None and num_chunks > 1:
            board_means = [boards_per_chunk[c_idx].mean(dim=1) for c_idx in range(1, num_chunks)]
            pred_short = torch.stack([self.jepa_predictor(bm) for bm in board_means], dim=1)
            tgt_short = torch.stack(chunk_summaries[1:], dim=1).detach()
            short_loss = (1.0 - F.cosine_similarity(pred_short.float(), tgt_short.float(), dim=-1, eps=1e-6)).mean()

            # v6.0 Cross-Window Chunk-0 JEPA supervision on warm streams (branchless for torch.compile!)
            if init_board_state is not None:
                pred_c0 = self.jepa_predictor(boards_per_chunk[0].mean(dim=1))
                tgt_c0 = chunk_summaries[0].detach()
                c0_err = 1.0 - F.cosine_similarity(pred_c0.float(), tgt_c0.float(), dim=-1, eps=1e-6)
                if warm_mask is not None:
                    wm_f = warm_mask.to(device=c0_err.device, dtype=torch.float32)
                    wm_sum = wm_f.sum()
                    c0_loss = (c0_err * wm_f).sum() / wm_sum.clamp_min(1.0)
                    has_warm = (wm_sum > 0).to(short_loss.dtype)
                    short_loss = short_loss + has_warm * ((c0_loss - short_loss) / float(num_chunks))
                else:
                    short_loss = ((num_chunks - 1) * short_loss + c0_err.mean()) / float(num_chunks)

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
                macro_loss = (1.0 - F.cosine_similarity(mp.float(), mt.float(), dim=-1, eps=1e-6)).mean()
                jepa_loss = 0.6 * short_loss + 0.4 * macro_loss

        # 4) Fast System-1 Blackboard-Conditioned Causal Upper Decoder
        for blk in self.upper:
            if use_ckpt:
                h = grad_checkpoint(blk, h, chunk_boards, c_size, use_reentrant=False)
            else:
                h = blk(h, chunk_boards=chunk_boards, chunk_size=c_size)

        logits = self.lm_head(self.final_norm(h))  # (B, L, V)

        mean_bids = None
        if collect_metrics and all_alphas:
            # Concatenate along sample axis to support variable batch sizes under v5.0 sparse gather-scatter
            avg_a = torch.cat(all_alphas, dim=0).float().mean(dim=0).detach().cpu().tolist()
            mean_bids = {name: round(val, 4) for name, val in zip(self.agent_names, avg_a)}

        wake_loss: Optional[torch.Tensor] = None
        wake_rate: Optional[float] = None
        deep_burst_rate: Optional[float] = None
        avg_swarm_steps: Optional[float] = None
        if self.surprise_clock is not None and hard_wake_records:
            if collect_metrics:
                wake_t = torch.stack(hard_wake_records, dim=0).float()
                deep_t = torch.stack(hard_deep_records, dim=0).float()
                wake_rate = float(wake_t.mean().item())
                deep_burst_rate = float(deep_t.mean().item())
                avg_swarm_steps = float((wake_t + deep_t).mean().item())
            if soft_step_expectations:
                mean_soft_steps = torch.stack(soft_step_expectations, dim=0).float().mean()
                wake_loss = (mean_soft_steps - self.config.target_wake_rate) ** 2
            else:
                wake_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)

        return SwarmLMOutput(
            logits=logits,
            jepa_loss=jepa_loss,
            step_deltas=all_deltas,
            step_alphas=all_alphas,
            mean_bid_weights=mean_bids,
            wake_loss=wake_loss,
            wake_rate=wake_rate,
            deep_burst_rate=deep_burst_rate,
            avg_swarm_steps=avg_swarm_steps,
            chunk_clock_trace=clock_traces if return_clock_trace else None,
            final_board=final_board_out,
            final_chunk_gist=final_gist_out,
        )


def compute_swarmlm_loss(
    model: SwarmLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    out: SwarmLMOutput,
    forced_cf_agent_id: Optional[int] = None,
    init_board_state: Optional[torch.Tensor] = None,
    warm_mask: Optional[torch.Tensor] = None,
    cf_model: Optional[SwarmLM] = None,
    collect_metrics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute NLL + Chunk-JEPA + Orthogonality + Budget + Wake Homeostasis + Zero-Centered Counterfactual LOO.
    All scalar loss terms are evaluated in fp32 for CUDA bf16/fp16 AMP stability.
    Pass `cf_model=raw_model` when training under PyTorch DDP so the no-grad counterfactual pass
    never triggers cross-rank DDP bucket desynchronization.
    """
    raw_m = cf_model if cf_model is not None else model
    cfg = raw_m.config
    nll = F.cross_entropy(out.logits.float().reshape(-1, out.logits.shape[-1]), targets.reshape(-1))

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
    jepa = out.jepa_loss.float() if cfg.use_jepa else torch.zeros_like(nll)
    wake = (
        out.wake_loss.float()
        if cfg.use_surprise_clock and cfg.lambda_wake > 0 and out.wake_loss is not None
        else torch.zeros_like(nll)
    )

    cf_loss = torch.zeros_like(nll)
    run_cf = (
        cfg.lambda_cf > 0
        and out.step_alphas
        and (forced_cf_agent_id is not None or random.random() < cfg.cf_prob)
    )
    if run_cf:
        j = forced_cf_agent_id if forced_cf_agent_id is not None else random.randrange(raw_m.num_agents)
        with torch.no_grad():
            cf_out = raw_m(
                input_ids,
                mask_agent_id=j,
                init_board_state=init_board_state,
                warm_mask=warm_mask,
                collect_metrics=False,
            )
            cf_nll = F.cross_entropy(
                cf_out.logits.float().reshape(-1, cf_out.logits.shape[-1]), targets.reshape(-1)
            )
        u_j = cf_nll.detach() - nll
        margin_pen = F.relu(cfg.cf_margin - u_j)
        mean_alpha_j = torch.cat([a[:, j].float() for a in out.step_alphas], dim=0).mean()
        base_share = 1.0 / float(raw_m.num_agents)
        target_alpha = torch.clamp(base_share + base_share * torch.tanh(4.0 * u_j.detach()), 0.08, 0.60)
        cf_loss = margin_pen + 0.5 * F.mse_loss(mean_alpha_j, target_alpha)

    total = (
        nll
        + cfg.lambda_jepa * jepa
        + cfg.lambda_orth * orth
        + cfg.lambda_budget * budget
        + cfg.lambda_wake * wake
        + cfg.lambda_cf * cf_loss
    )
    if not collect_metrics:
        return total, {}
    metrics = {
        "loss_total": float(total.detach().item()),
        "nll": float(nll.detach().item()),
        "jepa": float(jepa.detach().item()),
        "orth": float(orth.detach().item()),
        "cf": float(cf_loss.detach().item()),
    }
    if cfg.use_surprise_clock:
        metrics["wake_loss"] = float(wake.detach().item())
        metrics["wake_rate"] = float(out.wake_rate or 0.0)
        metrics["deep_rate"] = float(out.deep_burst_rate or 0.0)
        metrics["avg_steps"] = float(out.avg_swarm_steps or 0.0)
    return total, metrics
