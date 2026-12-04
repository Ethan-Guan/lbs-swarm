"""
Zero-Overhead Logit Lens Semantic Probe & Latent Safety Monitor for SwarmLM v4.x.

Projects the Slow Swarm's persistent blackboard B^(c) and each specialist's candidate write ΔB_i^(c)
directly into the LM vocabulary space by reusing the model's own learned bottleneck up-projection
(upper[0].bb_out_up), final_norm, and tied lm_head — ZERO extra parameters, ZERO extra training!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F

from lbs_swarm.lm.swarmlm import SwarmLM


@dataclass
class ChunkProbeSnapshot:
    """Human-readable Logit Lens semantic readout of a single chunk boundary."""

    chunk_idx: int
    board_top_tokens: List[str]
    agent_top_tokens: Dict[str, List[str]]
    bid_weights: Dict[str, float]
    delta_norms: Dict[str, float]
    max_norm_ratio: float  # Safety/drift monitor: max agent norm / mean agent norm


class BlackboardLogitLens:
    """Zero-parameter Logit Lens projecting latent blackboard writes to human-readable vocabulary tokens."""

    def __init__(self, model: SwarmLM, decode_token_fn: Optional[Callable[[int], str]] = None) -> None:
        self.model = model
        self.decode_token_fn = decode_token_fn or (lambda tid: f"<tok_{tid}>")

    def _project_to_vocab_logits(self, vec_ds: torch.Tensor) -> torch.Tensor:
        """
        Map a vector/slot tensor of shape (..., d_swarm) into vocabulary logits (..., vocab_size)
        using existing trained projections: upper[0].bb_out_up (if bottleneck) -> final_norm -> lm_head.
        """
        h = vec_ds
        upper0 = self.model.upper[0]
        if getattr(upper0, "use_bottleneck", False):
            h = upper0.bb_out_up(h)
        h = self.model.final_norm(h)
        return self.model.lm_head(h)

    def _top_k_tokens(self, vec_ds: torch.Tensor, top_k: int = 5) -> List[str]:
        logits = self._project_to_vocab_logits(vec_ds)  # (V,)
        top_ids = logits.topk(top_k, dim=-1).indices.detach().cpu().tolist()
        return [self.decode_token_fn(int(tid)).strip() or repr(self.decode_token_fn(int(tid))) for tid in top_ids]

    @torch.no_grad()
    def inspect_sequence(
        self,
        input_ids: torch.Tensor,
        num_delib_steps: Optional[int] = None,
        top_k: int = 5,
    ) -> List[ChunkProbeSnapshot]:
        """
        Run a single sequence (shape (1, L)) through SwarmLM and decode what each specialist
        wrote onto the persistent blackboard at every chunk boundary.
        """
        assert input_ids.shape[0] == 1, "inspect_sequence expects batch_size=1"
        was_training = self.model.training
        self.model.eval()

        m = self.model
        c_size = m.config.chunk_size
        steps = num_delib_steps if num_delib_steps is not None else m.config.num_delib_steps

        h = m.tok_emb(input_ids)
        for blk in m.stem:
            h = blk(h)
        h_swarm = m.swarm_down(h) if m.swarm_down is not None else h

        seq_len = input_ids.shape[1]
        num_chunks = (seq_len + c_size - 1) // c_size
        board = m.init_board.expand(1, -1, -1).contiguous()

        snapshots: List[ChunkProbeSnapshot] = []
        for c_idx in range(num_chunks - 1):
            c_start = c_idx * c_size
            c_end = min(seq_len, (c_idx + 1) * c_size)
            c_slice = h_swarm[:, c_start:c_end, :].contiguous()

            board, d_list, a_list = m._deliberate_chunk(board, c_slice, num_steps=steps)
            last_deltas = d_list[-1][0]  # (K, S, ds)
            last_alphas = a_list[-1][0].detach().cpu().tolist()  # [K]

            board_mean = board[0].mean(dim=0)  # (ds,)
            board_toks = self._top_k_tokens(board_mean, top_k=top_k)

            agent_toks: Dict[str, List[str]] = {}
            norms: Dict[str, float] = {}
            bids: Dict[str, float] = {}
            for i, name in enumerate(m.agent_names):
                delta_mean = last_deltas[i].mean(dim=0)
                agent_toks[name] = self._top_k_tokens(delta_mean, top_k=top_k)
                norms[name] = round(float(last_deltas[i].norm().item()), 4)
                bids[name] = round(float(last_alphas[i]), 4)

            norm_vals = list(norms.values())
            mean_norm = sum(norm_vals) / max(len(norm_vals), 1)
            max_ratio = round(max(norm_vals) / max(mean_norm, 1e-6), 3) if norm_vals else 1.0

            snapshots.append(
                ChunkProbeSnapshot(
                    chunk_idx=c_idx + 1,
                    board_top_tokens=board_toks,
                    agent_top_tokens=agent_toks,
                    bid_weights=bids,
                    delta_norms=norms,
                    max_norm_ratio=max_ratio,
                )
            )

        if was_training:
            self.model.train()
        return snapshots
