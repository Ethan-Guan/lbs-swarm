"""Four architecturally heterogeneous micro-agents with distinct neural inductive biases."""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Compact SwiGLU feed-forward block."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2)
        self.w_down = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class BaseMicroAgent(nn.Module):
    """Abstract base for an independent micro-agent reading (B^(t-1), H_ctx) and emitting ΔB_i^(t)."""

    def __init__(
        self,
        name: str,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.name = name
        self.d_model = d_model
        self.role_embedding = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.read_q_norm = nn.LayerNorm(d_model)
        self.read_kv_norm = nn.LayerNorm(d_model)
        self.ctx_read = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.write_norm = nn.LayerNorm(d_model)
        self.write_proj = nn.Linear(d_model, d_model)
        # Small-scale init stabilizes early residual deliberation loops.
        nn.init.normal_(self.write_proj.weight, std=0.02)
        nn.init.zeros_(self.write_proj.bias)

    def read_context(
        self,
        blackboard: torch.Tensor,
        context: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attend from role-tagged blackboard slots to task context."""
        tagged = blackboard + self.role_embedding
        q = self.read_q_norm(tagged)
        kv = self.read_kv_norm(context)
        ctx_view, _ = self.ctx_read(
            query=q,
            key=kv,
            value=kv,
            key_padding_mask=ctx_padding_mask,
            need_weights=False,
        )
        return ctx_view

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        blackboard: torch.Tensor,
        context: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx_view = self.read_context(blackboard, context, ctx_padding_mask)
        thought = self.think(blackboard, ctx_view, context)
        return self.write_proj(self.write_norm(thought))


class ExplorerAgent(BaseMicroAgent):
    """Agent 1: Global self-attention hypothesis proposer across all blackboard slots."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        name: str = "Explorer",
    ) -> None:
        super().__init__(name=name, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * 2), dropout=dropout)

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        h = blackboard + ctx_view
        h_n = self.self_norm(h)
        attn_out, _ = self.self_attn(h_n, h_n, h_n, need_weights=False)
        h = h + attn_out
        return h + self.ffn(self.ffn_norm(h))


class FormalizerAgent(BaseMicroAgent):
    """Agent 2: Gated bilinear relational message passing for multi-hop symbolic composition."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        name: str = "Formalizer",
    ) -> None:
        super().__init__(name=name, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.rel_norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        # Explicit multiplicative binding gate (u_i * msg_i) for transitive rule chaining.
        self.bind_proj = nn.Linear(d_model, d_model)
        self.gate_proj = nn.Linear(d_model * 2, d_model)
        self.out_mlp = SwiGLU(d_model, int(d_model * 2), dropout=dropout)
        self.mlp_norm = nn.LayerNorm(d_model)

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_slots, d = blackboard.shape
        h = self.rel_norm(blackboard + ctx_view)

        q = self.q_proj(h).view(bsz, num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, num_slots, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, num_slots, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        rel_weights = F.softmax(scores, dim=-1)
        msg = torch.matmul(rel_weights, v).transpose(1, 2).contiguous().view(bsz, num_slots, d)

        # Bilinear conjunction between receiver slot and aggregated relational message.
        bound = self.bind_proj(h) * msg
        gate = torch.sigmoid(self.gate_proj(torch.cat([h, bound], dim=-1)))
        updated = h + gate * bound
        return updated + self.out_mlp(self.mlp_norm(updated))


class SpatialistAgent(BaseMicroAgent):
    """
    Agent 3 (v2.2 Axial-Spatial Specialist):
    - When spatial_2d=True (e.g. 6x6 Mini-ARC slots): combines local 3x3 depthwise Conv2d
      with Row-wise and Column-wise Axial Multi-Head Self-Attention, natively capturing
      both local neighborhoods and full-row/full-column rules (flips, gravity, cross rays).
    - When spatial_2d=False (1D slots): applies multi-scale 1D depthwise-separable convolutions.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        spatial_2d: bool = False,
        name: str = "Spatialist",
    ) -> None:
        super().__init__(name=name, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.spatial_2d = spatial_2d
        self.in_norm = nn.LayerNorm(d_model)

        if spatial_2d:
            self.dw_conv_3: nn.Module = nn.Conv2d(
                d_model, d_model, kernel_size=3, padding=1, groups=d_model
            )
            self.row_norm = nn.LayerNorm(d_model)
            self.row_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.col_norm = nn.LayerNorm(d_model)
            self.col_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.pw_fuse = nn.Linear(d_model * 3, d_model)
        else:
            self.dw_conv_3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
            self.dw_conv_5: nn.Module = nn.Conv1d(
                d_model, d_model, kernel_size=5, padding=2, groups=d_model
            )
            self.pw_fuse = nn.Linear(d_model * 2, d_model)

        self.local_gate = nn.Linear(d_model * 2, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * 2), dropout=dropout)

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_slots, d = blackboard.shape
        h = self.in_norm(blackboard + ctx_view)

        if self.spatial_2d:
            side = int(math.isqrt(num_slots))
            assert side * side == num_slots, f"spatial_2d=True requires square num_slots, got {num_slots}"

            # 1) Local 3x3 2D neighborhood conv
            x2d = h.transpose(1, 2).contiguous().view(bsz, d, side, side)
            local_feat = self.dw_conv_3(x2d).view(bsz, d, num_slots).transpose(1, 2)

            # 2) Row-wise axial attention: (B*H, W, d)
            rows = self.row_norm(h).reshape(bsz * side, side, d)
            row_out, _ = self.row_attn(rows, rows, rows, need_weights=False)
            row_feat = row_out.reshape(bsz, num_slots, d)

            # 3) Column-wise axial attention: transpose (B, H, W, d) -> (B*W, H, d)
            cols = (
                self.col_norm(h)
                .reshape(bsz, side, side, d)
                .transpose(1, 2)
                .contiguous()
                .reshape(bsz * side, side, d)
            )
            col_out, _ = self.col_attn(cols, cols, cols, need_weights=False)
            col_feat = (
                col_out.reshape(bsz, side, side, d)
                .transpose(1, 2)
                .contiguous()
                .reshape(bsz, num_slots, d)
            )

            fused = F.gelu(self.pw_fuse(torch.cat([local_feat, row_feat, col_feat], dim=-1)))
        else:
            x1d = h.transpose(1, 2)
            b3 = self.dw_conv_3(x1d).transpose(1, 2)
            b5 = self.dw_conv_5(x1d).transpose(1, 2)
            fused = F.gelu(self.pw_fuse(torch.cat([b3, b5], dim=-1)))

        gate = torch.sigmoid(self.local_gate(torch.cat([h, fused], dim=-1)))
        updated = h + gate * fused
        return updated + self.ffn(self.ffn_norm(updated))


class CriticAgent(BaseMicroAgent):
    """
    Agent 4 (v2.1 Peer-Aware Critic):
    Explicit contrastive discrepancy detector that audits EITHER the current blackboard B^(t-1)
    OR the tentative peer-consensus blackboard B_tent = B^(t-1) + mean(peer_deltas) against
    task constraints in H_ctx, emitting targeted corrective deltas.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        name: str = "Critic",
    ) -> None:
        super().__init__(name=name, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.board_norm = nn.LayerNorm(d_model)
        self.ctx_norm = nn.LayerNorm(d_model)
        self.peer_norm = nn.LayerNorm(d_model)

        # Fuse tentative peer proposal shift with current board before auditing against constraints.
        self.peer_fuse = nn.Linear(d_model * 2, d_model)

        # Explicit 4-way contrastive feature vector: [H_audit, H_exp, H_audit - H_exp, H_audit * H_exp].
        self.contrast_proj = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        # Conflict severity gate: selectively amplifies slots showing discrepancy.
        self.conflict_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.refine_norm = nn.LayerNorm(d_model)
        self.refine_ffn = SwiGLU(d_model, int(d_model * 2), dropout=dropout)

    def forward(
        self,
        blackboard: torch.Tensor,
        context: torch.Tensor,
        ctx_padding_mask: Optional[torch.Tensor] = None,
        peer_consensus_delta: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if peer_consensus_delta is not None:
            b_n = self.board_norm(blackboard)
            p_n = self.peer_norm(peer_consensus_delta)
            audit_board = blackboard + self.peer_fuse(torch.cat([b_n, p_n], dim=-1))
        else:
            audit_board = blackboard

        ctx_view = self.read_context(audit_board, context, ctx_padding_mask)
        thought = self.think(audit_board, ctx_view, context)
        return self.write_proj(self.write_norm(thought))

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        b_n = self.board_norm(blackboard)
        c_n = self.ctx_norm(ctx_view)

        diff = b_n - c_n
        prod = b_n * c_n
        contrast = self.contrast_proj(torch.cat([b_n, c_n, diff, prod], dim=-1))

        # Gate corrections toward high-discrepancy slots.
        severity = torch.sigmoid(self.conflict_gate(torch.cat([diff.abs(), contrast], dim=-1)))
        correction = severity * contrast
        return correction + self.refine_ffn(self.refine_norm(correction))


class MemoryAgent(BaseMicroAgent):
    """
    Agent 5 (v3.0 Gated State-Tracking Specialist):
    GRU-inspired persistent state accumulator that tracks sequential variable mutations,
    loop counters, and stepwise execution states across deliberation steps.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        name: str = "Memory",
    ) -> None:
        super().__init__(name=name, d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.board_norm = nn.LayerNorm(d_model)
        self.ctx_norm = nn.LayerNorm(d_model)
        # GRU-style reset & update gates operating over blackboard slots conditioned on context view.
        self.reset_gate = nn.Linear(d_model * 2, d_model)
        self.update_gate = nn.Linear(d_model * 2, d_model)
        self.cand_proj = nn.Linear(d_model * 2, d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * 2), dropout=dropout)

    def think(
        self,
        blackboard: torch.Tensor,
        ctx_view: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        h = self.board_norm(blackboard)
        x = self.ctx_norm(ctx_view)
        hx = torch.cat([h, x], dim=-1)
        r = torch.sigmoid(self.reset_gate(hx))
        z = torch.sigmoid(self.update_gate(hx))
        cand = torch.tanh(self.cand_proj(torch.cat([r * h, x], dim=-1)))
        next_state = (1.0 - z) * h + z * cand
        return (next_state - h) + self.ffn(self.ffn_norm(next_state))


def build_heterogeneous_agents(
    d_model: int,
    num_heads: int = 4,
    dropout: float = 0.0,
    spatial_2d: bool = False,
) -> List[BaseMicroAgent]:
    """Build the canonical 4-agent architecturally heterogeneous swarm (v2.x)."""
    return [
        ExplorerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Explorer"),
        FormalizerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Formalizer"),
        SpatialistAgent(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            spatial_2d=spatial_2d,
            name="Spatialist",
        ),
        CriticAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Critic"),
    ]


def build_v3_gene_pool(
    d_model: int,
    num_heads: int = 4,
    dropout: float = 0.0,
    spatial_2d: bool = False,
) -> List[BaseMicroAgent]:
    """Build the v3.0 6-agent heterogeneous cognitive gene pool for Dynamic Swarm Composition."""
    return [
        ExplorerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Explorer_A"),
        ExplorerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Explorer_B"),
        FormalizerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Formalizer"),
        SpatialistAgent(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            spatial_2d=spatial_2d,
            name="Spatialist",
        ),
        MemoryAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Memory"),
        CriticAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name="Critic"),
    ]


def build_homogeneous_agents(
    num_agents: int,
    d_model: int,
    num_heads: int = 4,
    dropout: float = 0.0,
) -> List[BaseMicroAgent]:
    """Build an ablation swarm of K architecturally identical Explorer agents (independent weights)."""
    return [
        ExplorerAgent(d_model=d_model, num_heads=num_heads, dropout=dropout, name=f"HomoAgent_{i}")
        for i in range(num_agents)
    ]
