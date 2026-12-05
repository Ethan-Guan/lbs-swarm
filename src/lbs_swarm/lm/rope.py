"""Rotary Positional Embeddings (RoPE) and Pre-LN SwiGLU Causal Transformer block shared by SwarmLM & MonoGPT."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lbs_swarm.core.agents import SwiGLU


class RotaryEmbedding(nn.Module):
    """Standard RoPE supporting arbitrary sequence lengths cleanly on Apple MPS / CUDA / CPU."""

    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (L, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (L, head_dim)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE using scaled_dot_product_attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope(seq_len)
        q, k = apply_rope(q, k, cos.to(q.dtype), sin.to(k.dtype))

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, d)
        return self.out_proj(out)


class CausalTransformerBlock(nn.Module):
    """Pre-LN RoPE + SwiGLU causal Transformer block."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.attn_norm(x)))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x


class BlackboardConditionedCausalBlock(nn.Module):
    """
    v4.1 System-1 Upper Decoder Block conditioned strictly causally on the Slow Swarm's
    per-chunk bottleneck blackboard B^(c) ∈ R^(S × d_swarm).
    Uses bottleneck cross-attention + channel-wise learnable residual gate bb_gate ∈ R^d.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        d_swarm: int = 0,
        swarm_num_heads: int = 0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_swarm = d_swarm if d_swarm > 0 else d_model
        self.use_bottleneck = self.d_swarm != d_model
        bb_heads = swarm_num_heads if swarm_num_heads > 0 else num_heads

        self.bb_q_norm = nn.LayerNorm(d_model)
        self.bb_kv_norm = nn.LayerNorm(self.d_swarm)
        if self.use_bottleneck:
            self.bb_q_down = nn.Linear(d_model, self.d_swarm, bias=False)
            self.bb_out_up = nn.Linear(self.d_swarm, d_model, bias=False)
        self.bb_cross = nn.MultiheadAttention(
            embed_dim=self.d_swarm, num_heads=bb_heads, dropout=dropout, batch_first=True
        )
        # v4.1 channel-wise learnable residual gate (lets syntax vs semantic channels blend selectively).
        self.bb_gate = nn.Parameter(torch.full((d_model,), 0.2))

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        chunk_boards: torch.Tensor,
        chunk_size: int,
    ) -> torch.Tensor:
        """
        Args:
            x: Token representations (B, L, d_model).
            chunk_boards: Strictly causal per-chunk blackboards (B, N_c, S, d_swarm),
                where chunk_boards[:, c] was computed ONLY from chunks < c.
            chunk_size: Number of tokens per chunk C.
        """
        bsz, seq_len, d = x.shape
        num_chunks = chunk_boards.shape[1]
        num_slots = chunk_boards.shape[2]

        pad_len = num_chunks * chunk_size - seq_len
        x_padded = F.pad(x, (0, 0, 0, pad_len)) if pad_len > 0 else x

        q_in = self.bb_q_norm(x_padded)
        if self.use_bottleneck:
            q_in = self.bb_q_down(q_in)
        q = q_in.reshape(bsz * num_chunks, chunk_size, self.d_swarm)
        kv = self.bb_kv_norm(chunk_boards).reshape(bsz * num_chunks, num_slots, self.d_swarm)

        bb_out, _ = self.bb_cross(q, kv, kv, need_weights=False)
        if self.use_bottleneck:
            bb_out = self.bb_out_up(bb_out)
        bb_out = bb_out.reshape(bsz, num_chunks * chunk_size, d)[:, :seq_len, :]

        x = x + torch.tanh(self.bb_gate).view(1, 1, d) * self.drop(bb_out)
        x = x + self.drop(self.attn(self.attn_norm(x)))
        x = x + self.drop(self.ffn(self.ffn_norm(x)))
        return x
