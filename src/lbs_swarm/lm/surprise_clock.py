"""
SwarmLM v5.0: Surprise-Triggered Asynchronous Slow Clock Controller.

First-principles Predictive Processing interrupt controller for Dual-Clock SwarmLM:
  - Uses strictly causal top-down Chunk-JEPA prediction error (Free-Energy surprise)
    and bottom-up semantic topic drift to gate when System-2 (Heterogeneous Latent
    Blackboard Swarm) sleeps (0 steps), wakes (1 step), or enters deep burst (2 steps).
  - Self-calibrating EMA Z-score normalization prevents threshold collapse as JEPA
    sharpens across training epochs.
  - Ultra-lightweight (~140 params) with Straight-Through Estimator (STE) during training
    and physical Gather-Scatter sparse execution at inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChunkClockTrace:
    """Per-chunk telemetry for Surprise-Triggered Asynchronous Slow Clock."""

    chunk_idx: int
    jepa_surprise: float
    topic_drift: float
    wake_prob: float
    deep_prob: float
    steps_taken: float


class SurpriseClockGate(nn.Module):
    """
    Strictly causal Predictive-Surprise Interrupt Controller for SwarmLM v5.0.

    Signals at chunk boundary c (before updating B^(c) -> B^(c+1)):
      1) Top-Down JEPA Predictive Surprise: s_jepa = 1 - cos(f_JEPA(mean(B^(c))), g_c)
      2) Bottom-Up Semantic Topic Drift:    s_drift = 1 - cos(g_c, g_{c-1})
      3) Contextual Residual Sensor:        v_res^T LayerNorm(g_c - g_hat_c)
    """

    def __init__(
        self,
        d_swarm: int,
        allow_deep_burst: bool = False,
        always_wake_first_chunk: bool = True,
        ema_momentum: float = 0.05,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_swarm = d_swarm
        self.allow_deep_burst = allow_deep_burst
        self.always_wake_first_chunk = always_wake_first_chunk
        self.ema_momentum = ema_momentum
        self.temperature = temperature

        # Tier-1 Wake Gate (~135 params): positive softplus weights guarantee monotonic surprise bias
        self.jepa_weight_raw = nn.Parameter(torch.tensor(0.55))   # softplus ≈ 1.00
        self.drift_weight_raw = nn.Parameter(torch.tensor(-0.35))  # softplus ≈ 0.53
        self.res_norm = nn.LayerNorm(d_swarm)
        self.res_sensor = nn.Linear(d_swarm, 1, bias=False)
        nn.init.normal_(self.res_sensor.weight, mean=0.0, std=0.02)
        self.wake_bias = nn.Parameter(torch.tensor(0.0))

        # Tier-2 Optional Deep Burst Gate (1 -> 2 steps for high-surprise + high-revision chunks)
        self.deep_jepa_weight_raw = nn.Parameter(torch.tensor(0.55))
        self.deep_energy_weight_raw = nn.Parameter(torch.tensor(0.10))
        self.deep_bias = nn.Parameter(torch.tensor(-1.35))

        # Self-calibrating EMA buffers (frozen in eval mode)
        self.register_buffer("ema_jepa_mean", torch.tensor(0.50))
        self.register_buffer("ema_jepa_var", torch.tensor(0.05))
        self.register_buffer("ema_drift_mean", torch.tensor(0.30))
        self.register_buffer("ema_drift_var", torch.tensor(0.05))
        self.register_buffer("ema_energy_mean", torch.tensor(0.25))
        self.register_buffer("ema_energy_var", torch.tensor(0.05))
        self.register_buffer("ema_init_wake", torch.tensor(0, dtype=torch.long))
        self.register_buffer("ema_init_drift", torch.tensor(0, dtype=torch.long))
        self.register_buffer("ema_init_energy", torch.tensor(0, dtype=torch.long))

    @torch.no_grad()
    def _update_ema(
        self,
        val: torch.Tensor,
        mean_buf: torch.Tensor,
        var_buf: torch.Tensor,
        init_buf: torch.Tensor,
    ) -> None:
        if val.numel() == 0:
            return
        v_mean = val.detach().float().mean()
        v_var = val.detach().float().var(unbiased=False).clamp_min(1e-4)
        if int(init_buf.item()) == 0:
            mean_buf.copy_(v_mean.to(mean_buf.dtype))
            var_buf.copy_(v_var.to(var_buf.dtype))
            init_buf.fill_(1)
        else:
            m = self.ema_momentum
            mean_buf.mul_(1.0 - m).add_(v_mean.to(mean_buf.dtype) * m)
            var_buf.mul_(1.0 - m).add_(v_var.to(var_buf.dtype) * m)

    def compute_wake_prob(
        self,
        g_curr: torch.Tensor,
        g_pred: torch.Tensor,
        g_prev: Optional[torch.Tensor] = None,
        is_first_chunk: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute strictly causal Tier-1 wake probability p_wake in (0, 1) for each item in batch.

        Returns:
            p_wake: (B,) wake probability
            z_jepa: (B,) standardized top-down JEPA surprise
            s_jepa: (B,) raw cosine prediction error in [0, 2]
            s_drift: (B,) raw topic drift in [0, 2]
        """
        g_c_det = g_curr.detach()
        g_p_det = g_pred.detach()
        s_jepa = 1.0 - F.cosine_similarity(g_p_det, g_c_det, dim=-1, eps=1e-6)
        if g_prev is None:
            s_drift = torch.ones_like(s_jepa)
        else:
            s_drift = 1.0 - F.cosine_similarity(g_c_det, g_prev.detach(), dim=-1, eps=1e-6)

        if self.training and torch.is_grad_enabled() and not is_first_chunk:
            self._update_ema(s_jepa, self.ema_jepa_mean, self.ema_jepa_var, self.ema_init_wake)
            self._update_ema(s_drift, self.ema_drift_mean, self.ema_drift_var, self.ema_init_drift)

        z_jepa = ((s_jepa - self.ema_jepa_mean) / torch.sqrt(self.ema_jepa_var + 1e-5)).clamp(-4.0, 4.0)
        z_drift = ((s_drift - self.ema_drift_mean) / torch.sqrt(self.ema_drift_var + 1e-5)).clamp(-4.0, 4.0)

        res = self.res_norm((g_c_det - g_p_det))
        res_score = self.res_sensor(res).squeeze(-1)

        w_jepa = F.softplus(self.jepa_weight_raw)
        w_drift = F.softplus(self.drift_weight_raw)
        logit = w_jepa * z_jepa + w_drift * z_drift + res_score + self.wake_bias
        p_wake = torch.sigmoid(logit / max(self.temperature, 1e-3))

        if is_first_chunk and self.always_wake_first_chunk:
            p_wake = torch.ones_like(p_wake)

        return p_wake, z_jepa, s_jepa, s_drift

    def compute_deep_prob(
        self,
        z_jepa: torch.Tensor,
        board_before: torch.Tensor,
        board_after_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute conditional Tier-2 Deep Burst probability P(step 2 | woke on step 1).

        Driven by high initial JEPA surprise + high Step-1 blackboard revision energy.
        """
        delta_norm = (board_after_1.detach() - board_before.detach()).norm(dim=-1).mean(dim=-1)
        base_norm = board_before.detach().norm(dim=-1).mean(dim=-1).clamp_min(1e-4)
        energy = delta_norm / base_norm

        if self.training and torch.is_grad_enabled() and energy.numel() > 1:
            self._update_ema(energy, self.ema_energy_mean, self.ema_energy_var, self.ema_init_energy)

        z_energy = ((energy - self.ema_energy_mean) / torch.sqrt(self.ema_energy_var + 1e-5)).clamp(-4.0, 4.0)
        u_jepa = F.softplus(self.deep_jepa_weight_raw)
        u_energy = F.softplus(self.deep_energy_weight_raw)
        logit = u_jepa * z_jepa + u_energy * z_energy + self.deep_bias
        p_deep_cond = torch.sigmoid(logit / max(self.temperature, 1e-3))
        return p_deep_cond, energy

    def diagnostic_summary(self) -> dict:
        """Return learned weights and calibration state for analysis."""
        return {
            "w_jepa": round(float(F.softplus(self.jepa_weight_raw).detach().item()), 4),
            "w_drift": round(float(F.softplus(self.drift_weight_raw).detach().item()), 4),
            "wake_bias": round(float(self.wake_bias.detach().item()), 4),
            "ema_jepa_mean": round(float(self.ema_jepa_mean.detach().item()), 4),
            "ema_jepa_std": round(float(torch.sqrt(self.ema_jepa_var + 1e-5).detach().item()), 4),
            "ema_drift_mean": round(float(self.ema_drift_mean.detach().item()), 4),
            "u_jepa": round(float(F.softplus(self.deep_jepa_weight_raw).detach().item()), 4),
            "u_energy": round(float(F.softplus(self.deep_energy_weight_raw).detach().item()), 4),
            "deep_bias": round(float(self.deep_bias.detach().item()), 4),
        }
