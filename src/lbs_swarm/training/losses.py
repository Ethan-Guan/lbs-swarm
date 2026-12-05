"""Joint training losses: Deep-Step Task + Orthogonality + Counterfactual LOO + Budget Entropy."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from lbs_swarm.core.router import compute_router_load_balance_loss
from lbs_swarm.core.swarm_model import NativeSwarmModel, SwarmOutput


@dataclass
class SwarmLossConfig:
    """Weights and hyperparameters for Native LBS-Swarm v2.2 joint training."""

    # v2.2 Delayed Supervision (gamma=0.18): focuses task gradient on later deliberation steps
    # so early steps build intermediate state instead of rushing and prematurely freezing.
    deep_step_gamma: float = 0.18
    lambda_orth: float = 0.05  # Calibrated orthogonality regularization
    lambda_cf: float = 0.10  # Calibrated Counterfactual LOO credit (balances specialization & OOD)
    cf_margin: float = 0.02  # Desired minimum positive utility u_j = L(-j) - L(full)
    cf_align_weight: float = 0.5  # Weight on MSE(alpha_j, sigmoid(kappa * u_j))
    cf_kappa: float = 5.0  # Sharpness mapping utility u_j to target write weight
    cf_prob: float = 0.4  # Probability of running LOO pass per step
    lambda_budget: float = 0.02  # Entropy regularization on bid weights
    target_entropy_ratio: float = 0.72  # Ratio of max log(K) entropy
    # v2.2 Monotonic Refinement without premature contraction freeze:
    lambda_mono: float = 0.20  # Penalize any step t regressing compared to step t-1
    lambda_stab: float = 0.0  # Off by default in v2.2 to allow continued late-step refinement
    lambda_lb: float = 0.05  # v3.0 SwarmTeamRouter load-balancing loss weight


def compute_deep_step_task_loss(
    step_logits: List[torch.Tensor],
    targets: torch.Tensor,
    task_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gamma: float = 0.65,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """
    Compute deep supervision loss over all deliberation steps t=1..T with higher weight on later steps.

    Returns:
        (weighted_total_task_loss, final_step_loss, per_step_losses)
    """
    num_steps = len(step_logits)
    weights = [gamma ** (num_steps - 1 - idx) for idx in range(num_steps)]
    weight_sum = sum(weights)

    total = torch.zeros((), device=targets.device, dtype=step_logits[-1].dtype)
    per_step: List[torch.Tensor] = []
    for logits, w in zip(step_logits, weights):
        step_l = task_loss_fn(logits, targets)
        per_step.append(step_l)
        total = total + (w / weight_sum) * step_l
    return total, per_step[-1], per_step


def compute_monotonic_refinement_loss(per_step_losses: List[torch.Tensor]) -> torch.Tensor:
    """
    v2.1 Monotonic Refinement Regularizer:
    Penalize any deliberation step t whose task loss is worse than step t-1,
    teaching the swarm (especially Critic & WriteArbiter) never to degrade a solved state.
    """
    if len(per_step_losses) < 2:
        return torch.zeros_like(per_step_losses[0])
    penalties = [
        F.relu(per_step_losses[t] - per_step_losses[t - 1].detach())
        for t in range(1, len(per_step_losses))
    ]
    return torch.stack(penalties).mean()


def compute_contraction_stability_loss(step_convergence: List[torch.Tensor]) -> torch.Tensor:
    """
    v2.1 Fixed-Point Contraction Regularizer:
    Encourage relative blackboard update norms ||B^(t) - B^(t-1)|| / ||B^(t-1)||
    to contract across steps so extrapolating T_test > T_train settles into equilibrium.
    """
    if len(step_convergence) < 2:
        return torch.zeros((), device=step_convergence[0].device, dtype=step_convergence[0].dtype)
    # Penalize step-to-step expansion + mild energy penalty on final step movement.
    expansion = [
        F.relu(step_convergence[t] - step_convergence[t - 1].detach()).mean()
        for t in range(1, len(step_convergence))
    ]
    final_drift = step_convergence[-1].pow(2).mean()
    return torch.stack(expansion).mean() + 0.25 * final_drift


def compute_orthogonality_loss(step_deltas: List[torch.Tensor]) -> torch.Tensor:
    """
    Penalize squared cosine similarity between distinct agents' candidate writes ΔB_i, ΔB_j.
    Encourages complementary, decorrelated representations rather than homogeneous echo chambers.
    Computed in fp32 for bf16/fp16 AMP stability.
    """
    device = step_deltas[0].device
    total = torch.zeros((), device=device, dtype=torch.float32)
    valid_steps = 0

    for deltas in step_deltas:
        bsz, k, s, d = deltas.shape
        if k < 2:
            continue
        flat = F.normalize(deltas.float().reshape(bsz, k, s * d), dim=-1, eps=1e-6)
        gram = torch.bmm(flat, flat.transpose(1, 2))  # (B, K, K)
        eye = torch.eye(k, device=device, dtype=torch.bool).unsqueeze(0)
        off_diag = gram.masked_select(~eye)
        total = total + off_diag.pow(2).mean()
        valid_steps += 1

    if valid_steps == 0:
        return total
    return total / valid_steps


def compute_budget_entropy_loss(
    step_alphas: List[torch.Tensor],
    target_entropy_ratio: float = 0.72,
) -> torch.Tensor:
    """
    Encourage decisive yet non-collapsed bid weight distributions across K agents.
    Targets normalized entropy around target_entropy_ratio * log(K).
    Computed in fp32 for bf16/fp16 AMP stability.
    """
    device = step_alphas[0].device
    k = step_alphas[0].shape[-1]
    if k < 2:
        return torch.zeros((), device=device, dtype=torch.float32)

    target_h = target_entropy_ratio * math.log(k)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for alpha in step_alphas:
        p = alpha.float().clamp(min=1e-7)
        entropy = -(p * p.log()).sum(dim=-1)  # (B,)
        total = total + (entropy - target_h).pow(2).mean()
    return total / len(step_alphas)


class SwarmLossComputer:
    """Computes the full joint objective for Native LBS-Swarm including Counterfactual LOO credit."""

    def __init__(self, config: SwarmLossConfig) -> None:
        self.config = config

    def __call__(
        self,
        model: NativeSwarmModel,
        task_inputs: object,
        targets: torch.Tensor,
        full_output: SwarmOutput,
        task_loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        forced_cf_agent_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        cfg = self.config
        task_loss, final_task_loss, per_step_losses = compute_deep_step_task_loss(
            full_output.step_logits,
            targets,
            task_loss_fn,
            gamma=cfg.deep_step_gamma,
        )

        orth_loss = (
            compute_orthogonality_loss(full_output.step_deltas)
            if cfg.lambda_orth > 0
            else torch.zeros_like(task_loss)
        )
        budget_loss = (
            compute_budget_entropy_loss(full_output.step_alphas, cfg.target_entropy_ratio)
            if cfg.lambda_budget > 0
            else torch.zeros_like(task_loss)
        )
        mono_loss = (
            compute_monotonic_refinement_loss(per_step_losses)
            if cfg.lambda_mono > 0
            else torch.zeros_like(task_loss)
        )
        stab_loss = (
            compute_contraction_stability_loss(full_output.step_convergence)
            if cfg.lambda_stab > 0 and full_output.step_convergence
            else torch.zeros_like(task_loss)
        )

        cf_loss = torch.zeros_like(task_loss)
        cf_utility_val = 0.0
        cf_agent_idx = -1

        run_cf = (
            cfg.lambda_cf > 0
            and model.num_agents > 1
            and (forced_cf_agent_id is not None or random.random() < cfg.cf_prob)
        )
        if run_cf:
            cf_agent_idx = (
                forced_cf_agent_id
                if forced_cf_agent_id is not None
                else random.randrange(model.num_agents)
            )
            # Counterfactual pass silencing agent j across deliberation steps.
            # Detach counterfactual loss baseline so LOO gradients focus on making full pass better
            # and aligning arbiter weights with true marginal utility.
            with torch.no_grad():
                cf_output = model(
                    task_inputs,
                    num_steps=full_output.steps_executed,
                    mask_agent_id=cf_agent_idx,
                    early_stop=False,
                    return_trace=False,
                )
                cf_final_loss = task_loss_fn(cf_output.final_logits, targets)

            # Marginal utility u_j = L_task(without j) - L_task(full). Positive means agent j helped.
            utility_j = cf_final_loss.detach() - final_task_loss
            margin_penalty = F.relu(cfg.cf_margin - utility_j)

            # Mean arbiter write weight assigned to agent j across deliberation steps.
            # Center target around uniform share 1/K with a survival floor (0.08) to prevent
            # early-training starvation traps discovered in v2.2 ablations.
            alpha_j_steps = torch.stack([a[:, cf_agent_idx] for a in full_output.step_alphas], dim=0)
            mean_alpha_j = alpha_j_steps.mean()
            base_share = 1.0 / float(model.num_agents)
            delta_share = base_share * torch.tanh(cfg.cf_kappa * utility_j.detach())
            target_alpha_j = torch.clamp(base_share + delta_share, min=0.08, max=0.60)
            align_loss = F.mse_loss(mean_alpha_j, target_alpha_j)

            cf_loss = margin_penalty + cfg.cf_align_weight * align_loss
            cf_utility_val = float(utility_j.detach().item())

        lb_loss = (
            compute_router_load_balance_loss(full_output.router_probs, full_output.team_mask)
            if (
                cfg.lambda_lb > 0
                and full_output.router_probs is not None
                and full_output.team_mask is not None
            )
            else torch.zeros_like(task_loss)
        )

        total_loss = (
            task_loss
            + cfg.lambda_orth * orth_loss
            + cfg.lambda_cf * cf_loss
            + cfg.lambda_budget * budget_loss
            + cfg.lambda_mono * mono_loss
            + cfg.lambda_stab * stab_loss
            + cfg.lambda_lb * lb_loss
        )

        metrics = {
            "loss_total": float(total_loss.detach().item()),
            "loss_task": float(task_loss.detach().item()),
            "loss_final": float(final_task_loss.detach().item()),
            "loss_orth": float(orth_loss.detach().item()),
            "loss_cf": float(cf_loss.detach().item()),
            "loss_budget": float(budget_loss.detach().item()),
            "loss_mono": float(mono_loss.detach().item()),
            "loss_stab": float(stab_loss.detach().item()),
            "loss_lb": float(lb_loss.detach().item()),
            "cf_utility": cf_utility_val,
            "cf_agent_id": float(cf_agent_idx),
        }
        return total_loss, metrics
