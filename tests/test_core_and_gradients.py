"""Unit tests for Pure Native LBS-Swarm core, parameter parity, LOO masking, and gradient flow."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from lbs_swarm.core import NativeSwarmModel, SwarmConfig, count_parameters
from lbs_swarm.tasks import (
    LogicClassificationHead,
    LogicRuleEncoder,
    MiniARCDataset,
    MultiHopLogicDataset,
)
from lbs_swarm.training import SwarmLossComputer, SwarmLossConfig
from lbs_swarm.training.trainer import arc_loss_fn, build_task_suite, logic_loss_fn


def test_parameter_parity_dual_testbeds() -> None:
    """Verify MonolithicTransformer baseline matches NativeSwarmModel parameter count within 3%."""
    for task in ("logic", "mini_arc"):
        swarm, mono, rel_err = build_task_suite(task=task, d_model=64, num_heads=4, num_steps=3)
        p_swarm = count_parameters(swarm)
        p_mono = count_parameters(mono)
        assert rel_err < 0.03, f"{task}: param mismatch {p_swarm} vs {p_mono} (err={rel_err:.4f})"


def test_full_gradient_flow_every_parameter_logic() -> None:
    """Every single trainable parameter (all 4 heterogeneous agents + arbiter + board) gets non-NaN grad."""
    torch.manual_seed(0)
    swarm, _, _ = build_task_suite(task="logic", d_model=64, num_heads=4, num_steps=3, dropout=0.0)
    ds = MultiHopLogicDataset(num_samples=8, num_entities=18, min_hops=2, max_hops=3, seed=1)
    inputs, targets = next(iter(DataLoader(ds, batch_size=8)))

    loss_fn = SwarmLossComputer(SwarmLossConfig(cf_prob=1.0))
    out = swarm(inputs, return_trace=True)
    loss, metrics = loss_fn(swarm, inputs, targets, out, logic_loss_fn, forced_cf_agent_id=2)
    assert torch.isfinite(loss), f"Non-finite loss: {metrics}"
    loss.backward()

    zero_grad_params = []
    for name, p in swarm.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        if p.grad.abs().sum().item() == 0.0:
            zero_grad_params.append(name)

    assert len(zero_grad_params) == 0, f"Parameters received zero gradient: {zero_grad_params}"
    assert len(out.trace) == 3
    assert len(out.step_convergence) == 3
    assert out.steps_executed == 3
    assert "loss_mono" in metrics and "loss_stab" in metrics


def test_peer_aware_critic_respects_proposer_masking() -> None:
    """When proposer j is silenced via mask_agent_id=j, perturbing j must not leak into Critic or output."""
    torch.manual_seed(7)
    swarm, _, _ = build_task_suite(task="logic", d_model=64, num_heads=4, num_steps=3, dropout=0.0)
    swarm.eval()
    ds = MultiHopLogicDataset(num_samples=4, num_entities=18, min_hops=2, max_hops=3, seed=5)
    inputs, _ = next(iter(DataLoader(ds, batch_size=4)))

    with torch.no_grad():
        out_a = swarm(inputs, mask_agent_id=0)
        # Corrupt Explorer (agent 0) weights completely; output with mask_agent_id=0 must stay identical!
        for p in swarm.agents[0].parameters():
            p.mul_(0.0).add_(42.0)
        out_b = swarm(inputs, mask_agent_id=0)

    assert torch.allclose(out_a.final_logits, out_b.final_logits, atol=1e-5)


def test_full_gradient_flow_mini_arc_2d_spatialist() -> None:
    """Verify 6x6 Mini-ARC forward/backward activates 2D Spatialist conv and yields finite grads."""
    torch.manual_seed(0)
    swarm, _, _ = build_task_suite(task="mini_arc", d_model=64, num_heads=4, num_steps=3, dropout=0.0)
    ds = MiniARCDataset(num_samples=4, split="train", seed=2)
    inputs, targets = next(iter(DataLoader(ds, batch_size=4)))

    loss_fn = SwarmLossComputer(SwarmLossConfig(cf_prob=1.0))
    out = swarm(inputs)
    assert out.final_logits.shape == (4, 36, 6)
    loss, _ = loss_fn(swarm, inputs, targets, out, arc_loss_fn, forced_cf_agent_id=1)
    loss.backward()

    for name, p in swarm.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero gradient on {name}"


def test_counterfactual_mask_zeroes_agent_weight() -> None:
    """Silencing mask_agent_id=j must give agent j exact 0.0 write weight across all steps."""
    torch.manual_seed(11)
    swarm, _, _ = build_task_suite(task="logic", d_model=64, num_heads=4, num_steps=3, dropout=0.0)
    swarm.eval()
    ds = MultiHopLogicDataset(num_samples=4, num_entities=18, min_hops=2, max_hops=3, seed=3)
    inputs, _ = next(iter(DataLoader(ds, batch_size=4)))

    for j in range(swarm.num_agents):
        out = swarm(inputs, mask_agent_id=j, return_trace=True)
        for alpha in out.step_alphas:
            assert torch.allclose(alpha[:, j], torch.zeros_like(alpha[:, j]), atol=1e-7)
            assert torch.allclose(alpha.sum(dim=-1), torch.ones(alpha.shape[0]), atol=1e-5)


def test_test_time_step_extrapolation_and_early_stop() -> None:
    """Model trained at T=3 must seamlessly extrapolate to T=7 and support early exit."""
    torch.manual_seed(12)
    swarm, _, _ = build_task_suite(task="logic", d_model=64, num_heads=4, num_steps=3, dropout=0.0)
    swarm.eval()
    ds = MultiHopLogicDataset(num_samples=4, num_entities=18, min_hops=5, max_hops=7, seed=4)
    inputs, _ = next(iter(DataLoader(ds, batch_size=4)))

    out_extrap = swarm(inputs, num_steps=7, early_stop=False)
    assert out_extrap.steps_executed == 7
    assert len(out_extrap.step_logits) == 7

    # High threshold guarantees early stop triggers at step 2.
    swarm.config.early_stop_eps = 100.0
    out_early = swarm(inputs, num_steps=7, early_stop=True)
    assert out_early.steps_executed == 2


def test_homogeneous_swarm_ablation_instantiation() -> None:
    """Verify M3 Homogeneous-Swarm ablation builds cleanly."""
    cfg = SwarmConfig(d_model=64, num_slots=16, num_heads=4, num_steps=3, heterogeneous=False)
    model = NativeSwarmModel(
        config=cfg,
        encoder=LogicRuleEncoder(num_entities=18, d_model=64),
        head=LogicClassificationHead(d_model=64),
    )
    assert model.num_agents == 4
    assert all(n.startswith("HomoAgent_") for n in model.agent_names)
