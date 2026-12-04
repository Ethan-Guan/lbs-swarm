"""Unit tests for v3.0 Dynamic Swarm Composition Router and Real Python Bug Localization task."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lbs_swarm.core import NativeSwarmModel, SwarmConfig, build_param_matched_monolithic, count_parameters
from lbs_swarm.tasks import (
    CodeBugDataset,
    CodeBugEncoder,
    CodeBugHead,
    execute_program,
    execute_python_source,
)
from lbs_swarm.training import SwarmLossComputer, SwarmLossConfig


def test_real_python_execution_matches_interpreter() -> None:
    """Verify every generated program is valid Python and executes identically under Python exec()."""
    ds = CodeBugDataset(num_samples=40, min_lines=6, max_lines=11, seed=123)
    for sample in ds.samples:
        for x, y, _exp, act in sample.test_cases:
            ref = execute_program(sample.lines, x, y)
            real_py = execute_python_source(sample.lines, x, y)
            assert ref == real_py == act, f"Mismatch on:\n{sample.source_code()}"


def test_v3_dynamic_router_ste_and_full_gradient_flow() -> None:
    """Verify 6-agent gene pool + Top-4 STE SwarmTeamRouter passes finite gradients cleanly."""
    torch.manual_seed(0)
    cfg = SwarmConfig(
        d_model=64,
        num_slots=16,
        num_heads=4,
        num_steps=3,
        dropout=0.0,
        dynamic_routing=True,
        k_active_agents=4,
        peer_aware_critic=True,
        use_slot_gate=True,
    )
    model = NativeSwarmModel(
        config=cfg,
        encoder=CodeBugEncoder(d_model=64, dropout=0.0),
        head=CodeBugHead(d_model=64),
    )
    assert model.num_agents == 6
    assert model.router is not None
    assert "Memory" in model.agent_names

    ds = CodeBugDataset(num_samples=8, min_lines=6, max_lines=9, seed=7)
    inputs, targets = next(iter(DataLoader(ds, batch_size=8)))

    out = model(inputs, return_trace=True)
    assert out.router_probs is not None and out.router_probs.shape == (8, 6)
    assert out.team_mask is not None and out.team_mask.shape == (8, 6)
    # Exactly k_active=4 specialists active per sample in the forward pass!
    assert torch.allclose((out.team_mask > 0.5).float().sum(dim=-1), torch.full((8,), 4.0))
    # Inactive specialists receive exact 0.0 bid weight!
    inactive = out.team_mask.detach() < 0.5
    for alpha in out.step_alphas:
        assert torch.allclose(alpha[inactive], torch.zeros_like(alpha[inactive]), atol=1e-7)

    loss_comp = SwarmLossComputer(SwarmLossConfig(cf_prob=1.0, lambda_lb=0.05))
    loss, metrics = loss_comp(
        model, inputs, targets, out, lambda l, y: F.cross_entropy(l, y), forced_cf_agent_id=4
    )
    assert torch.isfinite(loss)
    assert metrics["loss_lb"] > 0.0
    loss.backward()

    # Router and core modules must receive non-zero finite gradients.
    for name, p in model.router.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on router.{name}"

    assert "active_team" in out.trace[0].metadata
    assert len(out.trace[0].metadata["active_team"]) == 4


def test_v3_code_bug_param_parity_with_monolithic() -> None:
    """Verify Monolithic baseline matches v3.0 6-agent Dynamic Swarm parameter count cleanly."""
    enc_fn = lambda: CodeBugEncoder(d_model=64, dropout=0.0)
    head_fn = lambda: CodeBugHead(d_model=64)
    cfg = SwarmConfig(d_model=64, num_slots=16, num_heads=4, num_steps=3, dynamic_routing=True, k_active_agents=4)
    v3 = NativeSwarmModel(cfg, enc_fn(), head_fn())
    mono, rel_err = build_param_matched_monolithic(
        target_params=count_parameters(v3),
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=64,
        num_slots=16,
        num_heads=4,
    )
    assert rel_err < 0.03, f"Param mismatch: {rel_err:.4f}"
