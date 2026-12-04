"""Unit tests for SwarmLM v4.0: mathematical strict causality, full gradients, and MonoGPT parity."""

from __future__ import annotations

import torch

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    SwarmLM,
    SwarmLMConfig,
    build_param_matched_gpt,
    compute_swarmlm_loss,
)


def test_swarmlm_strict_causality_zero_future_leakage() -> None:
    """
    Mathematical proof of ZERO future-token leakage across chunks and within chunks:
    Perturbing any token at position k must NOT change logits at positions 0..k-1.
    """
    torch.manual_seed(0)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        num_heads=4,
        d_ff=128,
        stem_layers=2,
        upper_layers=2,
        chunk_size=8,
        num_slots=4,
        num_delib_steps=2,
        dropout=0.0,
    )
    model = SwarmLM(cfg).eval()
    x1 = torch.randint(0, 128, (2, 24))  # 3 chunks of size 8
    x2 = x1.clone()

    # Perturb tokens inside chunk 1 (index 10) and chunk 2 (index 18)
    x2[:, 10] = (x2[:, 10] + 17) % 128
    x2[:, 18] = (x2[:, 18] + 29) % 128

    with torch.no_grad():
        logits1 = model(x1).logits
        logits2 = model(x2).logits

    # Positions 0..9 MUST be strictly identical (no leakage from pos 10 or 18)
    max_diff_before_10 = (logits1[:, :10, :] - logits2[:, :10, :]).abs().max().item()
    assert max_diff_before_10 < 1e-5, f"CAUSALITY VIOLATION before pos 10: max_diff={max_diff_before_10}"

    # Perturb ONLY chunk 2 (pos 16) -> chunks 0 and 1 (pos 0..15) must remain strictly identical
    x3 = x1.clone()
    x3[:, 16] = (x3[:, 16] + 31) % 128
    with torch.no_grad():
        logits3 = model(x3).logits
    max_diff_before_16 = (logits1[:, :16, :] - logits3[:, :16, :]).abs().max().item()
    assert max_diff_before_16 < 1e-5, f"CAUSALITY VIOLATION across chunk boundary: max_diff={max_diff_before_16}"

    # Verify that chunk 0 DOES influence chunk 1 (non-trivial blackboard propagation!)
    x4 = x1.clone()
    x4[:, 2] = (x4[:, 2] + 53) % 128
    with torch.no_grad():
        logits4 = model(x4).logits
    diff_after_2 = (logits1[:, 8:, :] - logits4[:, 8:, :]).abs().max().item()
    assert diff_after_2 > 1e-4, "Past chunk failed to influence future chunks!"


def test_swarmlm_full_gradient_flow_and_loo_mask() -> None:
    """Verify every single parameter in SwarmLM v4.0 receives finite non-zero gradients."""
    torch.manual_seed(1)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        num_heads=4,
        d_ff=128,
        stem_layers=1,
        upper_layers=1,
        chunk_size=8,
        num_slots=4,
        num_delib_steps=2,
        dropout=0.0,
        cf_prob=1.0,
    )
    model = SwarmLM(cfg)
    x = torch.randint(0, 128, (2, 24))
    y = torch.randint(0, 128, (2, 24))

    out = model(x)
    loss, metrics = compute_swarmlm_loss(model, x, y, out, forced_cf_agent_id=2)
    assert torch.isfinite(loss)
    assert metrics["jepa"] > 0.0
    loss.backward()

    zero_params = []
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if p.grad.abs().sum().item() == 0.0:
            zero_params.append(name)
    assert len(zero_params) == 0, f"Zero-gradient params: {zero_params}"


def test_swarmlm_param_parity_with_monogpt() -> None:
    """Verify MonoGPT baseline matches SwarmLM v4.0 parameter count within < 1%."""
    cfg = SwarmLMConfig(vocab_size=4096, d_model=192, num_heads=4, d_ff=384, stem_layers=2, upper_layers=2)
    swarm = SwarmLM(cfg)
    gpt, rel_err = build_param_matched_gpt(
        target_params=count_parameters(swarm),
        vocab_size=4096,
        d_model=192,
        num_heads=4,
    )
    assert rel_err < 0.01, f"Param mismatch: Swarm={count_parameters(swarm)} vs GPT={count_parameters(gpt)} ({rel_err:.4f})"


def test_swarmlm_v41_bottleneck_multi_horizon_causality_and_grads() -> None:
    """Verify v4.1 Bottleneck Swarm (d_swarm < d_model) + Multi-Horizon JEPA causality & full grads."""
    torch.manual_seed(2)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        d_swarm=32,
        num_heads=4,
        d_ff=128,
        stem_layers=2,
        upper_layers=2,
        chunk_size=4,
        num_slots=4,
        num_delib_steps=1,
        macro_jepa_chunks=3,
        dropout=0.0,
        cf_prob=1.0,
    )
    model = SwarmLM(cfg)
    model.eval()

    x1 = torch.randint(0, 128, (2, 24))  # 6 micro-chunks of size 4
    x2 = x1.clone()
    x2[:, 12] = (x2[:, 12] + 19) % 128  # perturb chunk 3 start
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert (l1[:, :12, :] - l2[:, :12, :]).abs().max().item() < 1e-5

    model.train()
    y = torch.randint(0, 128, (2, 24))
    out = model(x1)
    loss, metrics = compute_swarmlm_loss(model, x1, y, out, forced_cf_agent_id=1)
    assert torch.isfinite(loss) and metrics["jepa"] > 0.0
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on v4.1 {name}"


def test_swarmlm_v42_complementary_triad_causality_and_grads() -> None:
    """Verify v4.2 Purified 3-Agent Complementary Triad [Formalizer, Memory, Critic] causality & grads."""
    torch.manual_seed(3)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        d_swarm=32,
        num_heads=4,
        d_ff=128,
        stem_layers=2,
        upper_layers=2,
        chunk_size=4,
        num_slots=6,
        num_delib_steps=1,
        agent_roster="triad",
        macro_jepa_chunks=1,
        dropout=0.0,
        cf_prob=1.0,
    )
    model = SwarmLM(cfg)
    assert model.num_agents == 3
    assert model.agent_names == ["Formalizer", "Memory", "Critic"]

    model.eval()
    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 8] = (x2[:, 8] + 13) % 128
    with torch.no_grad():
        l1 = model(x1, num_delib_steps=2).logits
        l2 = model(x2, num_delib_steps=2).logits
    assert (l1[:, :8, :] - l2[:, :8, :]).abs().max().item() < 1e-5

    model.train()
    y = torch.randint(0, 128, (2, 16))
    out = model(x1, num_delib_steps=2)
    loss, _ = compute_swarmlm_loss(model, x1, y, out, forced_cf_agent_id=0)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad on v4.2 triad {name}"


def test_swarmlm_v43_structural_pruning_and_logit_lens_probe() -> None:
    """Verify v4.3 prune_agent('Explorer') physically frees params, stays causal, and works with LogitLens."""
    from lbs_swarm.lm import BlackboardLogitLens

    torch.manual_seed(4)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        d_swarm=32,
        num_heads=4,
        d_ff=128,
        stem_layers=2,
        upper_layers=2,
        chunk_size=4,
        num_slots=4,
        num_delib_steps=1,
        agent_roster="quad",
        dropout=0.0,
        cf_prob=1.0,
    )
    model = SwarmLM(cfg)
    before_params = count_parameters(model)
    assert model.agent_names == ["Explorer", "Formalizer", "Memory", "Critic"]

    # Physically prune Explorer after developmental bootstrap
    freed = model.prune_agent("Explorer")
    after_params = count_parameters(model)
    assert freed > 0 and before_params - after_params == freed
    assert model.num_agents == 3
    assert model.agent_names == ["Formalizer", "Memory", "Critic"]

    # Verify strict causality and gradients STILL hold after structural pruning!
    model.eval()
    x1 = torch.randint(0, 128, (1, 16))
    x2 = x1.clone()
    x2[:, 8] = (x2[:, 8] + 7) % 128
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert (l1[:, :8, :] - l2[:, :8, :]).abs().max().item() < 1e-5

    # Verify zero-overhead Logit Lens semantic probe decodes all 3 remaining agents cleanly
    probe = BlackboardLogitLens(model, decode_token_fn=lambda tid: f"w{tid}")
    snaps = probe.inspect_sequence(x1, top_k=4)
    assert len(snaps) == 3  # 4 chunks -> 3 chunk boundaries
    for sn in snaps:
        assert len(sn.board_top_tokens) == 4
        assert set(sn.agent_top_tokens.keys()) == {"Formalizer", "Memory", "Critic"}
        assert abs(sum(sn.bid_weights.values()) - 1.0) < 1e-3

    # Verify post-pruning recovery training step flows finite non-zero gradients to all remaining params
    model.train()
    y = torch.randint(0, 128, (1, 16))
    out = model(x1)
    loss, _ = compute_swarmlm_loss(model, x1, y, out, forced_cf_agent_id=1)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad post-prune on {name}"
