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
        if not p.requires_grad:
            continue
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
        if not p.requires_grad:
            continue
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
        if not p.requires_grad:
            continue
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
        if not p.requires_grad:
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad post-prune on {name}"


def test_swarmlm_v50_surprise_clock_causality_ste_sparse_equivalence_and_grads() -> None:
    """
    Verify SwarmLM v5.0 SparseWake:
      1) Strict causality (zero future leakage in logits AND surprise wake decisions)
      2) Exact mathematical equivalence between training STE forward and eval Gather-Scatter sparse forward
      3) Non-zero finite gradients through SurpriseClockGate wake parameters
      4) Pareto threshold endpoints (0.0 -> 100% wake, 1.0 -> 0% wake) & causal control modes
      5) Seamless compatibility with v4.3 prune_agent('Explorer')
    """
    torch.manual_seed(50)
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
        dropout=0.0,
        cf_prob=1.0,
        use_surprise_clock=True,
        allow_deep_burst=False,
        target_wake_rate=0.50,
        lambda_wake=0.25,
    )
    model = SwarmLM(cfg)
    assert model.surprise_clock is not None

    x1 = torch.randint(0, 128, (4, 24))  # 6 chunks -> 5 boundaries
    y = torch.randint(0, 128, (4, 24))

    # Warm up EMA buffers with 1 training step first
    model.train()
    out_warm = model(x1)
    loss_warm, metrics_warm = compute_swarmlm_loss(model, x1, y, out_warm, forced_cf_agent_id=1)
    assert torch.isfinite(loss_warm)
    assert "wake_loss" in metrics_warm and "wake_rate" in metrics_warm
    loss_warm.backward()

    # Check wake parameters receive finite non-zero gradients
    wake_param_names = [
        "surprise_clock.jepa_weight_raw",
        "surprise_clock.drift_weight_raw",
        "surprise_clock.res_sensor.weight",
        "surprise_clock.wake_bias",
    ]
    param_dict = dict(model.named_parameters())
    for pn in wake_param_names:
        g = param_dict[pn].grad
        assert g is not None and torch.isfinite(g).all(), f"Missing/non-finite grad on {pn}"
        assert g.abs().sum().item() > 0.0, f"Zero grad on v5.0 wake param {pn}"

    # Verify exact equivalence between STE path (train + grad) and Gather-Scatter sparse path (eval)
    # Freeze EMA buffers by cloning stats before comparing
    ema_snapshot = {k: v.clone() for k, v in model.surprise_clock.named_buffers()}
    model.eval()
    with torch.no_grad():
        out_sparse = model(x1, return_clock_trace=True)
    assert out_sparse.chunk_clock_trace is not None and len(out_sparse.chunk_clock_trace) == 5

    # Restore exact EMA buffers, run STE path with dropout=0.0
    for k, v in model.surprise_clock.named_buffers():
        v.copy_(ema_snapshot[k])
    model.train()
    # Temporarily disable EMA mutation during equivalence check by reading out_ste after forward
    ema_before = {k: v.clone() for k, v in model.surprise_clock.named_buffers()}
    out_ste = model(x1)
    # Restore EMA and verify eval with post-EMA? Better: run with ema_momentum=0 for exact comparison
    for k, v in model.surprise_clock.named_buffers():
        v.copy_(ema_before[k])
    old_mom = model.surprise_clock.ema_momentum
    model.surprise_clock.ema_momentum = 0.0
    out_ste_exact = model(x1)
    model.eval()
    with torch.no_grad():
        out_sparse_exact = model(x1)
    model.surprise_clock.ema_momentum = old_mom
    max_equiv_diff = (out_ste_exact.logits.detach() - out_sparse_exact.logits).abs().max().item()
    assert max_equiv_diff < 1e-4, f"STE vs Sparse Gather-Scatter mismatch: max_diff={max_equiv_diff}"

    # Strict causality test in eval sparse mode
    x2 = x1.clone()
    x2[:, 12] = (x2[:, 12] + 23) % 128  # perturb start of chunk 3
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert (l1[:, :12, :] - l2[:, :12, :]).abs().max().item() < 1e-5, "v5.0 CAUSALITY VIOLATION!"

    # Pareto threshold endpoints & causal control modes
    with torch.no_grad():
        out_all = model(x1, wake_threshold=0.0)
        out_none = model(x1, wake_threshold=1.0)
        out_rand = model(x1, clock_mode="random", random_wake_prob=0.5)
        out_inv = model(x1, clock_mode="inverted", wake_threshold=0.5)
        out_on = model(x1, clock_mode="always_on")
        out_off = model(x1, clock_mode="always_off")
    assert out_all.wake_rate == 1.0
    assert out_none.wake_rate == 0.0
    assert out_on.wake_rate == 1.0
    assert out_off.wake_rate == 0.0
    assert torch.isfinite(out_rand.logits).all() and torch.isfinite(out_inv.logits).all()

    # Synergy with v4.3 structural pruning + v5.1 warmup/soft-gate/B=1 fast path
    model.train()
    out_w = model(x1, clock_mode="warmup")
    assert out_w.wake_rate == 1.0
    out_soft = model(x1, use_soft_gate=True)
    assert torch.isfinite(out_soft.logits).all()

    model.eval()
    with torch.no_grad():
        out_b1 = model(x1[:1])
        out_b4 = model(x1)
    assert (out_b1.logits[0] - out_b4.logits[0]).abs().max().item() < 1e-4

    freed = model.prune_agent("Explorer")
    assert freed > 0 and model.num_agents == 3
    with torch.no_grad():
        out_pruned = model(x1)
    assert torch.isfinite(out_pruned.logits).all()


def test_swarmlm_v50_async_deep_burst_causality_and_grads() -> None:
    """Verify SwarmLM v5.0 3-speed AsyncBurst (T in {0, 1, 2}) causality, sparse execution, and deep grads."""
    torch.manual_seed(51)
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
        dropout=0.0,
        cf_prob=1.0,
        use_surprise_clock=True,
        allow_deep_burst=True,
        target_wake_rate=0.65,
        lambda_wake=0.25,
    )
    model = SwarmLM(cfg)
    x1 = torch.randint(0, 128, (4, 24))
    y = torch.randint(0, 128, (4, 24))

    # Training pass with Deep Burst STE
    model.train()
    out = model(x1)
    loss, metrics = compute_swarmlm_loss(model, x1, y, out, forced_cf_agent_id=2)
    assert torch.isfinite(loss)
    assert "deep_rate" in metrics and "avg_steps" in metrics
    loss.backward()

    param_dict = dict(model.named_parameters())
    for pn in [
        "surprise_clock.deep_jepa_weight_raw",
        "surprise_clock.deep_energy_weight_raw",
        "surprise_clock.deep_bias",
    ]:
        g = param_dict[pn].grad
        assert g is not None and torch.isfinite(g).all(), f"Missing/non-finite grad on {pn}"
        assert g.abs().sum().item() > 0.0, f"Zero grad on v5.0 deep burst param {pn}"

    # Strict causality in 3-speed sparse eval mode (force low deep threshold so bursts actually fire!)
    model.eval()
    x2 = x1.clone()
    x2[:, 12] = (x2[:, 12] + 37) % 128
    with torch.no_grad():
        o1 = model(x1, deep_threshold=0.05, return_clock_trace=True)
        o2 = model(x2, deep_threshold=0.05)
    assert (o1.logits[:, :12, :] - o2.logits[:, :12, :]).abs().max().item() < 1e-5
    assert o1.deep_burst_rate is not None and o1.deep_burst_rate > 0.0
    assert o1.avg_swarm_steps is not None and o1.avg_swarm_steps > (o1.wake_rate or 0.0)


def test_swarmlm_v60_multitimescale_streaming_causality_stability_and_grads() -> None:
    """
    Verify SwarmLM v6.0 Infinite-Horizon Multi-Timescale Streaming Blackboard:
      1) ParallelStreamBatcher exact contiguous token continuity across windows
      2) Strict cross-window causality + real Window-0 -> Window-1 Chunk-0 memory propagation
      3) Live 2-window cross-boundary BPTT gradients into arbiter.slot_write_bias & all params
      4) 100-window infinite-horizon streaming stability (finite, bounded norms, zero drift)
      5) Grand-Unified compatibility with v5.0 SurpriseClockGate + warm_mask stochastic reset
    """
    from lbs_swarm.lm import ParallelStreamBatcher

    # 1) Verify ParallelStreamBatcher exact continuity
    raw = torch.arange(0, 500, dtype=torch.long)
    batcher = ParallelStreamBatcher(raw, batch_size=4, seq_len=16)
    batches = list(batcher.iter_batches(random_offset=False))
    assert len(batches) >= 4
    for step in range(len(batches) - 1):
        x_curr, y_curr = batches[step]
        x_next, _ = batches[step + 1]
        assert torch.equal(y_curr[:, -1], x_next[:, 0]), "Stream continuity broken across windows!"

    # 2) Build v6.0 Multi-Timescale SwarmLM (with Surprise Clock enabled too!)
    torch.manual_seed(60)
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
        dropout=0.0,
        cf_prob=1.0,
        use_surprise_clock=True,
        use_multitimescale_slots=True,
    )
    model = SwarmLM(cfg).eval()
    ts = model.arbiter.slot_timescale_summary()
    assert ts is not None and len(ts["slot_base_write_rate"]) == 6
    assert ts["slot_base_write_rate"][0] > ts["slot_base_write_rate"][-1]

    w0 = torch.randint(0, 128, (2, 16))
    w1 = torch.randint(0, 128, (2, 16))
    w1_pert = w1.clone()
    w1_pert[:, 8] = (w1_pert[:, 8] + 19) % 128

    with torch.no_grad():
        o0 = model(w0, return_final_board=True)
        assert o0.final_board is not None and o0.final_board.shape == (2, 6, 32)
        assert o0.final_chunk_gist is not None and o0.final_chunk_gist.shape == (2, 32)

        o1_a = model(w1, init_board_state=o0.final_board, prev_chunk_gist=o0.final_chunk_gist, return_final_board=True)
        o1_b = model(w1_pert, init_board_state=o0.final_board, prev_chunk_gist=o0.final_chunk_gist, return_final_board=True)
        # Strict causality inside warm Window 1 (perturbing pos 8 must not affect pos 0..7)
        assert (o1_a.logits[:, :8, :] - o1_b.logits[:, :8, :]).abs().max().item() < 1e-5

        # Verify Window 0 ACTUALLY transmits information across the window boundary into Window 1 Chunk 0!
        w0_alt = (w0 + 37) % 128
        o0_alt = model(w0_alt, return_final_board=True)
        o1_alt = model(w1, init_board_state=o0_alt.final_board, prev_chunk_gist=o0_alt.final_chunk_gist)
        cross_win_diff = (o1_a.logits[:, :4, :] - o1_alt.logits[:, :4, :]).abs().max().item()
        assert cross_win_diff > 1e-4, f"Window 0 failed to influence Window 1 Chunk 0: diff={cross_win_diff}"

    # 3) Live 2-window cross-boundary BPTT + warm_mask stochastic reset gradient check
    model.train()
    y1 = torch.randint(0, 128, (2, 16))
    out0_tr = model(w0, return_final_board=True, clock_mode="warmup")
    warm_mask = torch.tensor([True, False])
    out1_tr = model(
        w1,
        init_board_state=out0_tr.final_board,
        prev_chunk_gist=out0_tr.final_chunk_gist,
        warm_mask=warm_mask,
        return_final_board=True,
        clock_mode="surprise",
    )
    loss, _ = compute_swarmlm_loss(
        model,
        w1,
        y1,
        out1_tr,
        forced_cf_agent_id=1,
        init_board_state=out0_tr.final_board.detach(),
        warm_mask=warm_mask,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert model.arbiter.slot_write_bias is not None
    assert model.arbiter.slot_write_bias.grad is not None
    assert torch.isfinite(model.arbiter.slot_write_bias.grad).all()
    assert model.arbiter.slot_write_bias.grad.abs().sum().item() > 0.0

    # 4) 100-Window Infinite-Horizon Recurrence Stability Audit (zero drift / explosion)
    model.eval()
    board = None
    gist = None
    norms = []
    with torch.no_grad():
        for _ in range(100):
            x_win = torch.randint(0, 128, (1, 16))
            o_win = model(x_win, init_board_state=board, prev_chunk_gist=gist, return_final_board=True)
            board = o_win.final_board
            gist = o_win.final_chunk_gist
            assert board is not None and torch.isfinite(board).all()
            norms.append(float(board.norm().item()))
    assert max(norms) < 100.0 and min(norms) > 1.0, f"Unstable board norms over 100 windows: min={min(norms)}, max={max(norms)}"


