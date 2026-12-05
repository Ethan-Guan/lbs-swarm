"""Unit tests for SwarmLM v6.2 Scale-Ready Cloud Engineering (bf16, DDP-safe grads, presets, pruning, memmap)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    MemmapStreamBatcher,
    RetirementPruningTracker,
    SwarmLM,
    SwarmLMConfig,
    build_matched_scale_pair,
    compute_swarmlm_loss,
    prune_agent_with_optimizer,
)


def test_v62_scale_presets_exact_param_and_depth_parity() -> None:
    """Verify smoke_2m, route_c_35m, and route_b_125m have <0.1% param parity and depth-matched MonoGPT."""
    for preset in ("smoke_2m", "route_c_35m", "route_b_125m"):
        swarm, mono, rep = build_matched_scale_pair(preset)
        assert rep["rel_err_init"] < 0.001, f"{preset}: parity error {rep['rel_err_init']}"
        assert mono.config.num_layers >= swarm.config.stem_layers + swarm.config.upper_layers
        assert rep["swarm_params_post_prune"] < rep["swarm_params_init"]
        if preset == "route_b_125m":
            assert 120_000_000 <= rep["swarm_params_init"] <= 135_000_000
            assert rep["board_state_bytes_bf16"] == 4096


def test_v62_bf16_autocast_and_grad_checkpointing_ddp_safe_grads() -> None:
    """Verify bf16 AMP + gradient checkpointing yields finite grads on 100% of trainable params (zero unused DDP params)."""
    torch.manual_seed(62)
    swarm, mono, _ = build_matched_scale_pair("smoke_2m", use_grad_checkpointing=True, dropout=0.0)
    x = torch.randint(0, 1024, (2, 64))
    y = torch.randint(0, 1024, (2, 64))

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out0 = swarm(x, return_final_board=True, clock_mode="warmup")
        out1 = swarm(
            x,
            init_board_state=out0.final_board.detach(),
            prev_chunk_gist=out0.final_chunk_gist.detach(),
            warm_mask=torch.tensor([True, False]),
            return_final_board=True,
            clock_mode="surprise",
            collect_metrics=False,
        )
        loss, _ = compute_swarmlm_loss(
            swarm,
            x,
            y,
            out1,
            forced_cf_agent_id=1,
            init_board_state=out0.final_board.detach(),
            warm_mask=torch.tensor([True, False]),
            cf_model=swarm,
            collect_metrics=False,
        )
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in swarm.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"Missing grad (would break DDP!) on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite bf16 grad on {name}"

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        mlogits = mono(x)
        mloss = torch.nn.functional.cross_entropy(mlogits.float().reshape(-1, mlogits.shape[-1]), y.reshape(-1))
    assert torch.isfinite(mloss)
    mloss.backward()
    for name, p in mono.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad MonoGPT bf16 grad on {name}"

    # Also test partial-batch sparse Gather-Scatter (eval + no_grad) under bf16 autocast!
    swarm.eval()
    x_eval = torch.randint(0, 1024, (8, 64))
    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_sp = swarm(x_eval, clock_mode="random", random_wake_prob=0.5, return_final_board=True)
    assert torch.isfinite(out_sp.logits).all()
    assert out_sp.final_board is not None and torch.isfinite(out_sp.final_board).all()


def test_v62_strict_retirement_pruning_and_optimizer_preservation() -> None:
    """Never prune active Explorer; prune only after 2 consecutive <5% evals while preserving AdamW states."""
    torch.manual_seed(63)
    cfg = SwarmLMConfig(
        vocab_size=128,
        d_model=64,
        d_swarm=32,
        num_heads=4,
        d_ff=128,
        stem_layers=1,
        upper_layers=1,
        chunk_size=4,
        num_slots=4,
        num_delib_steps=1,
        dropout=0.0,
    )
    model = SwarmLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Run 1 optimizer step to populate AdamW momentum/variance buffers
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))
    loss, _ = compute_swarmlm_loss(model, x, y, model(x), forced_cf_agent_id=1)
    loss.backward()
    opt.step()
    opt.zero_grad()

    formalizer_param = next(model.agents[1].parameters())
    saved_exp_avg = opt.state[formalizer_param]["exp_avg"].clone()

    tracker = RetirementPruningTracker(agent_name="Explorer", bid_threshold=0.05, patience=2, min_evals_before_prune=2)
    # Active Explorer must NOT be pruned (fixes v6.1 forced-prune bug!)
    assert not tracker.observe({"Explorer": 0.34, "Formalizer": 0.30, "Memory": 0.20, "Critic": 0.16}, model)
    assert not tracker.observe({"Explorer": 0.02, "Formalizer": 0.40, "Memory": 0.30, "Critic": 0.28}, model)
    # Fluctuation back above threshold resets consecutive counter!
    assert not tracker.observe({"Explorer": 0.08, "Formalizer": 0.38, "Memory": 0.28, "Critic": 0.26}, model)
    assert not tracker.observe({"Explorer": 0.03, "Formalizer": 0.40, "Memory": 0.30, "Critic": 0.27}, model)
    # Second consecutive < 0.05 triggers natural retirement pruning!
    assert tracker.observe({"Explorer": 0.01, "Formalizer": 0.41, "Memory": 0.30, "Critic": 0.28}, model)

    before_p = count_parameters(model)
    freed = prune_agent_with_optimizer(model, opt, "Explorer")
    assert freed > 0 and count_parameters(model) == before_p - freed
    assert model.agent_names == ["Formalizer", "Memory", "Critic"]

    # Verify optimizer parameter count matches surviving model & Adam momentum was preserved!
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    model_param_ids = {id(p) for p in model.parameters()}
    assert opt_param_ids == model_param_ids
    assert torch.equal(opt.state[formalizer_param]["exp_avg"], saved_exp_avg)

    # Round-trip tracker serialization
    restored = RetirementPruningTracker.from_state_dict(tracker.state_dict())
    assert restored.bid_history == tracker.bid_history


def test_v62_memmap_stream_batcher_ddp_sharding_and_resume(tmp_path: Path) -> None:
    """Verify MemmapStreamBatcher continuity, zero rank overlap in DDP, and exact step-level resume."""
    bin_path = tmp_path / "tokens.bin"
    arr = np.arange(0, 2000, dtype=np.uint16)
    arr.tofile(bin_path)

    b_r0 = MemmapStreamBatcher(bin_path, batch_size=2, seq_len=16, dtype="uint16", rank=0, world_size=2)
    b_r1 = MemmapStreamBatcher(bin_path, batch_size=2, seq_len=16, dtype="uint16", rank=1, world_size=2)

    batches_r0 = list(b_r0.iter_batches(random_offset=False))
    batches_r1 = list(b_r1.iter_batches(random_offset=False))
    assert len(batches_r0) >= 5 and len(batches_r0) == len(batches_r1)

    # Exact stream continuity within each rank
    for i in range(len(batches_r0) - 1):
        assert torch.equal(batches_r0[i][1][:, -1], batches_r0[i + 1][0][:, 0])
        assert torch.equal(batches_r1[i][1][:, -1], batches_r1[i + 1][0][:, 0])

    # Strictly disjoint token sets across DDP ranks
    r0_toks = set(batches_r0[0][0].reshape(-1).tolist())
    r1_toks = set(batches_r1[0][0].reshape(-1).tolist())
    assert r0_toks.isdisjoint(r1_toks)

    # Exact resume from start_step=3
    resumed = list(b_r0.iter_batches(random_offset=False, start_step=3))
    assert len(resumed) == len(batches_r0) - 3
    for a, b in zip(batches_r0[3:], resumed):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
