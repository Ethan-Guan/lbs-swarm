"""
SwarmLM v6.2 Parameter-Parity Scale Presets for Local Smoke, Route C (RTX 4090), and Route B (125M H100).

All presets default to standard GPT-2 BPE (vocab_size=50257) for seamless cross-corpus evaluation on
WikiText-103, FineWeb-Edu, PG-19, LAMBADA, HellaSwag, PIQA, and ARC-Easy, with exact parameter parity
(< 0.5% relative error) against the RoPE + SwiGLU MonoGPT baseline.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Tuple

from lbs_swarm.core.baselines import count_parameters
from lbs_swarm.lm.mono_gpt import MonoGPT, MonoGPTConfig, build_param_matched_gpt
from lbs_swarm.lm.swarmlm import SwarmLM, SwarmLMConfig

GPT2_VOCAB_SIZE = 50257


def get_swarmlm_preset(
    preset: str,
    use_surprise_clock: bool = True,
    use_multitimescale_slots: bool = True,
    use_grad_checkpointing: bool = False,
    dropout: float = 0.05,
) -> Tuple[SwarmLMConfig, int]:
    """
    Return `(SwarmLMConfig, default_seq_len)` for a named v6.2 scale preset:
      - 'smoke_2m':     Tiny fast preset (~2M params, vocab 1024, W=128) for local CI & end-to-end smoke tests.
      - 'route_c_35m':  Route C Pre-Flight (1x RTX 4090, WikiText-103 103M tokens, ~35M total / ~15M body, W=512).
      - 'route_b_125m': Route B Main-Track GPT-2 Small (1x H100 / DDP, FineWeb-Edu 2.5B tokens, ~125M total, W=512).
    """
    if preset == "smoke_2m":
        cfg = SwarmLMConfig(
            vocab_size=1024,
            d_model=128,
            d_swarm=64,
            num_heads=4,
            d_ff=256,
            stem_layers=2,
            upper_layers=2,
            chunk_size=16,
            num_slots=6,
            num_delib_steps=1,
            agent_roster="quad",
            dropout=dropout,
            use_jepa=True,
            macro_jepa_chunks=1,
            use_surprise_clock=use_surprise_clock,
            target_wake_rate=0.50,
            lambda_wake=0.25,
            use_multitimescale_slots=use_multitimescale_slots,
            use_grad_checkpointing=use_grad_checkpointing,
        )
        return cfg, 128

    if preset == "route_c_35m":
        cfg = SwarmLMConfig(
            vocab_size=GPT2_VOCAB_SIZE,
            d_model=384,
            d_swarm=128,
            num_heads=6,
            swarm_num_heads=4,
            d_ff=1024,
            stem_layers=4,
            upper_layers=4,
            chunk_size=16,
            num_slots=8,
            num_delib_steps=1,
            agent_roster="quad",
            dropout=dropout,
            use_jepa=True,
            macro_jepa_chunks=1,
            lambda_jepa=0.15,
            lambda_orth=0.03,
            lambda_budget=0.01,
            lambda_cf=0.06,
            cf_prob=0.15,
            use_surprise_clock=use_surprise_clock,
            target_wake_rate=0.50,
            lambda_wake=0.25,
            use_multitimescale_slots=use_multitimescale_slots,
            use_grad_checkpointing=use_grad_checkpointing,
        )
        return cfg, 512

    if preset == "route_b_125m":
        cfg = SwarmLMConfig(
            vocab_size=GPT2_VOCAB_SIZE,
            d_model=768,
            d_swarm=256,
            num_heads=12,
            swarm_num_heads=8,
            d_ff=1792,
            stem_layers=6,
            upper_layers=6,
            chunk_size=16,
            num_slots=8,
            num_delib_steps=1,
            agent_roster="quad",
            dropout=dropout,
            use_jepa=True,
            macro_jepa_chunks=1,
            lambda_jepa=0.15,
            lambda_orth=0.03,
            lambda_budget=0.01,
            lambda_cf=0.05,
            cf_prob=0.10,
            use_surprise_clock=use_surprise_clock,
            target_wake_rate=0.50,
            lambda_wake=0.25,
            use_multitimescale_slots=use_multitimescale_slots,
            use_grad_checkpointing=use_grad_checkpointing,
        )
        return cfg, 512

    raise ValueError(f"Unknown preset '{preset}'. Expected one of: smoke_2m, route_c_35m, route_b_125m.")


def build_matched_scale_pair(
    preset: str,
    use_surprise_clock: bool = True,
    use_multitimescale_slots: bool = True,
    use_grad_checkpointing: bool = False,
    dropout: float = 0.05,
) -> Tuple[SwarmLM, MonoGPT, Dict[str, Any]]:
    """Build parameter-matched (SwarmLM v6.2, MonoGPT) pair for a given preset plus metadata report."""
    swarm_cfg, default_seq_len = get_swarmlm_preset(
        preset=preset,
        use_surprise_clock=use_surprise_clock,
        use_multitimescale_slots=use_multitimescale_slots,
        use_grad_checkpointing=use_grad_checkpointing,
        dropout=dropout,
    )
    swarm = SwarmLM(swarm_cfg)
    p_swarm = count_parameters(swarm)
    min_mono_layers = swarm_cfg.stem_layers + swarm_cfg.upper_layers
    mono, rel_err = build_param_matched_gpt(
        target_params=p_swarm,
        vocab_size=swarm_cfg.vocab_size,
        d_model=swarm_cfg.d_model,
        num_heads=swarm_cfg.num_heads,
        dropout=dropout,
        min_layers=min_mono_layers,
        max_layers=min_mono_layers + 2,
        use_grad_checkpointing=use_grad_checkpointing,
    )
    p_mono = count_parameters(mono)
    # Also report post-prune Triad parameter count (after natural Explorer retirement)
    explorer_params = (
        count_parameters(swarm.agents[0]) if "Explorer" in swarm.agent_names else 0
    )
    report = {
        "preset": preset,
        "default_seq_len": default_seq_len,
        "swarm_params_init": p_swarm,
        "swarm_params_post_prune": p_swarm - explorer_params,
        "explorer_scaffold_params": explorer_params,
        "mono_params": p_mono,
        "rel_err_init": round(float(rel_err), 6),
        "board_state_bytes_bf16": swarm_cfg.num_slots * swarm.d_swarm * 2,
        "swarm_config": asdict(swarm_cfg),
        "mono_config": asdict(mono.config),
    }
    return swarm, mono, report
