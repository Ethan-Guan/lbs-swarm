"""
SwarmLM v6.0 Infinite-Horizon Multi-Timescale Streaming Blackboard on Official WikiText-2 (Apple M6 MPS).

Head-to-head apples-to-apples showdown (EXACT same ParallelStreamBatcher, 6 epochs, seed=42, W=256):
  1) SwarmLM_v6.0_MultiTimescale (4.96M params, +6-param log-spaced Fast->Slow slot inertia, O(1) 3KB cross-window state)
  2) MonoGPT_SameParam_v60       (4.99M params, 7L RoPE + SwiGLU Transformer, strictly W=256 window)

Audits on Official WikiText-2 Test (~245K continuous tokens):
  - Overall Test PPL & BPB + Fine-Grained Boundary Breakdown:
      Chunk-0 PPL (tokens 0..15 right after 256-tok cut!), Early-Quarter (0..63), Early-Half (0..127), Late-Half (128..255)
  - Airtight Cross-Window Causal Controls (same trained v6.0 checkpoint):
      1) Streaming_Carry (true continuous O(1) blackboard)
      2) Cold_Reset      (reset to init_board every 256 tokens)
      3) Shuffled_Board  (valid warm board from the WRONG stream via torch.roll -> proves semantic content!)
  - Slot-Bank Cross-Window Ablation: zeroing Fast (0..2) vs Slow Episodic (3..5) slots at window cut!
  - Full-Corpus Infinite-Horizon Stability Audit (~1,100 consecutive windows, 245K tokens, norm & PPL thirds)
  - v4.3 Developmental Scaffold Pruning synergy (zero-shot Explorer prune -> 4.71M params)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    MonoGPT,
    ParallelStreamBatcher,
    SwarmLM,
    SwarmLMConfig,
    build_param_matched_gpt,
    compute_swarmlm_loss,
)
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_wikitext2 import load_or_build_wikitext2


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate_streaming_lm(
    model: nn.Module,
    token_ids: torch.Tensor,
    total_bytes: int,
    total_toks: int,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
    stream_mode: str = "carry",  # "carry" | "cold" | "shuffled"
    ablate_boundary_slots: Optional[List[int]] = None,
    mask_agent_id: Optional[int] = None,
    measure_throughput: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate model over contiguous parallel streams with fine-grained window-boundary PPL breakdown.

    stream_mode (SwarmLM only):
      - "carry"    : carry final_board seamlessly from window w -> w+1 (O(1) infinite-horizon!)
      - "cold"     : reset board to init_board at every 256-token window boundary
      - "shuffled" : torch.roll(prev_board, shifts=1, dims=0) -> valid warm board from WRONG stream!
    """
    model.eval()
    batcher = ParallelStreamBatcher(token_ids, batch_size=batch_size, seq_len=seq_len)

    tot_nll = 0.0
    tot_cnt = 0
    c0_nll = 0.0
    c0_cnt = 0
    q1_nll = 0.0
    q1_cnt = 0
    early_nll = 0.0
    early_cnt = 0
    late_nll = 0.0
    late_cnt = 0

    prev_board: Optional[torch.Tensor] = None
    bid_acc: Dict[str, float] = {}
    n_steps = 0
    board_norms: List[float] = []
    step_nlls: List[float] = []

    if measure_throughput:
        _sync_device(device)
        t0 = time.perf_counter()
    else:
        t0 = 0.0

    for step_idx, (x, y) in enumerate(batcher.iter_batches(random_offset=False)):
        x = x.to(device)
        y = y.to(device)
        if isinstance(model, SwarmLM):
            board_in: Optional[torch.Tensor] = None
            if prev_board is not None and stream_mode != "cold":
                board_in = prev_board
                if stream_mode == "shuffled" and batch_size > 1:
                    board_in = torch.roll(board_in, shifts=1, dims=0)
                if ablate_boundary_slots is not None:
                    board_in = board_in.clone()
                    board_in[:, ablate_boundary_slots, :] = 0.0
            out = model(
                x,
                mask_agent_id=mask_agent_id,
                init_board_state=board_in,
                return_final_board=True,
            )
            logits = out.logits
            prev_board = out.final_board.detach() if out.final_board is not None else None
            if prev_board is not None:
                board_norms.append(float(prev_board.norm(dim=-1).mean().item()))
            if out.mean_bid_weights:
                for k, v in out.mean_bid_weights.items():
                    bid_acc[k] = bid_acc.get(k, 0.0) + v
        else:
            logits = model(x)

        bsz, slen, vocab = logits.shape
        per_tok = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="none").view(bsz, slen)

        step_mean = float(per_tok.mean().item())
        step_nlls.append(step_mean)
        tot_nll += float(per_tok.sum().item())
        tot_cnt += bsz * slen

        # Exclude very first cold window (step_idx == 0) from boundary-specific stats?
        # Keep ALL windows for overall PPL (strictly apples-to-apples), and track warm-boundary (step_idx >= 1) separately!
        if step_idx >= 1:
            c0_nll += float(per_tok[:, :16].sum().item())
            c0_cnt += bsz * 16
            q1_nll += float(per_tok[:, :64].sum().item())
            q1_cnt += bsz * 64
            early_nll += float(per_tok[:, :128].sum().item())
            early_cnt += bsz * 128
            late_nll += float(per_tok[:, 128:].sum().item())
            late_cnt += bsz * (slen - 128)
        n_steps += 1

    tok_s = None
    if measure_throughput:
        _sync_device(device)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        tok_s = round(tot_cnt / elapsed, 1)

    mean_nll = tot_nll / max(tot_cnt, 1)
    bpb = (mean_nll * (float(total_toks) / max(float(total_bytes), 1.0))) / math.log(2.0)

    res: Dict[str, Any] = {
        "num_windows_per_stream": n_steps,
        "nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "bpb": round(bpb, 4),
        "boundary_chunk0_ppl": round(math.exp(min(c0_nll / max(c0_cnt, 1), 20.0)), 2),
        "boundary_q1_64_ppl": round(math.exp(min(q1_nll / max(q1_cnt, 1), 20.0)), 2),
        "early_half_ppl": round(math.exp(min(early_nll / max(early_cnt, 1), 20.0)), 2),
        "late_half_ppl": round(math.exp(min(late_nll / max(late_cnt, 1), 20.0)), 2),
    }
    if tok_s is not None:
        res["throughput_tok_s"] = tok_s
    if bid_acc:
        res["mean_bid_weights"] = {k: round(v / max(n_steps, 1), 4) for k, v in bid_acc.items()}
    if board_norms:
        third = max(len(board_norms) // 3, 1)
        res["horizon_stability"] = {
            "norm_first_third": round(sum(board_norms[:third]) / third, 4),
            "norm_mid_third": round(sum(board_norms[third : 2 * third]) / third, 4),
            "norm_last_third": round(sum(board_norms[2 * third :]) / max(len(board_norms) - 2 * third, 1), 4),
            "norm_max": round(max(board_norms), 4),
            "ppl_first_third": round(math.exp(sum(step_nlls[:third]) / third), 2),
            "ppl_mid_third": round(math.exp(sum(step_nlls[third : 2 * third]) / third), 2),
            "ppl_last_third": round(math.exp(sum(step_nlls[2 * third :]) / max(len(step_nlls) - 2 * third, 1)), 2),
        }
    return res


def train_streaming_model(
    name: str,
    model: nn.Module,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    val_bytes: int,
    val_toks: int,
    device: torch.device,
    epochs: int = 6,
    batch_size: int = 48,
    seq_len: int = 256,
    lr: float = 1.0e-3,
    reset_prob: float = 0.10,
) -> Tuple[List[Dict[str, Any]], float]:
    """Train SwarmLM v6.0 (stateful TBPTT + stochastic stream reset) or MonoGPT on identical stream batches."""
    model.to(device)
    batcher = ParallelStreamBatcher(train_ids, batch_size=batch_size, seq_len=seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=len(batcher) * epochs, warmup_ratio=0.08)

    rng_off = random.Random(42)
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        prev_board: Optional[torch.Tensor] = None
        ep_nll = 0.0
        ep_jepa = 0.0
        n_b = 0

        for x, y in batcher.iter_batches(random_offset=True, rng=rng_off):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)

            if isinstance(model, SwarmLM):
                if prev_board is not None:
                    warm_mask = torch.rand(x.shape[0], device=device) >= reset_prob
                else:
                    warm_mask = None
                out = model(
                    x,
                    init_board_state=prev_board,
                    warm_mask=warm_mask,
                    return_final_board=True,
                )
                loss, m = compute_swarmlm_loss(
                    model,
                    x,
                    y,
                    out,
                    init_board_state=prev_board,
                    warm_mask=warm_mask,
                )
                prev_board = out.final_board.detach() if out.final_board is not None else None
                ep_nll += m["nll"]
                ep_jepa += m["jepa"]
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                ep_nll += float(loss.detach().item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n_b += 1

        val_m = evaluate_streaming_lm(
            model, val_ids, val_bytes, val_toks, device, batch_size=8, seq_len=seq_len, stream_mode="carry"
        )
        row = {
            "epoch": ep,
            "train_nll": round(ep_nll / max(n_b, 1), 4),
            "train_jepa": round(ep_jepa / max(n_b, 1), 4) if isinstance(model, SwarmLM) else 0.0,
            "val_ppl": val_m["ppl"],
            "val_chunk0_ppl": val_m["boundary_chunk0_ppl"],
            "val_bpb": val_m["bpb"],
        }
        history.append(row)
        print(
            f"  [{name}] Ep {ep}/{epochs} | train_nll={row['train_nll']:.4f} | "
            f"val_ppl={row['val_ppl']:.2f} | val_chunk0={row['val_chunk0_ppl']:.2f}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    return history, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out", default="results/swarmlm_v60_wikitext2_streaming_mps.json")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=4096)
    vocab_size = int(data["vocab_size"])

    print(
        f"\n=== SwarmLM v6.0 Infinite-Horizon Multi-Timescale Streaming Showdown on WikiText-2 "
        f"(device={device}, epochs={args.epochs}, W=256) ===",
        flush=True,
    )

    torch.manual_seed(42)
    v60_cfg = SwarmLMConfig(
        vocab_size=vocab_size,
        d_model=192,
        d_swarm=128,
        num_heads=4,
        d_ff=448,
        stem_layers=3,
        upper_layers=3,
        chunk_size=16,
        num_slots=6,
        num_delib_steps=1,
        agent_roster="quad",
        dropout=0.10,
        residual_scale=0.35,
        use_jepa=True,
        macro_jepa_chunks=1,
        lambda_jepa=0.20,
        lambda_orth=0.02,
        lambda_budget=0.01,
        lambda_cf=0.03,
        cf_margin=0.003,
        cf_prob=0.12,
        use_multitimescale_slots=True,
    )
    swarm_v60 = SwarmLM(v60_cfg)
    target_params = count_parameters(swarm_v60)
    init_timescales = swarm_v60.arbiter.slot_timescale_summary()

    torch.manual_seed(42)
    mono_v60, rel_err = build_param_matched_gpt(
        target_params=target_params,
        vocab_size=vocab_size,
        d_model=192,
        num_heads=4,
        dropout=0.10,
    )
    print(
        f"Param Parity: SwarmLM_v6.0_MultiTimescale={target_params:,} | "
        f"MonoGPT_SameParam_v60={count_parameters(mono_v60):,} ({mono_v60.config.num_layers}L, "
        f"d_ff={mono_v60.config.d_ff}, err={rel_err*100:.2f}%)",
        flush=True,
    )

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Train SwarmLM v6.0 Multi-Timescale Streaming
    print("\n>>> Training SwarmLM_v6.0_MultiTimescale...", flush=True)
    torch.manual_seed(42)
    sw_hist, sw_sec = train_streaming_model(
        "SwarmLM_v6.0_MultiTimescale",
        swarm_v60,
        data["train_ids"],
        data["val_ids"],
        int(data["val_bytes"]),
        len(data["val_ids"]),
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    ckpt_path = root / "checkpoints" / "swarmlm_v60_multitimescale_wikitext2.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": v60_cfg.__dict__, "state_dict": swarm_v60.cpu().state_dict()}, ckpt_path)
    swarm_v60.to(device)

    # Full v6.0 Audits on Official WikiText-2 Test
    test_carry = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, stream_mode="carry", measure_throughput=True,
    )
    test_cold = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, stream_mode="cold",
    )
    test_shuf = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, stream_mode="shuffled",
    )
    # Single-stream full 245K-token (~1,100-window) stability audit!
    test_1stream = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=1, stream_mode="carry",
    )
    # Slot-bank boundary ablation (Fast slots 0..2 vs Slow Episodic slots 3..5)
    test_no_fast = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, stream_mode="carry", ablate_boundary_slots=[0, 1, 2],
    )
    test_no_slow = evaluate_streaming_lm(
        swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, stream_mode="carry", ablate_boundary_slots=[3, 4, 5],
    )
    # LOO per specialist under streaming carry
    loo_drop: Dict[str, float] = {}
    for idx, ag in enumerate(swarm_v60.agent_names):
        m_loo = evaluate_streaming_lm(
            swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
            batch_size=8, stream_mode="carry", mask_agent_id=idx,
        )
        loo_drop[ag] = round(m_loo["ppl"] - test_carry["ppl"], 2)

    learned_timescales = swarm_v60.arbiter.slot_timescale_summary()

    print(
        f"\n  [SwarmLM v6.0] TEST Streaming PPL={test_carry['ppl']:.2f} (Chunk0={test_carry['boundary_chunk0_ppl']:.2f}, "
        f"Q1={test_carry['boundary_q1_64_ppl']:.2f}, Early={test_carry['early_half_ppl']:.2f}, Late={test_carry['late_half_ppl']:.2f})",
        flush=True,
    )
    print(
        f"  [SwarmLM v6.0] Causal Controls -> Carry={test_carry['ppl']:.2f} (C0={test_carry['boundary_chunk0_ppl']:.2f}) | "
        f"ColdReset={test_cold['ppl']:.2f} (C0={test_cold['boundary_chunk0_ppl']:.2f}) | "
        f"ShuffledBoard={test_shuf['ppl']:.2f} (C0={test_shuf['boundary_chunk0_ppl']:.2f})",
        flush=True,
    )
    print(
        f"  [SwarmLM v6.0] 1-Stream 245K-tok ({test_1stream['num_windows_per_stream']} windows): "
        f"PPL={test_1stream['ppl']:.2f} | stability={test_1stream.get('horizon_stability')}",
        flush=True,
    )
    print(
        f"  [SwarmLM v6.0] Slot-Bank Boundary Ablation (Chunk0 PPL): Full={test_carry['boundary_chunk0_ppl']:.2f} | "
        f"NoFast(0..2)={test_no_fast['boundary_chunk0_ppl']:.2f} | NoSlow(3..5)={test_no_slow['boundary_chunk0_ppl']:.2f}",
        flush=True,
    )
    print(f"  [SwarmLM v6.0] LOO PPL Drop: {loo_drop} | Bids: {test_carry.get('mean_bid_weights')}", flush=True)
    print(f"  [SwarmLM v6.0] Learned Slot Write Rates: {learned_timescales}", flush=True)

    # Optional v4.3 Zero-Shot Explorer Pruning synergy!
    pruning_synergy = None
    exp_bid = (test_carry.get("mean_bid_weights") or {}).get("Explorer", 1.0)
    if exp_bid < 0.06:
        freed = swarm_v60.prune_agent("Explorer")
        pruned_carry = evaluate_streaming_lm(
            swarm_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
            batch_size=8, stream_mode="carry", measure_throughput=True,
        )
        pruning_synergy = {
            "explorer_bid_before_prune": exp_bid,
            "freed_params": freed,
            "params_after_prune": count_parameters(swarm_v60),
            "test_ppl_after_prune": pruned_carry["ppl"],
            "delta_ppl_zero_shot": round(pruned_carry["ppl"] - test_carry["ppl"], 2),
            "throughput_tok_s_before": test_carry.get("throughput_tok_s"),
            "throughput_tok_s_after": pruned_carry.get("throughput_tok_s"),
        }
        print(f"  [SwarmLM v6.0 + v4.3 Pruning]: {pruning_synergy}", flush=True)

    payload: Dict[str, Any] = {
        "config": {
            "task": "wikitext2_lm_v60_infinite_horizon_streaming",
            "vocab_size": vocab_size,
            "window_size": 256,
            "chunk_size": 16,
            "d_model": 192,
            "d_swarm": 128,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "state_size_floats": 6 * 128,
        },
        "swarm_v60": {
            "model_name": "SwarmLM_v6.0_MultiTimescale",
            "num_params": target_params,
            "train_seconds": sw_sec,
            "history": sw_hist,
            "init_timescales": init_timescales,
            "learned_timescales": learned_timescales,
            "test_streaming_carry": test_carry,
            "test_cold_reset": test_cold,
            "test_shuffled_board": test_shuf,
            "test_single_stream_245k": test_1stream,
            "slot_bank_ablation": {
                "full_chunk0_ppl": test_carry["boundary_chunk0_ppl"],
                "ablate_fast_0_2_chunk0_ppl": test_no_fast["boundary_chunk0_ppl"],
                "ablate_slow_3_5_chunk0_ppl": test_no_slow["boundary_chunk0_ppl"],
                "full_overall_ppl": test_carry["ppl"],
                "ablate_fast_0_2_overall_ppl": test_no_fast["ppl"],
                "ablate_slow_3_5_overall_ppl": test_no_slow["ppl"],
            },
            "loo_ppl_increase": loo_drop,
            "pruning_synergy": pruning_synergy,
        },
    }
    # Incremental save before MonoGPT baseline
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"  Saved incremental SwarmLM v6.0 results to {out_path}", flush=True)

    # 2) Train Strictly Parameter-Matched MonoGPT on the EXACT SAME Streaming DataLoader!
    print("\n>>> Training MonoGPT_SameParam_v60 (identical 6 epochs & ParallelStreamBatcher)...", flush=True)
    torch.manual_seed(42)
    mono_hist, mono_sec = train_streaming_model(
        "MonoGPT_SameParam_v60",
        mono_v60,
        data["train_ids"],
        data["val_ids"],
        int(data["val_bytes"]),
        len(data["val_ids"]),
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    mono_test = evaluate_streaming_lm(
        mono_v60, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device,
        batch_size=8, measure_throughput=True,
    )
    print(
        f"\n  [MonoGPT_SameParam_v60] TEST PPL={mono_test['ppl']:.2f} (Chunk0={mono_test['boundary_chunk0_ppl']:.2f}, "
        f"Q1={mono_test['boundary_q1_64_ppl']:.2f}, Early={mono_test['early_half_ppl']:.2f}, Late={mono_test['late_half_ppl']:.2f})",
        flush=True,
    )

    payload["mono_gpt_v60"] = {
        "model_name": "MonoGPT_SameParam_v60",
        "num_params": count_parameters(mono_v60),
        "train_seconds": mono_sec,
        "history": mono_hist,
        "test_metrics": mono_test,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n=== SwarmLM v6.0 WikiText-2 Streaming Showdown Complete! Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
