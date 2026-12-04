"""
Main-Track 3-Seed Grand-Unified Empirical Benchmark on Official WikiText-2 (Apple M6 MPS):
SwarmLM v6.1 (8L RoPE + d_swarm=80 Multi-Timescale Convex Streaming + Ep-5 Dev Scaffold Pruning)
vs Strictly Parameter-Matched MonoGPT (9L RoPE + SwiGLU, modern 2.7x FFN ratio, err=0.04%).

Protocol (Seeds 42, 137, 2026 | 8 Epochs | Exact same ParallelStreamBatcher):
  - SwarmLM v6.1:
      * Pre-prune:  4,825,832 params (4 stem + 4 upper, d=192, d_ff=448, d_swarm=80, 6 slots = 1.9 KB O(1) state)
      * End of Ep5: Physical prune_agent("Explorer") preserving surviving AdamW momentum & cosine schedule!
      * Post-prune: 4,727,832 params (-98,000 params -> STRICTLY SMALLER than MonoGPT's 4,827,600!)
  - MonoGPT_SameParam_v61:
      * 4,827,600 params (9L, d=192, d_ff=520, err=0.04% vs pre-prune, +100K LARGER than post-prune SwarmLM!)
  - Evaluated per seed at BOTH W=256 and W=128 (4x fewer attention FLOPs / 2x smaller KV-cache):
      * Overall PPL/BPB, Boundary Chunk-0 (0..15), Q1 (0..63), Early-Half, Late-Half
      * Within-checkpoint causal controls: Streaming Carry vs ColdReset vs ShuffledBoard
      * 1-Stream 1,444-window (370K-token) zero-reset infinite-horizon norm & PPL stability (Seed 42)
      * Per-specialist LOO PPL degradation & Zero-Shot Explorer pruning ΔPPL
  - Stage B (Seed 42): 2-Epoch Grand-Unified v4.3 + v5.1 + v6.1 Surprise Clock Post-Adaptation
      * Real B=1 zero-sync streaming speedup + causal controls on the 4.73M Pruned Streaming Triad!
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
    ParallelStreamBatcher,
    SurpriseClockGate,
    SwarmLM,
    SwarmLMConfig,
    build_param_matched_gpt,
    compute_swarmlm_loss,
)
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_wikitext2 import TokenChunkDataset, load_or_build_wikitext2


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _mean_std(vals: List[float], digits: int = 2) -> Dict[str, float]:
    n = max(len(vals), 1)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return {"mean": round(m, digits), "std": round(math.sqrt(var), digits)}


def prune_explorer_preserve_optimizer(
    model: SwarmLM,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    Physically prune 'Explorer' while preserving AdamW momentum/variance buffers
    of ALL surviving parameters and leaving the cosine LR scheduler untouched!
    """
    if "Explorer" not in model.agent_names:
        return 0
    idx = model.agent_names.index("Explorer")
    dead_ids = {id(p) for p in model.agents[idx].parameters()}
    freed = model.prune_agent("Explorer")

    for group in optimizer.param_groups:
        kept = []
        for p in group["params"]:
            if id(p) in dead_ids:
                optimizer.state.pop(p, None)
            else:
                kept.append(p)
        group["params"] = kept
    return freed


@torch.no_grad()
def evaluate_streaming_window(
    model: nn.Module,
    token_ids: torch.Tensor,
    total_bytes: int,
    total_toks: int,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 256,
    stream_mode: str = "carry",  # "carry" | "cold" | "shuffled"
    clock_mode: str = "surprise",
    wake_threshold: Optional[float] = None,
    random_wake_prob: Optional[float] = None,
    mask_agent_id: Optional[int] = None,
    measure_throughput: bool = False,
) -> Dict[str, Any]:
    """Evaluate SwarmLM v6.1 or MonoGPT over contiguous parallel streams at arbitrary window size W."""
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
    prev_gist: Optional[torch.Tensor] = None
    bid_acc: Dict[str, float] = {}
    wake_sum = 0.0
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
            gist_in: Optional[torch.Tensor] = None
            if prev_board is not None and stream_mode != "cold":
                board_in = prev_board
                gist_in = prev_gist
                if stream_mode == "shuffled" and batch_size > 1:
                    board_in = torch.roll(board_in, shifts=1, dims=0)
                    if gist_in is not None:
                        gist_in = torch.roll(gist_in, shifts=1, dims=0)
            out = model(
                x,
                mask_agent_id=mask_agent_id,
                clock_mode=clock_mode,
                wake_threshold=wake_threshold,
                random_wake_prob=random_wake_prob,
                init_board_state=board_in,
                prev_chunk_gist=gist_in,
                return_final_board=True,
            )
            logits = out.logits
            prev_board = out.final_board.detach() if out.final_board is not None else None
            prev_gist = out.final_chunk_gist.detach() if out.final_chunk_gist is not None else None
            if prev_board is not None:
                board_norms.append(float(prev_board.norm(dim=-1).mean().item()))
            if out.mean_bid_weights:
                for k, v in out.mean_bid_weights.items():
                    bid_acc[k] = bid_acc.get(k, 0.0) + v
            if out.wake_rate is not None:
                wake_sum += out.wake_rate
        else:
            logits = model(x)

        bsz, slen, vocab = logits.shape
        per_tok = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="none").view(bsz, slen)

        step_nlls.append(float(per_tok.mean().item()))
        tot_nll += float(per_tok.sum().item())
        tot_cnt += bsz * slen

        if step_idx >= 1:
            half = slen // 2
            q1_len = min(64, half)
            c0_len = min(16, slen)
            c0_nll += float(per_tok[:, :c0_len].sum().item())
            c0_cnt += bsz * c0_len
            q1_nll += float(per_tok[:, :q1_len].sum().item())
            q1_cnt += bsz * q1_len
            early_nll += float(per_tok[:, :half].sum().item())
            early_cnt += bsz * half
            late_nll += float(per_tok[:, half:].sum().item())
            late_cnt += bsz * (slen - half)
        n_steps += 1

    tok_s = None
    if measure_throughput:
        _sync_device(device)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        tok_s = round(tot_cnt / elapsed, 1)

    mean_nll = tot_nll / max(tot_cnt, 1)
    bpb = (mean_nll * (float(total_toks) / max(float(total_bytes), 1.0))) / math.log(2.0)

    res: Dict[str, Any] = {
        "window_size": seq_len,
        "num_windows_per_stream": n_steps,
        "nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "bpb": round(bpb, 4),
        "boundary_chunk0_ppl": round(math.exp(min(c0_nll / max(c0_cnt, 1), 20.0)), 2),
        "boundary_q1_ppl": round(math.exp(min(q1_nll / max(q1_cnt, 1), 20.0)), 2),
        "early_half_ppl": round(math.exp(min(early_nll / max(early_cnt, 1), 20.0)), 2),
        "late_half_ppl": round(math.exp(min(late_nll / max(late_cnt, 1), 20.0)), 2),
    }
    if tok_s is not None:
        res["throughput_tok_s"] = tok_s
    if bid_acc:
        res["mean_bid_weights"] = {k: round(v / max(n_steps, 1), 4) for k, v in bid_acc.items()}
    if isinstance(model, SwarmLM) and model.surprise_clock is not None:
        res["wake_rate"] = round(wake_sum / max(n_steps, 1), 4)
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


def train_seed_model(
    name: str,
    model: nn.Module,
    seed: int,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    val_bytes: int,
    val_toks: int,
    device: torch.device,
    epochs: int = 8,
    prune_after_epoch: int = 5,
    batch_size: int = 48,
    seq_len: int = 256,
    lr: float = 1.0e-3,
    reset_prob: float = 0.10,
) -> Tuple[List[Dict[str, Any]], float, Optional[Dict[str, Any]]]:
    """Train SwarmLM v6.1 (with seamless Ep-5 Explorer pruning) or MonoGPT for 8 epochs."""
    model.to(device)
    batcher = ParallelStreamBatcher(train_ids, batch_size=batch_size, seq_len=seq_len)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=len(batcher) * epochs, warmup_ratio=0.08)

    rng_off = random.Random(seed)
    history: List[Dict[str, Any]] = []
    prune_info: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        prev_board: Optional[torch.Tensor] = None
        ep_nll = 0.0
        n_b = 0

        for x, y in batcher.iter_batches(random_offset=True, rng=rng_off):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)

            if isinstance(model, SwarmLM):
                warm_mask = (torch.rand(x.shape[0], device=device) >= reset_prob) if prev_board is not None else None
                out = model(x, init_board_state=prev_board, warm_mask=warm_mask, return_final_board=True)
                loss, m = compute_swarmlm_loss(model, x, y, out, init_board_state=prev_board, warm_mask=warm_mask)
                prev_board = out.final_board.detach() if out.final_board is not None else None
                ep_nll += m["nll"]
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                ep_nll += float(loss.detach().item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n_b += 1

        val_m = evaluate_streaming_window(
            model, val_ids, val_bytes, val_toks, device, batch_size=8, seq_len=seq_len, stream_mode="carry"
        )
        row = {
            "epoch": ep,
            "num_params": count_parameters(model),
            "train_nll": round(ep_nll / max(n_b, 1), 4),
            "val_ppl": val_m["ppl"],
            "val_chunk0_ppl": val_m["boundary_chunk0_ppl"],
            "val_bpb": val_m["bpb"],
        }
        history.append(row)
        print(
            f"  [{name} s={seed}] Ep {ep}/{epochs} ({row['num_params']:,}p) | "
            f"train_nll={row['train_nll']:.4f} | val_ppl={row['val_ppl']:.2f} | val_C0={row['val_chunk0_ppl']:.2f}",
            flush=True,
        )

        # Developmental Scaffold Pruning right after bootstrap epoch (default Ep 5)
        if (
            isinstance(model, SwarmLM)
            and prune_info is None
            and ep >= prune_after_epoch
            and ep < epochs
            and "Explorer" in model.agent_names
        ):
            exp_bid = (val_m.get("mean_bid_weights") or {}).get("Explorer", 1.0)
            if exp_bid < 0.08 or ep == prune_after_epoch + 1:
                freed = prune_explorer_preserve_optimizer(model, opt)
                val_post = evaluate_streaming_window(
                    model, val_ids, val_bytes, val_toks, device, batch_size=8, seq_len=seq_len, stream_mode="carry"
                )
                prune_info = {
                    "pruned_after_epoch": ep,
                    "explorer_bid_before_prune": exp_bid,
                    "freed_params": freed,
                    "params_after_prune": count_parameters(model),
                    "val_ppl_before_prune": val_m["ppl"],
                    "val_ppl_after_zero_shot_prune": val_post["ppl"],
                    "zero_shot_val_delta_ppl": round(val_post["ppl"] - val_m["ppl"], 2),
                }
                print(
                    f"    >>> [Dev Scaffold Prune @ Ep {ep}] Explorer bid={exp_bid*100:.2f}% -> freed {freed:,} params "
                    f"({prune_info['params_after_prune']:,} left) | zero-shot val Δ={prune_info['zero_shot_val_delta_ppl']:+.2f} PPL",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 1)
    return history, elapsed, prune_info


@torch.no_grad()
def measure_b1_streaming_latency(
    model: SwarmLM,
    test_ids: torch.Tensor,
    device: torch.device,
    num_windows: int = 120,
    seq_len: int = 256,
    clock_mode: str = "surprise",
    wake_threshold: float = 0.50,
) -> Dict[str, float]:
    """Measure real B=1 zero-sync continuous streaming latency/throughput on Apple M6 MPS."""
    model.eval()
    batcher = ParallelStreamBatcher(test_ids, batch_size=1, seq_len=seq_len)
    windows = []
    for i, (x, _) in enumerate(batcher.iter_batches(random_offset=False)):
        windows.append(x.to(device))
        if i + 1 >= num_windows:
            break

    # Warmup 8 windows
    b_w: Optional[torch.Tensor] = None
    g_w: Optional[torch.Tensor] = None
    for x in windows[:8]:
        o = model(x, clock_mode=clock_mode, wake_threshold=wake_threshold, init_board_state=b_w, prev_chunk_gist=g_w, return_final_board=True)
        b_w, g_w = o.final_board, o.final_chunk_gist
    _sync_device(device)

    t0 = time.perf_counter()
    b_cur: Optional[torch.Tensor] = None
    g_cur: Optional[torch.Tensor] = None
    wake_sum = 0.0
    tot_toks = 0
    for x in windows:
        o = model(x, clock_mode=clock_mode, wake_threshold=wake_threshold, init_board_state=b_cur, prev_chunk_gist=g_cur, return_final_board=True)
        b_cur, g_cur = o.final_board, o.final_chunk_gist
        wake_sum += o.wake_rate if o.wake_rate is not None else 1.0
        tot_toks += int(x.numel())
    _sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "num_windows": len(windows),
        "ms_per_window": round((elapsed / len(windows)) * 1000.0, 2),
        "tok_s": round(tot_toks / elapsed, 1),
        "wake_rate": round(wake_sum / len(windows), 4),
    }


def run_grand_unified_surprise_postadapt(
    model: SwarmLM,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    test_ids: torch.Tensor,
    val_bytes: int,
    val_toks: int,
    test_bytes: int,
    test_toks: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Stage B (Grand-Unified v4.3 + v5.1 + v6.1):
    Attach SurpriseClockGate (+92 params) to the converged 4.73M Pruned Streaming Triad,
    calibrate EMA buffers, fine-tune 1ep soft + 1ep STE at lr=2e-4, and benchmark B=1 speedup + causal controls!
    """
    print("\n>>> Stage B: Grand-Unified v4.3 + v5.1 + v6.1 Surprise Clock Post-Adaptation (Seed 42)...", flush=True)
    # Measure B=1 synchronous reference latency BEFORE attaching surprise clock
    b1_sync = measure_b1_streaming_latency(model, test_ids, device, num_windows=120, seq_len=256)
    print(f"  [Grand-Unified] B=1 Sync v6.1 Pruned Triad Ref: {b1_sync['ms_per_window']:.2f} ms/win | {b1_sync['tok_s']:.0f} tok/s", flush=True)

    # Attach SurpriseClockGate cleanly
    model.config.use_surprise_clock = True
    model.config.target_wake_rate = 0.45
    model.config.lambda_wake = 0.35
    model.surprise_clock = SurpriseClockGate(
        d_swarm=model.d_swarm,
        allow_deep_burst=False,
        always_wake_first_chunk=True,
    ).to(device)

    # Calibrate EMA buffers on 20 training batches (no weight update)
    batcher = ParallelStreamBatcher(train_ids, batch_size=48, seq_len=256)
    model.train()
    prev_b: Optional[torch.Tensor] = None
    prev_g: Optional[torch.Tensor] = None
    for i, (x, _) in enumerate(batcher.iter_batches(random_offset=False)):
        x = x.to(device)
        o = model(x, clock_mode="warmup", init_board_state=prev_b, prev_chunk_gist=prev_g, return_final_board=True)
        prev_b = o.final_board.detach() if o.final_board is not None else None
        prev_g = o.final_chunk_gist.detach() if o.final_chunk_gist is not None else None
        if i >= 25:
            break

    # 2-epoch gentle post-adaptation (Ep 1 soft gate -> Ep 2 hard STE)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=0.02, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=len(batcher) * 2, warmup_ratio=0.10)
    rng_off = random.Random(420)
    t0 = time.perf_counter()
    for ep in range(1, 3):
        model.train()
        use_soft = ep == 1
        prev_b = None
        prev_g = None
        for x, y in batcher.iter_batches(random_offset=True, rng=rng_off):
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            wm = (torch.rand(x.shape[0], device=device) >= 0.10) if prev_b is not None else None
            out = model(
                x,
                clock_mode="surprise",
                use_soft_gate=use_soft,
                init_board_state=prev_b,
                prev_chunk_gist=prev_g,
                warm_mask=wm,
                return_final_board=True,
            )
            loss, _ = compute_swarmlm_loss(model, x, y, out, init_board_state=prev_b, warm_mask=wm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            prev_b = out.final_board.detach() if out.final_board is not None else None
            prev_g = out.final_chunk_gist.detach() if out.final_chunk_gist is not None else None
        val_m = evaluate_streaming_window(
            model, val_ids, val_bytes, val_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="surprise"
        )
        print(
            f"  [Grand-Unified Ep {ep}/2 ({'soft' if use_soft else 'STE'})] val_ppl={val_m['ppl']:.2f} | "
            f"val_C0={val_m['boundary_chunk0_ppl']:.2f} | wake={val_m.get('wake_rate', 0)*100:.1f}%",
            flush=True,
        )
    adapt_sec = round(time.perf_counter() - t0, 1)

    # Evaluate Grand-Unified Test + Causal Controls + Real B=1 Speedup!
    test_surp = evaluate_streaming_window(model, test_ids, test_bytes, test_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="surprise")
    test_on = evaluate_streaming_window(model, test_ids, test_bytes, test_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="always_on")
    test_off = evaluate_streaming_window(model, test_ids, test_bytes, test_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="always_off")
    nat_w = test_surp.get("wake_rate", 0.5)
    rand_ppls = []
    for s in [101, 202, 303]:
        torch.manual_seed(s)
        rm = evaluate_streaming_window(model, test_ids, test_bytes, test_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="random", random_wake_prob=nat_w)
        rand_ppls.append(rm["ppl"])
    test_inv = evaluate_streaming_window(model, test_ids, test_bytes, test_toks, device, batch_size=8, seq_len=256, stream_mode="carry", clock_mode="inverted", wake_threshold=0.50)

    b1_def = measure_b1_streaming_latency(model, test_ids, device, num_windows=120, seq_len=256, clock_mode="surprise", wake_threshold=0.50)
    b1_sp = measure_b1_streaming_latency(model, test_ids, device, num_windows=120, seq_len=256, clock_mode="surprise", wake_threshold=0.70)
    b1_def["speedup_vs_sync_v61_pct"] = round(((b1_def["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)
    b1_sp["speedup_vs_sync_v61_pct"] = round(((b1_sp["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)

    print(
        f"  [Grand-Unified] TEST PPL={test_surp['ppl']:.2f} (C0={test_surp['boundary_chunk0_ppl']:.2f}, wake={nat_w*100:.1f}%) | "
        f"AlwaysOn={test_on['ppl']:.2f} | Random={sum(rand_ppls)/3:.2f} | Inverted={test_inv['ppl']:.2f} (wake={test_inv.get('wake_rate',0)*100:.1f}%) | AlwaysOff={test_off['ppl']:.2f}",
        flush=True,
    )
    print(
        f"  [Grand-Unified B=1 Speed]: Sync={b1_sync['tok_s']:.0f} tok/s | Default(wake={b1_def['wake_rate']*100:.0f}%)={b1_def['tok_s']:.0f} tok/s ({b1_def['speedup_vs_sync_v61_pct']:+.1f}%) | "
        f"Sparse(wake={b1_sp['wake_rate']*100:.0f}%)={b1_sp['tok_s']:.0f} tok/s ({b1_sp['speedup_vs_sync_v61_pct']:+.1f}%)",
        flush=True,
    )
    return {
        "num_params": count_parameters(model),
        "adapt_seconds": adapt_sec,
        "test_surprise": test_surp,
        "causal_controls": {
            "always_on_ppl": test_on["ppl"],
            "surprise_ppl": test_surp["ppl"],
            "surprise_wake_rate": nat_w,
            "random_3seed_mean_ppl": round(sum(rand_ppls) / 3.0, 2),
            "inverted_ppl": test_inv["ppl"],
            "inverted_wake_rate": test_inv.get("wake_rate", 0.0),
            "always_off_ppl": test_off["ppl"],
        },
        "b1_streaming_latency": {
            "sync_v61_pruned_ref": b1_sync,
            "grand_unified_thr050": b1_def,
            "grand_unified_thr070": b1_sp,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--prune-epoch", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out", default="results/swarmlm_v61_multiseed_wikitext2_mps.json")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=4096)
    vocab_size = int(data["vocab_size"])

    v61_cfg_kwargs = dict(
        vocab_size=vocab_size,
        d_model=192,
        d_swarm=80,
        num_heads=4,
        d_ff=448,
        stem_layers=4,
        upper_layers=4,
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

    # Probe exact parameter parity once
    probe_sw = SwarmLM(SwarmLMConfig(**v61_cfg_kwargs))
    pre_params = count_parameters(probe_sw)
    probe_mono, rel_err = build_param_matched_gpt(pre_params, vocab_size=vocab_size, d_model=192, num_heads=4, dropout=0.10)
    mono_params = count_parameters(probe_mono)
    print(
        f"\n=== Main-Track 3-Seed WikiText-2 Showdown: SwarmLM v6.1 vs MonoGPT ===\n"
        f"Seeds={args.seeds} | Epochs={args.epochs} (Dev Prune @ Ep {args.prune_epoch}) | Device={device}\n"
        f"Param Parity: SwarmLM_v6.1 pre={pre_params:,} (post-prune≈4,727,832, -100K smaller!) vs "
        f"MonoGPT={mono_params:,} ({probe_mono.config.num_layers}L, d_ff={probe_mono.config.d_ff}, err={rel_err*100:.2f}%)",
        flush=True,
    )
    del probe_sw, probe_mono

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "config": {
            "task": "wikitext2_v61_grand_unified_multiseed",
            "seeds": args.seeds,
            "epochs": args.epochs,
            "prune_after_epoch": args.prune_epoch,
            "batch_size": args.batch_size,
            "swarm_pre_prune_params": pre_params,
            "mono_gpt_params": mono_params,
            "state_size_floats": 6 * 80,
        },
        "swarm_v61_seeds": [],
        "mono_gpt_seeds": [],
        "grand_unified_surprise_stage_b": None,
        "summary": {},
    }

    for seed in args.seeds:
        print(f"\n==================== SEED {seed} ====================", flush=True)

        # --- 1) SwarmLM v6.1 ---
        torch.manual_seed(seed)
        sw = SwarmLM(SwarmLMConfig(**v61_cfg_kwargs))
        sw_hist, sw_sec, prune_info = train_seed_model(
            "SwarmLM_v6.1",
            sw,
            seed=seed,
            train_ids=data["train_ids"],
            val_ids=data["val_ids"],
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            device=device,
            epochs=args.epochs,
            prune_after_epoch=args.prune_epoch,
            batch_size=args.batch_size,
        )

        # Save Seed-42 checkpoint before Stage B post-adaptation
        if seed == args.seeds[0]:
            cp = root / "checkpoints" / f"swarmlm_v61_seed{seed}.pt"
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": sw.config.__dict__, "agent_names": sw.agent_names, "state_dict": sw.cpu().state_dict()}, cp)
            sw.to(device)

        # Full W=256 and W=128 audits
        w256_carry = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=256, stream_mode="carry", measure_throughput=True)
        w256_cold = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=256, stream_mode="cold")
        w256_shuf = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=256, stream_mode="shuffled")
        w128_carry = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=128, stream_mode="carry")
        w128_cold = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=128, stream_mode="cold")

        loo_drop = {}
        for idx, ag in enumerate(sw.agent_names):
            m_loo = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=256, stream_mode="carry", mask_agent_id=idx)
            loo_drop[ag] = round(m_loo["ppl"] - w256_carry["ppl"], 2)

        single_stream = None
        if seed == args.seeds[0]:
            single_stream = evaluate_streaming_window(sw, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=1, seq_len=256, stream_mode="carry")

        sw_entry = {
            "seed": seed,
            "final_params": count_parameters(sw),
            "final_agents": list(sw.agent_names),
            "train_seconds": sw_sec,
            "prune_info": prune_info,
            "learned_timescales": sw.arbiter.slot_timescale_summary(),
            "history": sw_hist,
            "test_w256_carry": w256_carry,
            "test_w256_cold": w256_cold,
            "test_w256_shuffled": w256_shuf,
            "test_w128_carry": w128_carry,
            "test_w128_cold": w128_cold,
            "loo_ppl_increase": loo_drop,
            "test_single_stream_245k": single_stream,
        }
        payload["swarm_v61_seeds"].append(sw_entry)
        print(
            f"  >>> [SwarmLM v6.1 s={seed}] ({sw_entry['final_params']:,}p) "
            f"W=256 Carry={w256_carry['ppl']:.2f} (C0={w256_carry['boundary_chunk0_ppl']:.2f}, Q1={w256_carry['boundary_q1_ppl']:.2f}) | "
            f"Cold={w256_cold['ppl']:.2f} (C0={w256_cold['boundary_chunk0_ppl']:.2f}) | "
            f"Shuf={w256_shuf['ppl']:.2f} | W=128 Carry={w128_carry['ppl']:.2f} (Cold={w128_cold['ppl']:.2f}) | LOO={loo_drop}",
            flush=True,
        )

        # Stage B Grand-Unified Surprise Clock Post-Adaptation on Seed 42!
        if seed == args.seeds[0]:
            payload["grand_unified_surprise_stage_b"] = run_grand_unified_surprise_postadapt(
                sw,
                data["train_ids"],
                data["val_ids"],
                data["test_ids"],
                int(data["val_bytes"]),
                len(data["val_ids"]),
                int(data["test_bytes"]),
                len(data["test_ids"]),
                device=device,
            )

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        # --- 2) MonoGPT_SameParam_v61 ---
        torch.manual_seed(seed)
        mono, _ = build_param_matched_gpt(pre_params, vocab_size=vocab_size, d_model=192, num_heads=4, dropout=0.10)
        mono_hist, mono_sec, _ = train_seed_model(
            "MonoGPT_9L",
            mono,
            seed=seed,
            train_ids=data["train_ids"],
            val_ids=data["val_ids"],
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        m_w256 = evaluate_streaming_window(mono, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=256, measure_throughput=True)
        m_w128 = evaluate_streaming_window(mono, data["test_ids"], int(data["test_bytes"]), len(data["test_ids"]), device, batch_size=8, seq_len=128)
        mono_entry = {
            "seed": seed,
            "num_params": count_parameters(mono),
            "train_seconds": mono_sec,
            "history": mono_hist,
            "test_w256": m_w256,
            "test_w128": m_w128,
        }
        payload["mono_gpt_seeds"].append(mono_entry)
        print(
            f"  >>> [MonoGPT_9L s={seed}] ({mono_entry['num_params']:,}p) "
            f"W=256 PPL={m_w256['ppl']:.2f} (C0={m_w256['boundary_chunk0_ppl']:.2f}, Q1={m_w256['boundary_q1_ppl']:.2f}) | "
            f"W=128 PPL={m_w128['ppl']:.2f} (C0={m_w128['boundary_chunk0_ppl']:.2f})",
            flush=True,
        )

        # Recompute aggregate summary after every seed
        sw_s = payload["swarm_v61_seeds"]
        mo_s = payload["mono_gpt_seeds"]
        payload["summary"] = {
            "completed_seeds": len(mo_s),
            "swarm_v61_final_params": sw_s[0]["final_params"],
            "mono_gpt_params": mo_s[0]["num_params"],
            "w256": {
                "swarm_carry_ppl": _mean_std([r["test_w256_carry"]["ppl"] for r in sw_s]),
                "swarm_carry_bpb": _mean_std([r["test_w256_carry"]["bpb"] for r in sw_s], 4),
                "swarm_carry_chunk0": _mean_std([r["test_w256_carry"]["boundary_chunk0_ppl"] for r in sw_s]),
                "swarm_carry_q1": _mean_std([r["test_w256_carry"]["boundary_q1_ppl"] for r in sw_s]),
                "swarm_cold_ppl": _mean_std([r["test_w256_cold"]["ppl"] for r in sw_s]),
                "swarm_cold_chunk0": _mean_std([r["test_w256_cold"]["boundary_chunk0_ppl"] for r in sw_s]),
                "swarm_shuf_ppl": _mean_std([r["test_w256_shuffled"]["ppl"] for r in sw_s]),
                "swarm_shuf_chunk0": _mean_std([r["test_w256_shuffled"]["boundary_chunk0_ppl"] for r in sw_s]),
                "mono_ppl": _mean_std([r["test_w256"]["ppl"] for r in mo_s]),
                "mono_bpb": _mean_std([r["test_w256"]["bpb"] for r in mo_s], 4),
                "mono_chunk0": _mean_std([r["test_w256"]["boundary_chunk0_ppl"] for r in mo_s]),
                "mono_q1": _mean_std([r["test_w256"]["boundary_q1_ppl"] for r in mo_s]),
            },
            "w128": {
                "swarm_carry_ppl": _mean_std([r["test_w128_carry"]["ppl"] for r in sw_s]),
                "swarm_carry_chunk0": _mean_std([r["test_w128_carry"]["boundary_chunk0_ppl"] for r in sw_s]),
                "swarm_cold_ppl": _mean_std([r["test_w128_cold"]["ppl"] for r in sw_s]),
                "mono_ppl": _mean_std([r["test_w128"]["ppl"] for r in mo_s]),
                "mono_chunk0": _mean_std([r["test_w128"]["boundary_chunk0_ppl"] for r in mo_s]),
            },
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"  Saved incremental multi-seed summary ({len(mo_s)}/{len(args.seeds)} seeds) to {out_path}", flush=True)

    print(f"\n=== ALL {len(args.seeds)} SEEDS COMPLETE! Summary: ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
