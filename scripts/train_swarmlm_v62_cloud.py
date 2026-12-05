#!/usr/bin/env python3
"""
SwarmLM v6.2 Production Cloud Scaling Trainer (Single-GPU & Multi-GPU DDP).

Designed for seamless execution on:
  - Local CPU / Apple MPS smoke verification (`--preset smoke_2m`)
  - Route C Pre-Flight: 1x RTX 4090 24GB on WikiText-103 (`--preset route_c_35m`)
  - Route B Main-Track: 1x H100 80GB or 2-4x A100/4090 DDP on FineWeb-Edu 2.5B (`--preset route_b_125m`)

Key v6.2 Engineering Guarantees:
  1) Exact < 0.05% parameter parity between SwarmLM v6.2 and depth-matched RoPE+SwiGLU MonoGPT
  2) Native CUDA bf16 AMP + TF32 + optional gradient checkpointing + optional torch.compile
  3) Multi-GPU PyTorch DDP (`torchrun`) with rank-disjoint MemmapStreamBatcher & deadlock-free LOO pass
  4) Infinite-Horizon Stateful TBPTT + 3-Phase Developmental Surprise Clock Curriculum
  5) Strict Retirement-Gated Explorer Pruning (bid < 0.05 for 2 consecutive evals; preserves Adam states!)
  6) Atomic checkpoint save & bit-clean `--resume` (handles post-prune checkpoints seamlessly!)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    MemmapStreamBatcher,
    MonoGPT,
    MonoGPTConfig,
    RetirementPruningTracker,
    SwarmLM,
    SwarmLMConfig,
    build_matched_scale_pair,
    compute_swarmlm_loss,
    prune_agent_with_optimizer,
)


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    """Auto-detect torchrun DDP environment or fall back to single-device CUDA/MPS/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device

    if torch.cuda.is_available():
        return 0, 1, 0, torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return 0, 1, 0, torch.device("mps")
    return 0, 1, 0, torch.device("cpu")


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int = 0) -> None:
    s = seed + rank * 1009
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def cosine_lr(step: int, max_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = min(1.0, float(step - warmup_steps) / float(max(max_steps - warmup_steps, 1)))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * coeff)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    decay_params = []
    no_decay_params = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in name or "bias" in name or "emb" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    kwargs: Dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95), "eps": 1e-8}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def amp_context(device: torch.device, amp_mode: str):
    if amp_mode == "none" or device.type == "mps":
        return nullcontext()
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def evaluate_stream(
    model: nn.Module,
    val_batcher: MemmapStreamBatcher,
    device: torch.device,
    amp_mode: str,
    is_swarm: bool,
    max_eval_steps: int = 80,
    clock_mode: str = "surprise",
) -> Dict[str, Any]:
    """
    Evaluate streaming Carry PPL, Cold-Reset PPL (SwarmLM), Boundary Chunk-0 PPL,
    wake rate, agent bids, and persistent board norm stability.
    """
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    chunk0_nll = 0.0
    chunk0_tokens = 0
    cold_nll = 0.0
    cold_tokens = 0

    board = None
    gist = None
    wake_vals: List[float] = []
    board_norms: List[float] = []
    bid_acc: Dict[str, float] = {}
    bid_count = 0

    c_size = model.config.chunk_size if is_swarm else 16

    for step_idx, (x_cpu, y_cpu) in enumerate(val_batcher.iter_batches(random_offset=False)):
        if step_idx >= max_eval_steps:
            break
        x = x_cpu.to(device, non_blocking=True)
        y = y_cpu.to(device, non_blocking=True)

        with amp_context(device, amp_mode):
            if is_swarm:
                out = model(
                    x,
                    init_board_state=board,
                    prev_chunk_gist=gist,
                    return_final_board=True,
                    clock_mode=clock_mode,
                    collect_metrics=True,
                )
                logits = out.logits.float()
                board = out.final_board
                gist = out.final_chunk_gist
                if out.wake_rate is not None:
                    wake_vals.append(out.wake_rate)
                if board is not None:
                    board_norms.append(float(board.float().norm(dim=-1).mean().item()))
                if out.mean_bid_weights:
                    for k, v in out.mean_bid_weights.items():
                        bid_acc[k] = bid_acc.get(k, 0.0) + float(v)
                    bid_count += 1

                # Cold-reset control on first 20 windows to verify cross-window memory gain!
                if step_idx > 0 and step_idx <= 20:
                    out_cold = model(x, clock_mode=clock_mode, collect_metrics=False)
                    c_loss = F.cross_entropy(out_cold.logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
                    cold_nll += float(c_loss.item())
                    cold_tokens += int(y.numel())
            else:
                logits = model(x).float()

        loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        total_nll += float(loss_sum.item())
        total_tokens += int(y.numel())

        # Boundary Chunk-0 PPL (only windows >= 1 where cross-window memory matters!)
        if step_idx >= 1:
            c0_loss = F.cross_entropy(logits[:, :c_size, :].reshape(-1, logits.shape[-1]), y[:, :c_size].reshape(-1), reduction="sum")
            chunk0_nll += float(c0_loss.item())
            chunk0_tokens += int(y[:, :c_size].numel())

    mean_nll = total_nll / max(total_tokens, 1)
    c0_mean = chunk0_nll / max(chunk0_tokens, 1)
    res: Dict[str, Any] = {
        "val_nll": round(mean_nll, 5),
        "val_ppl": round(math.exp(min(mean_nll, 20.0)), 4),
        "chunk0_ppl": round(math.exp(min(c0_mean, 20.0)), 4) if chunk0_tokens > 0 else None,
        "eval_tokens": total_tokens,
    }
    if is_swarm:
        if cold_tokens > 0:
            res["cold_ppl"] = round(math.exp(min(cold_nll / cold_tokens, 20.0)), 4)
        if wake_vals:
            res["wake_rate"] = round(sum(wake_vals) / len(wake_vals), 4)
        if board_norms:
            res["board_norm_mean"] = round(sum(board_norms) / len(board_norms), 4)
            res["board_norm_max"] = round(max(board_norms), 4)
        if bid_count > 0:
            res["mean_bids"] = {k: round(v / bid_count, 4) for k, v in bid_acc.items()}
        ts = model.arbiter.slot_timescale_summary()
        if ts is not None:
            res["slot_base_write_rate"] = ts["slot_base_write_rate"]
    model.train()
    return res


def atomic_save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def train_one_arch(
    arch: str,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    local_rank: int,
    device: torch.device,
) -> Dict[str, Any]:
    is_master = rank == 0
    is_swarm = arch == "swarm"
    run_dir = args.out_dir / arch
    if is_master:
        run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed, rank=rank)

    swarm_m, mono_m, parity_report = build_matched_scale_pair(
        preset=args.preset,
        use_surprise_clock=not args.no_surprise_clock,
        use_multitimescale_slots=not args.no_multitimescale,
        use_grad_checkpointing=args.grad_checkpoint,
        dropout=args.dropout,
    )
    raw_model: nn.Module = swarm_m if is_swarm else mono_m
    raw_model = raw_model.to(device)
    seq_len = args.seq_len if args.seq_len > 0 else int(parity_report["default_seq_len"])

    pruning_tracker = RetirementPruningTracker(
        agent_name="Explorer",
        bid_threshold=args.prune_threshold,
        patience=args.prune_patience,
        min_evals_before_prune=args.prune_min_evals,
    )

    start_step = 0
    tokens_seen = 0
    best_val_ppl = float("inf")
    history: List[Dict[str, Any]] = []
    resume_stream_step = 0
    resume_epoch = 0

    optimizer = make_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay, device=device)

    # Seamless checkpoint resume (auto-handles post-prune SwarmLM checkpoints!)
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if is_swarm and ckpt.get("pruned_agents"):
            for dead_name in ckpt["pruned_agents"]:
                if dead_name in raw_model.agent_names:
                    prune_agent_with_optimizer(raw_model, optimizer, dead_name)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt and not args.reset_optimizer:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        best_val_ppl = float(ckpt.get("best_val_ppl", float("inf")))
        history = list(ckpt.get("history", []))
        resume_stream_step = int(ckpt.get("stream_step", 0))
        resume_epoch = int(ckpt.get("epoch", 0))
        if is_swarm and "pruning_tracker" in ckpt:
            pruning_tracker = RetirementPruningTracker.from_state_dict(ckpt["pruning_tracker"])
        if is_master:
            print(
                f"[{arch}] Resumed from {args.resume} at step={start_step}, "
                f"tokens={tokens_seen:,}, best_val_ppl={best_val_ppl:.3f}",
                flush=True,
            )

    # Optional torch.compile + DDP wrapping
    def wrap_model(m: nn.Module) -> nn.Module:
        wrapped = m
        if args.compile and device.type == "cuda":
            wrapped = torch.compile(wrapped)
        if world_size > 1:
            ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
            wrapped = DDP(wrapped, find_unused_parameters=False, **ddp_kwargs)
        return wrapped

    model = wrap_model(raw_model)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.amp == "fp16"))

    train_batcher = MemmapStreamBatcher(
        bin_path=args.data_dir / "train.bin",
        batch_size=args.micro_batch_size,
        seq_len=seq_len,
        dtype=args.bin_dtype,
        rank=rank,
        world_size=world_size,
    )
    val_batcher = MemmapStreamBatcher(
        bin_path=args.data_dir / "val.bin",
        batch_size=args.eval_batch_size,
        seq_len=seq_len,
        dtype=args.bin_dtype,
        rank=0,
        world_size=1,
    )

    tokens_per_opt_step = args.micro_batch_size * seq_len * args.grad_accum * world_size
    if is_master:
        print(
            f"\n{'=' * 76}\n"
            f"[v6.2 Cloud Trainer] arch={arch} | preset={args.preset} | params={count_parameters(raw_model):,} "
            f"(parity err={parity_report['rel_err_init'] * 100:.3f}%)\n"
            f"  device={device} | world_size={world_size} | amp={args.amp} | compile={args.compile} | ckpt={args.grad_checkpoint}\n"
            f"  seq_len={seq_len} | micro_bs={args.micro_batch_size} | grad_accum={args.grad_accum} "
            f"=> {tokens_per_opt_step:,} tok/step | max_steps={args.max_steps:,} "
            f"({args.max_steps * tokens_per_opt_step / 1e6:.1f}M target tokens)\n"
            f"{'=' * 76}",
            flush=True,
        )

    epoch = resume_epoch
    stream_step = resume_stream_step
    stream_rng = random.Random(args.seed + epoch * 31)
    batch_iter = train_batcher.iter_batches(random_offset=(epoch > 0), rng=stream_rng, start_step=stream_step)

    board: Optional[torch.Tensor] = None
    gist: Optional[torch.Tensor] = None
    pruned_agents: List[str] = [a for a in ["Explorer"] if is_swarm and a not in raw_model.agent_names]

    t_start = time.time()
    t_log = time.time()
    tokens_since_log = 0

    model.train()
    for step in range(start_step, args.max_steps):
        lr_now = cosine_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 3-Phase v6.2 Developmental Surprise Clock Curriculum
        frac = float(step) / float(max(args.max_steps, 1))
        if not is_swarm or args.no_surprise_clock:
            cur_clock_mode = "always_on"
            cur_soft_gate = False
        elif frac < args.warmup_clock_frac:
            cur_clock_mode = "warmup"
            cur_soft_gate = False
        elif frac < args.soft_gate_frac:
            cur_clock_mode = "surprise"
            cur_soft_gate = True
        else:
            cur_clock_mode = "surprise"
            cur_soft_gate = False

        optimizer.zero_grad(set_to_none=True)
        accum_nll = 0.0
        accum_loss = 0.0
        last_metrics: Dict[str, float] = {}

        for micro in range(args.grad_accum):
            try:
                x_cpu, y_cpu = next(batch_iter)
                stream_step += 1
            except StopIteration:
                epoch += 1
                stream_step = 0
                board = None
                gist = None
                stream_rng = random.Random(args.seed + epoch * 31)
                batch_iter = train_batcher.iter_batches(random_offset=True, rng=stream_rng, start_step=0)
                x_cpu, y_cpu = next(batch_iter)
                stream_step += 1

            x = x_cpu.to(device, non_blocking=True)
            y = y_cpu.to(device, non_blocking=True)

            is_last_micro = micro == args.grad_accum - 1
            sync_ctx = nullcontext() if (world_size == 1 or is_last_micro) else model.no_sync()

            with sync_ctx:
                with amp_context(device, args.amp):
                    if is_swarm:
                        warm_mask = None
                        if board is not None and args.stream_reset_prob > 0.0:
                            warm_mask = torch.rand(x.shape[0], device=device) >= args.stream_reset_prob
                        out = model(
                            x,
                            init_board_state=board,
                            prev_chunk_gist=gist,
                            warm_mask=warm_mask,
                            return_final_board=True,
                            clock_mode=cur_clock_mode,
                            use_soft_gate=cur_soft_gate,
                            collect_metrics=is_last_micro and ((step + 1) % args.log_every == 0),
                        )
                        loss, metrics = compute_swarmlm_loss(
                            model=model,
                            input_ids=x,
                            targets=y,
                            out=out,
                            init_board_state=board,
                            warm_mask=warm_mask,
                            cf_model=raw_model,
                            collect_metrics=is_last_micro and ((step + 1) % args.log_every == 0),
                        )
                        # Stateful TBPTT: detach O(1) board & gist across consecutive windows!
                        board = out.final_board.detach() if out.final_board is not None else None
                        gist = out.final_chunk_gist.detach() if out.final_chunk_gist is not None else None
                        if metrics:
                            last_metrics = metrics
                            accum_nll += metrics["nll"]
                    else:
                        logits = model(x)
                        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
                        if is_last_micro and ((step + 1) % args.log_every == 0):
                            accum_nll += float(loss.detach().item())

                    scaled_loss = loss / float(args.grad_accum)

                if scaler.is_enabled():
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                accum_loss += float(scaled_loss.detach().item())

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
            optimizer.step()

        step_num = step + 1
        tokens_seen += tokens_per_opt_step
        tokens_since_log += tokens_per_opt_step

        if is_master and (step_num % args.log_every == 0 or step_num == 1):
            dt = max(time.time() - t_log, 1e-3)
            tok_s = tokens_since_log / dt
            extra = ""
            if is_swarm and last_metrics:
                extra = (
                    f" | nll={last_metrics.get('nll', 0):.3f} jepa={last_metrics.get('jepa', 0):.3f} "
                    f"wake={last_metrics.get('wake_rate', 1.0)*100:.1f}% phase={cur_clock_mode}"
                    + ("(soft)" if cur_soft_gate else "")
                )
            print(
                f"[{arch}] step {step_num:6d}/{args.max_steps} | ep={epoch} | tok={tokens_seen/1e6:7.2f}M | "
                f"loss={accum_loss:.4f} | lr={lr_now:.2e} | {tok_s:,.0f} tok/s{extra}",
                flush=True,
            )
            t_log = time.time()
            tokens_since_log = 0

        # Periodic Validation + Retirement-Gated Pruning + Atomic Checkpointing
        is_eval_step = (step_num % args.eval_every == 0) or (step_num == args.max_steps)
        if is_eval_step:
            eval_res: Dict[str, Any] = {}
            should_prune_flag = torch.zeros(1, dtype=torch.int64, device=device)

            if is_master:
                eval_clock = "always_on" if (not is_swarm or args.no_surprise_clock or cur_clock_mode == "warmup") else "surprise"
                eval_res = evaluate_stream(
                    model=raw_model,
                    val_batcher=val_batcher,
                    device=device,
                    amp_mode=args.amp,
                    is_swarm=is_swarm,
                    max_eval_steps=args.max_eval_steps,
                    clock_mode=eval_clock,
                )
                rec = {
                    "step": step_num,
                    "epoch": epoch,
                    "tokens_seen": tokens_seen,
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "lr": lr_now,
                    "phase": cur_clock_mode,
                    **eval_res,
                }
                history.append(rec)
                print(
                    f"  >> [EVAL {arch} @ step {step_num}] val_ppl={eval_res['val_ppl']:.3f} | "
                    f"chunk0_ppl={eval_res.get('chunk0_ppl')} | cold_ppl={eval_res.get('cold_ppl')} | "
                    f"wake={eval_res.get('wake_rate')} | bids={eval_res.get('mean_bids')}",
                    flush=True,
                )

                # Strict retirement-gated developmental pruning check on master
                if is_swarm and args.enable_retirement_pruning and pruning_tracker.observe(eval_res.get("mean_bids"), raw_model):
                    should_prune_flag.fill_(1)

            # Synchronize pruning decision across all DDP ranks before structural surgery!
            if world_size > 1:
                dist.broadcast(should_prune_flag, src=0)

            if is_swarm and int(should_prune_flag.item()) == 1 and "Explorer" in raw_model.agent_names:
                freed = prune_agent_with_optimizer(raw_model, optimizer, "Explorer")
                pruning_tracker.pruned = True
                pruned_agents.append("Explorer")
                # Re-wrap DDP/compile cleanly after structural parameter removal
                model = wrap_model(raw_model)
                board = None
                gist = None
                if is_master:
                    print(
                        f"  >> [v6.2 RETIREMENT PRUNE] Explorer retired naturally "
                        f"(history={pruning_tracker.bid_history[-args.prune_patience:]}); "
                        f"physically freed {freed:,} params -> {count_parameters(raw_model):,} active!",
                        flush=True,
                    )

            # Atomic checkpoint saving (latest + best)
            if is_master and (step_num % args.save_every == 0 or step_num == args.max_steps or eval_res.get("val_ppl", float("inf")) < best_val_ppl):
                is_best = eval_res.get("val_ppl", float("inf")) < best_val_ppl
                if is_best:
                    best_val_ppl = float(eval_res["val_ppl"])
                payload = {
                    "arch": arch,
                    "preset": args.preset,
                    "step": step_num,
                    "epoch": epoch,
                    "stream_step": stream_step,
                    "tokens_seen": tokens_seen,
                    "best_val_ppl": best_val_ppl,
                    "model_config": asdict(raw_model.config),
                    "agent_names": list(raw_model.agent_names) if is_swarm else [],
                    "pruned_agents": list(pruned_agents),
                    "pruning_tracker": pruning_tracker.state_dict() if is_swarm else None,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                }
                atomic_save_checkpoint(run_dir / "latest.pt", payload)
                if is_best:
                    atomic_save_checkpoint(run_dir / "best.pt", payload)

    summary = {
        "arch": arch,
        "preset": args.preset,
        "final_params": count_parameters(raw_model),
        "parity_report": parity_report,
        "steps": args.max_steps,
        "tokens_seen": tokens_seen,
        "best_val_ppl": best_val_ppl,
        "pruned_agents": pruned_agents,
        "pruning_tracker": pruning_tracker.state_dict() if is_swarm else None,
        "elapsed_sec": round(time.time() - t_start, 2),
        "history": history,
    }
    if is_master:
        (run_dir / "train_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SwarmLM v6.2 Cloud Scaling Trainer (DDP + bf16 + Stateful TBPTT)")
    p.add_argument("--arch", choices=["swarm", "mono", "both"], default="swarm")
    p.add_argument("--preset", choices=["smoke_2m", "route_c_35m", "route_b_125m"], default="route_c_35m")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bin-dtype", choices=["uint16", "uint32"], default="uint16")
    p.add_argument("--seq-len", type=int, default=0, help="Override preset default seq_len (0=use preset)")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--warmup-steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--no-surprise-clock", action="store_true")
    p.add_argument("--no-multitimescale", action="store_true")
    p.add_argument("--warmup-clock-frac", type=float, default=0.25)
    p.add_argument("--soft-gate-frac", type=float, default=0.35)
    p.add_argument("--stream-reset-prob", type=float, default=0.08)
    p.add_argument("--enable-retirement-pruning", action="store_true", default=True)
    p.add_argument("--no-retirement-pruning", dest="enable_retirement_pruning", action="store_false")
    p.add_argument("--prune-threshold", type=float, default=0.05)
    p.add_argument("--prune-patience", type=int, default=2)
    p.add_argument("--prune-min-evals", type=int, default=2)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--max-eval-steps", type=int, default=80)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--reset-optimizer", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    rank, world_size, local_rank, device = setup_distributed()
    try:
        archs = ["swarm", "mono"] if args.arch == "both" else [args.arch]
        reports = {}
        for a in archs:
            reports[a] = train_one_arch(a, args, rank, world_size, local_rank, device)
        if rank == 0 and len(archs) == 2:
            (args.out_dir / "combined_summary.json").write_text(
                json.dumps(reports, indent=2), encoding="utf-8"
            )
    finally:
        cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
