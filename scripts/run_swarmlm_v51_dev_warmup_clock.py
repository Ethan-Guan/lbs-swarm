"""
SwarmLM v5.1 Developmental-Warmup Surprise Clock + Zero-Sync B=1 Streaming Benchmark (Apple M6 MPS).

Fixes the two root causes diagnosed in v5.0:
  1) Premature Epoch-1 STE Starvation -> Developmental Clock Warmup:
       - Epochs 1-3: 100% synchronous full-clock bootstrap (calibrating JEPA & surprise EMA buffers;
         Formalizer/Memory/Critic differentiate cleanly while Explorer bootstraps and retires).
       - Epoch 4: Smooth differentiable Soft Surprise Gate (zero discontinuous gradient shock).
       - Epoch 5: Hard STE alignment to exact inference semantics (target_wake_rate=0.45).
  2) MPS B=48 .nonzero() Host-Sync Overhead -> Real B=1 Zero-Sync Streaming Latency/Throughput Benchmark
     comparing Synchronous v4.1 vs SparseWake v5.1 vs Combined v4.3+v5.1 (Zero-Shot Pruned Explorer + SparseWake).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import SwarmLM, SwarmLMConfig, compute_swarmlm_loss
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_v50_surprise_clock import (
    _sync_device,
    calibrate_inverted_threshold,
    evaluate_v50,
    inspect_surprise_text_traces,
)
from run_swarmlm_wikitext2 import TokenChunkDataset, load_or_build_wikitext2


@torch.no_grad()
def measure_b1_streaming_speed(
    model: SwarmLM,
    test_ds: TokenChunkDataset,
    device: torch.device,
    num_seqs: int = 120,
    clock_mode: str = "surprise",
    wake_threshold: float = 0.50,
) -> Dict[str, float]:
    """Measure real single-sequence (B=1) zero-sync streaming latency & throughput on Apple M6 MPS."""
    model.eval()
    seqs = [test_ds[i][0].unsqueeze(0).to(device) for i in range(min(num_seqs, len(test_ds)))]

    # Warm up MPS kernels
    for s in seqs[:8]:
        if model.surprise_clock is not None:
            _ = model(s, clock_mode=clock_mode, wake_threshold=wake_threshold)
        else:
            _ = model(s)
    _sync_device(device)

    t0 = time.perf_counter()
    tot_toks = 0
    wake_acc = 0.0
    for s in seqs:
        if model.surprise_clock is not None:
            out = model(s, clock_mode=clock_mode, wake_threshold=wake_threshold)
            wake_acc += out.wake_rate or 0.0
        else:
            _ = model(s)
            wake_acc += 1.0
        tot_toks += int(s.numel())
    _sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "num_seqs": len(seqs),
        "ms_per_seq": round((elapsed / len(seqs)) * 1000.0, 2),
        "tok_s": round(tot_toks / elapsed, 1),
        "wake_rate": round(wake_acc / len(seqs), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out", default="results/swarmlm_v51_dev_warmup_mps.json")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=4096)
    vocab_size = int(data["vocab_size"])
    tokenizer = Tokenizer.from_file(str(root / "cache" / "wikitext2_bpe4096_tokenizer.json"))

    train_ds = TokenChunkDataset(data["train_ids"], seq_len=256)
    val_ds = TokenChunkDataset(data["val_ids"], seq_len=256)
    test_ds = TokenChunkDataset(data["test_ids"], seq_len=256)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    base_kwargs = dict(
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
    )

    print(
        f"\n=== SwarmLM v5.1 Developmental-Warmup Surprise Clock on WikiText-2 "
        f"(device={device}, epochs={args.epochs}, batch={args.batch_size}) ===",
        flush=True,
    )

    # Measure synchronous v4.1 B=1 baseline latency/throughput in the same MPS session
    sync_ref = SwarmLM(SwarmLMConfig(**base_kwargs)).to(device).eval()
    b1_sync = measure_b1_streaming_speed(sync_ref, test_ds, device, num_seqs=120)
    print(
        f"Reference Synchronous v4.1 (B=1 streaming): {b1_sync['ms_per_seq']:.2f} ms/seq | "
        f"{b1_sync['tok_s']:.1f} tok/s (100% wake)",
        flush=True,
    )
    del sync_ref

    torch.manual_seed(42)
    cfg = SwarmLMConfig(
        **base_kwargs,
        use_surprise_clock=True,
        allow_deep_burst=False,
        target_wake_rate=0.45,
        lambda_wake=0.35,
    )
    model = SwarmLM(cfg).to(device)
    n_params = count_parameters(model)
    print(f"\n>>> Training SwarmLM_v5.1_DevWarmup ({n_params:,} params)...", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=0.05, betas=(0.9, 0.95))
    total_steps = max(len(train_loader) * args.epochs, 1)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=0.08)

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        if ep <= 3:
            ep_mode = "warmup"
            ep_soft = False
        elif ep == 4:
            ep_mode = "surprise"
            ep_soft = True
        else:
            ep_mode = "surprise"
            ep_soft = False

        ep_nll = 0.0
        ep_jepa = 0.0
        ep_wake = 0.0
        n_b = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x, clock_mode=ep_mode, use_soft_gate=ep_soft)
            loss, m = compute_swarmlm_loss(model, x, y, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_nll += m["nll"]
            ep_jepa += m["jepa"]
            ep_wake += m.get("wake_rate", 1.0)
            n_b += 1

        val_eval_mode = "always_on" if ep <= 3 else "surprise"
        val_m = evaluate_v50(model, val_loader, int(data["val_bytes"]), len(data["val_ids"]), device, clock_mode=val_eval_mode)
        row = {
            "epoch": ep,
            "phase": f"{ep_mode}{'_soft' if ep_soft else ''}",
            "train_nll": round(ep_nll / max(n_b, 1), 4),
            "train_jepa": round(ep_jepa / max(n_b, 1), 4),
            "train_wake_rate": round(ep_wake / max(n_b, 1), 4),
            "val_ppl": val_m["ppl"],
            "val_bpb": val_m["bpb"],
            "val_wake_rate": val_m["wake_rate"],
        }
        history.append(row)
        print(
            f"  [v5.1 Ep {ep}/{args.epochs} ({row['phase']})] train_nll={row['train_nll']:.4f} "
            f"jepa={row['train_jepa']:.4f} | val_ppl={row['val_ppl']:.2f} | wake={row['val_wake_rate']*100:.1f}%",
            flush=True,
        )

    train_sec = round(time.perf_counter() - t0, 1)
    ckpt_path = root / "checkpoints" / "swarmlm_v51_dev_warmup.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg.__dict__, "state_dict": model.cpu().state_dict()}, ckpt_path)
    model.to(device)

    # 1) Test Metrics & Pareto Curve
    test_default = evaluate_v50(
        model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device, clock_mode="surprise"
    )
    print(
        f"\n  [v5.1] TEST PPL={test_default['ppl']:.2f} | BPB={test_default['bpb']:.4f} | "
        f"Early={test_default['early_ppl']:.2f}->Late={test_default['late_ppl']:.2f} | "
        f"wake={test_default['wake_rate']*100:.1f}% | bids={test_default.get('mean_bid_weights')}",
        flush=True,
    )

    pareto_curve = []
    for thr in [0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0]:
        pm = evaluate_v50(
            model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device,
            clock_mode="surprise", wake_threshold=thr,
        )
        pm["threshold"] = thr
        pareto_curve.append(pm)
    print(
        "  Pareto Sweep: "
        + " | ".join(f"thr={p['threshold']:.2f}->wake={p['wake_rate']*100:.1f}%,PPL={p['ppl']:.2f}" for p in pareto_curve),
        flush=True,
    )

    # 2) Causal Controls at Matched Wake Rate
    nat_wake = test_default["wake_rate"]
    rp_match = max(0.0, min(1.0, (15.0 * nat_wake - 1.0) / 14.0))
    rand_ppls = []
    for seed in [101, 202, 303]:
        torch.manual_seed(seed)
        rm = evaluate_v50(
            model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device,
            clock_mode="random", random_wake_prob=rp_match,
        )
        rand_ppls.append(rm["ppl"])
    inv_thr = calibrate_inverted_threshold(model, val_loader, target_wake_rate=nat_wake, device=device)
    inv_m = evaluate_v50(
        model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device,
        clock_mode="inverted", wake_threshold=inv_thr,
    )
    always_on_m = evaluate_v50(
        model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device, clock_mode="always_on"
    )
    always_off_m = evaluate_v50(
        model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device, clock_mode="always_off"
    )
    causal_controls = {
        "surprise_default": {"ppl": test_default["ppl"], "wake_rate": nat_wake},
        "random_matched_3seed_mean": {"ppl": round(sum(rand_ppls) / len(rand_ppls), 2), "ppl_seeds": rand_ppls},
        "inverted_surprise_matched": {"calibrated_thr": inv_thr, "ppl": inv_m["ppl"], "wake_rate": inv_m["wake_rate"]},
        "always_on": {"ppl": always_on_m["ppl"], "wake_rate": always_on_m["wake_rate"]},
        "always_off": {"ppl": always_off_m["ppl"], "wake_rate": always_off_m["wake_rate"]},
    }
    print(
        f"  Causal Controls: Surprise={test_default['ppl']:.2f} (wake={nat_wake*100:.1f}%) | "
        f"Random={causal_controls['random_matched_3seed_mean']['ppl']:.2f} | "
        f"Inverted={inv_m['ppl']:.2f} (wake={inv_m['wake_rate']*100:.1f}%) | "
        f"AlwaysOn={always_on_m['ppl']:.2f} | AlwaysOff={always_off_m['ppl']:.2f}",
        flush=True,
    )

    # 3) LOO per specialist
    loo_drop: Dict[str, float] = {}
    for idx, aname in enumerate(model.agent_names):
        total_nll = 0.0
        total_c = 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x, mask_agent_id=idx, clock_mode="surprise").logits
                nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
                total_nll += float(nll.item())
                total_c += int(y.numel())
        masked_ppl = math.exp(min(total_nll / max(total_c, 1), 20.0))
        loo_drop[aname] = round(masked_ppl - test_default["ppl"], 2)
    print(f"  LOO PPL Increase (+=essential): {loo_drop}", flush=True)

    # 4) Real B=1 Zero-Sync Streaming Speed Benchmarks!
    b1_v51_default = measure_b1_streaming_speed(model, test_ds, device, num_seqs=120, clock_mode="surprise", wake_threshold=0.50)
    b1_v51_sparse = measure_b1_streaming_speed(model, test_ds, device, num_seqs=120, clock_mode="surprise", wake_threshold=0.70)
    b1_v51_off = measure_b1_streaming_speed(model, test_ds, device, num_seqs=120, clock_mode="always_off", wake_threshold=1.0)
    b1_v51_default["speedup_vs_sync_pct"] = round(((b1_v51_default["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)
    b1_v51_sparse["speedup_vs_sync_pct"] = round(((b1_v51_sparse["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)
    b1_v51_off["speedup_vs_sync_pct"] = round(((b1_v51_off["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)

    print(
        f"  B=1 Streaming Speed: Sync v4.1={b1_sync['tok_s']:.0f} tok/s ({b1_sync['ms_per_seq']:.2f}ms) | "
        f"v5.1 Default(wake={b1_v51_default['wake_rate']*100:.0f}%)={b1_v51_default['tok_s']:.0f} tok/s ({b1_v51_default['speedup_vs_sync_pct']:+.1f}%) | "
        f"v5.1 Sparse(wake={b1_v51_sparse['wake_rate']*100:.0f}%)={b1_v51_sparse['tok_s']:.0f} tok/s ({b1_v51_sparse['speedup_vs_sync_pct']:+.1f}%) | "
        f"Sys1-Only={b1_v51_off['tok_s']:.0f} tok/s ({b1_v51_off['speedup_vs_sync_pct']:+.1f}%)",
        flush=True,
    )

    # 5) Real WikiText-2 Surprise-Wake Text Traces
    text_traces = inspect_surprise_text_traces(
        model, data["test_ids"], tokenizer, device, seq_len=256, chunk_size=16, num_samples=2
    )

    # 6) v4.3 + v5.1 Synergy: Zero-Shot Explorer Pruning on top of SparseWake!
    pruning_synergy = None
    exp_bid = (test_default.get("mean_bid_weights") or {}).get("Explorer", 1.0)
    if exp_bid < 0.06:
        freed = model.prune_agent("Explorer")
        pruned_m = evaluate_v50(
            model, test_loader, int(data["test_bytes"]), len(data["test_ids"]), device, clock_mode="surprise"
        )
        b1_pruned = measure_b1_streaming_speed(model, test_ds, device, num_seqs=120, clock_mode="surprise", wake_threshold=0.50)
        b1_pruned_sparse = measure_b1_streaming_speed(model, test_ds, device, num_seqs=120, clock_mode="surprise", wake_threshold=0.70)
        b1_pruned["speedup_vs_sync_pct"] = round(((b1_pruned["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)
        b1_pruned_sparse["speedup_vs_sync_pct"] = round(((b1_pruned_sparse["tok_s"] / b1_sync["tok_s"]) - 1.0) * 100.0, 2)
        pruning_synergy = {
            "explorer_bid_before_prune": exp_bid,
            "freed_params": freed,
            "params_after_prune": count_parameters(model),
            "test_ppl_after_zero_shot_prune": pruned_m["ppl"],
            "test_bpb_after_zero_shot_prune": pruned_m["bpb"],
            "delta_ppl_zero_shot": round(pruned_m["ppl"] - test_default["ppl"], 2),
            "b1_streaming_default": b1_pruned,
            "b1_streaming_sparse_thr070": b1_pruned_sparse,
        }
        print(
            f"  v4.3+v5.1 Synergy (Zero-Shot Prune Explorer): {pruning_synergy['params_after_prune']:,} params | "
            f"PPL={pruned_m['ppl']:.2f} (Δ={pruning_synergy['delta_ppl_zero_shot']:+.2f}) | "
            f"B=1 Default={b1_pruned['tok_s']:.0f} tok/s ({b1_pruned['speedup_vs_sync_pct']:+.1f}%) | "
            f"B=1 Sparse={b1_pruned_sparse['tok_s']:.0f} tok/s ({b1_pruned_sparse['speedup_vs_sync_pct']:+.1f}%)",
            flush=True,
        )

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "task": "wikitext2_lm_v51_dev_warmup_surprise_clock",
            "curriculum": "Ep1-3 warmup (100% sync + EMA cal) -> Ep4 soft surprise gate -> Ep5 hard STE",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "reference_v41_single_jepa_ppl": 87.19,
            "reference_monogpt_same_param_ppl": 91.15,
        },
        "num_params": n_params,
        "train_seconds": train_sec,
        "history": history,
        "test_default": test_default,
        "clock_diagnostics": model.surprise_clock.diagnostic_summary() if model.surprise_clock is not None else {},
        "pareto_curve": pareto_curve,
        "causal_controls": causal_controls,
        "loo_ppl_increase": loo_drop,
        "b1_streaming_benchmarks": {
            "sync_v41_ref": b1_sync,
            "v51_default_thr050": b1_v51_default,
            "v51_sparse_thr070": b1_v51_sparse,
            "v51_sys1_only_thr100": b1_v51_off,
        },
        "pruning_synergy": pruning_synergy,
        "text_traces": text_traces,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n=== SwarmLM v5.1 Benchmark Complete! Saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
