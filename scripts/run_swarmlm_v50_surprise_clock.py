"""
SwarmLM v5.0 Benchmark on Official WikiText-2 (Apple M6 MPS):
Surprise-Triggered Asynchronous Slow Clock (Free-Energy / JEPA Predictive Interrupt).

Compares two v5.0 asynchronous architectures (strictly apples-to-apples with v4.1 87.19 PPL & MonoGPT 91.15 PPL):
  1) SwarmLM_v5.0_SparseWake (T in {0, 1}, target_wake_rate=0.45):
     - Sleeps (0 steps) on predictable chunks, wakes (1 step) on high JEPA surprise / topic drift.
     - Audits: Test PPL/BPB, true Gather-Scatter throughput (tok/s) vs synchronous v4.1,
       Test-Time Pareto Elasticity Curve (threshold 0.0 -> 1.0), Matched-Budget Causal Controls
       (Surprise vs Random vs Inverted vs Always-Off vs Always-On), v4.3+v5.0 Zero-Shot Explorer
       Pruning synergy, and human-readable WikiText-2 chunk surprise trace.
  2) SwarmLM_v5.0_AsyncBurst (3-speed T in {0, 1, 2}, target_wake_rate=0.65):
     - Sleeps (0) on easy chunks, Wakes (1) on moderate shifts, Deep-Bursts (2) on extreme surprises,
       using strictly less total Swarm compute than synchronous T=1 v4.1.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import SwarmLM, SwarmLMConfig, compute_swarmlm_loss
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_wikitext2 import TokenChunkDataset, load_or_build_wikitext2


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate_v50(
    model: SwarmLM,
    loader: DataLoader,
    total_bytes: int,
    total_toks: int,
    device: torch.device,
    clock_mode: str = "surprise",
    wake_threshold: Optional[float] = None,
    deep_threshold: Optional[float] = None,
    random_wake_prob: Optional[float] = None,
    measure_throughput: bool = False,
) -> Dict[str, Any]:
    """Evaluate SwarmLM v5.0 with optional causal clock mode, threshold override, and real MPS throughput."""
    model.eval()
    total_nll = 0.0
    total_count = 0
    early_nll = 0.0
    early_count = 0
    late_nll = 0.0
    late_count = 0

    wake_sum = 0.0
    deep_sum = 0.0
    steps_sum = 0.0
    num_batches = 0
    bid_acc: Dict[str, float] = {}

    if measure_throughput:
        # Warm up MPS kernels on 2 batches before timing
        for i, (x_w, _) in enumerate(loader):
            if i >= 2:
                break
            _ = model(
                x_w.to(device),
                clock_mode=clock_mode,
                wake_threshold=wake_threshold,
                deep_threshold=deep_threshold,
                random_wake_prob=random_wake_prob,
            )
        _sync_device(device)
        t0 = time.perf_counter()
    else:
        t0 = 0.0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        out = model(
            x,
            clock_mode=clock_mode,
            wake_threshold=wake_threshold,
            deep_threshold=deep_threshold,
            random_wake_prob=random_wake_prob,
        )
        logits = out.logits
        bsz, seq_len, vocab = logits.shape
        per_tok = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), reduction="none").view(bsz, seq_len)

        total_nll += float(per_tok.sum().item())
        total_count += bsz * seq_len
        half = seq_len // 2
        early_nll += float(per_tok[:, :half].sum().item())
        early_count += bsz * half
        late_nll += float(per_tok[:, half:].sum().item())
        late_count += bsz * (seq_len - half)

        if out.wake_rate is not None:
            wake_sum += out.wake_rate
            deep_sum += out.deep_burst_rate or 0.0
            steps_sum += out.avg_swarm_steps or 0.0
        if out.mean_bid_weights:
            for k, v in out.mean_bid_weights.items():
                bid_acc[k] = bid_acc.get(k, 0.0) + v
        num_batches += 1

    tok_per_sec = None
    if measure_throughput:
        _sync_device(device)
        elapsed = max(time.perf_counter() - t0, 1e-6)
        tok_per_sec = round(total_count / elapsed, 1)

    mean_nll = total_nll / max(total_count, 1)
    early_mean = early_nll / max(early_count, 1)
    late_mean = late_nll / max(late_count, 1)
    bpb = (mean_nll * (total_toks / max(total_bytes, 1))) / math.log(2.0)

    res: Dict[str, Any] = {
        "nll": round(mean_nll, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 2),
        "bpb": round(bpb, 4),
        "early_ppl": round(math.exp(min(early_mean, 20.0)), 2),
        "late_ppl": round(math.exp(min(late_mean, 20.0)), 2),
        "wake_rate": round(wake_sum / max(num_batches, 1), 4),
        "deep_burst_rate": round(deep_sum / max(num_batches, 1), 4),
        "avg_swarm_steps": round(steps_sum / max(num_batches, 1), 4),
    }
    if tok_per_sec is not None:
        res["throughput_tok_s"] = tok_per_sec
    if bid_acc:
        res["mean_bid_weights"] = {k: round(v / max(num_batches, 1), 4) for k, v in bid_acc.items()}
    return res


@torch.no_grad()
def calibrate_inverted_threshold(
    model: SwarmLM,
    val_loader: DataLoader,
    target_wake_rate: float,
    device: torch.device,
) -> float:
    """Binary search inverted threshold so inverted clock matches exact target wake rate within <0.02."""
    model.eval()
    sample_batches = []
    for i, (x, _) in enumerate(val_loader):
        sample_batches.append(x.to(device))
        if i >= 6:
            break
    lo, hi = 0.0, 1.0
    best_thr = 0.5
    best_err = 999.0
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        rates = []
        for xb in sample_batches:
            out = model(xb, clock_mode="inverted", wake_threshold=mid)
            rates.append(out.wake_rate or 0.0)
        mean_r = sum(rates) / max(len(rates), 1)
        err = abs(mean_r - target_wake_rate)
        if err < best_err:
            best_err = err
            best_thr = mid
        # Higher threshold => lower wake rate
        if mean_r > target_wake_rate:
            lo = mid
        else:
            hi = mid
    return round(best_thr, 4)


@torch.no_grad()
def measure_v41_sync_throughput(
    cfg_base: SwarmLMConfig,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Measure synchronous v4.1 (100% always-on, no surprise clock) throughput in the exact same MPS session."""
    sync_cfg = SwarmLMConfig(
        **{
            **cfg_base.__dict__,
            "use_surprise_clock": False,
            "allow_deep_burst": False,
        }
    )
    m = SwarmLM(sync_cfg).to(device).eval()
    for i, (x_w, _) in enumerate(loader):
        if i >= 2:
            break
        _ = m(x_w.to(device))
    _sync_device(device)
    t0 = time.perf_counter()
    total_toks = 0
    for x, _ in loader:
        x = x.to(device)
        _ = m(x)
        total_toks += int(x.numel())
    _sync_device(device)
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return round(total_toks / elapsed, 1)


@torch.no_grad()
def inspect_surprise_text_traces(
    model: SwarmLM,
    test_ids: torch.Tensor,
    tokenizer: Tokenizer,
    device: torch.device,
    seq_len: int = 256,
    chunk_size: int = 16,
    num_samples: int = 2,
) -> List[Dict[str, Any]]:
    """Run return_clock_trace=True on real WikiText-2 passages and pair with decoded chunk text."""
    model.eval()
    traces_out: List[Dict[str, Any]] = []
    offsets = [0, 2048]
    for s_idx, off in enumerate(offsets[:num_samples]):
        if off + seq_len > test_ids.numel():
            break
        seq = test_ids[off : off + seq_len].unsqueeze(0).to(device)
        out = model(seq, clock_mode="surprise", return_clock_trace=True)
        chunks_info = []
        if out.chunk_clock_trace is not None:
            for tr in out.chunk_clock_trace:
                c_start = tr.chunk_idx * chunk_size
                c_end = min(seq_len, (tr.chunk_idx + 1) * chunk_size)
                tok_slice = seq[0, c_start:c_end].detach().cpu().tolist()
                text_snip = tokenizer.decode(tok_slice).replace("\n", " ").strip()
                chunks_info.append(
                    {
                        "chunk_idx": tr.chunk_idx,
                        "text": text_snip[:90],
                        "jepa_surprise": tr.jepa_surprise,
                        "topic_drift": tr.topic_drift,
                        "wake_prob": tr.wake_prob,
                        "deep_prob": tr.deep_prob,
                        "steps_taken": int(round(tr.steps_taken)),
                    }
                )
        traces_out.append(
            {
                "sample_id": s_idx,
                "offset": off,
                "wake_rate": round(out.wake_rate or 0.0, 4),
                "deep_burst_rate": round(out.deep_burst_rate or 0.0, 4),
                "avg_swarm_steps": round(out.avg_swarm_steps or 0.0, 4),
                "chunks": chunks_info,
            }
        )
    return traces_out


def train_v50_model(
    name: str,
    model: SwarmLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_bytes: int,
    val_toks: int,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1.0e-3,
) -> Tuple[List[Dict[str, Any]], float]:
    """Train SwarmLM v5.0 with warmup + cosine schedule identical to v4.1."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=0.10)

    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        ep_nll = 0.0
        ep_jepa = 0.0
        ep_wake = 0.0
        ep_steps = 0.0
        ep_deep = 0.0
        n_b = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss, m = compute_swarmlm_loss(model, x, y, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_nll += m["nll"]
            ep_jepa += m["jepa"]
            ep_wake += m.get("wake_rate", 0.0)
            ep_deep += m.get("deep_rate", 0.0)
            ep_steps += m.get("avg_steps", 0.0)
            n_b += 1

        val_m = evaluate_v50(model, val_loader, val_bytes, val_toks, device)
        row = {
            "epoch": ep,
            "train_nll": round(ep_nll / max(n_b, 1), 4),
            "train_jepa": round(ep_jepa / max(n_b, 1), 4),
            "train_wake_rate": round(ep_wake / max(n_b, 1), 4),
            "train_deep_rate": round(ep_deep / max(n_b, 1), 4),
            "train_avg_steps": round(ep_steps / max(n_b, 1), 4),
            "val_ppl": val_m["ppl"],
            "val_bpb": val_m["bpb"],
            "val_wake_rate": val_m["wake_rate"],
            "val_deep_rate": val_m["deep_burst_rate"],
            "val_avg_steps": val_m["avg_swarm_steps"],
        }
        history.append(row)
        print(
            f"  [{name}] Ep {ep}/{epochs} | train_nll={row['train_nll']:.4f} jepa={row['train_jepa']:.4f} | "
            f"val_ppl={row['val_ppl']:.2f} | wake={row['val_wake_rate']*100:.1f}% "
            f"deep={row['val_deep_rate']*100:.1f}% avg_T={row['val_avg_steps']:.2f}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    return history, elapsed


def run_full_audit(
    name: str,
    model: SwarmLM,
    val_loader: DataLoader,
    test_loader: DataLoader,
    val_bytes: int,
    val_toks: int,
    test_bytes: int,
    test_toks: int,
    test_ids: torch.Tensor,
    tokenizer: Tokenizer,
    device: torch.device,
    sync_tok_s: float,
    run_pareto: bool = True,
    run_pruning_synergy: bool = True,
) -> Dict[str, Any]:
    """Run comprehensive v5.0 audits: test metrics, throughput, Pareto curve, causal controls, LOO, pruning, trace."""
    test_default = evaluate_v50(
        model, test_loader, test_bytes, test_toks, device, clock_mode="surprise", measure_throughput=True
    )
    speedup_pct = round(((test_default["throughput_tok_s"] / max(sync_tok_s, 1e-6)) - 1.0) * 100.0, 2)
    test_default["speedup_vs_sync_pct"] = speedup_pct
    print(
        f"  [{name}] TEST PPL={test_default['ppl']:.2f} | BPB={test_default['bpb']:.4f} | "
        f"Early={test_default['early_ppl']:.2f}->Late={test_default['late_ppl']:.2f} | "
        f"wake={test_default['wake_rate']*100:.1f}% deep={test_default['deep_burst_rate']*100:.1f}% "
        f"avg_T={test_default['avg_swarm_steps']:.2f} | {test_default['throughput_tok_s']:.0f} tok/s "
        f"({speedup_pct:+.1f}% vs sync v4.1)",
        flush=True,
    )

    # 1) Test-Time Pareto Compute-Elasticity Curve (zero retraining!)
    pareto_curve: List[Dict[str, Any]] = []
    if run_pareto:
        for thr in [0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0]:
            pm = evaluate_v50(
                model,
                test_loader,
                test_bytes,
                test_toks,
                device,
                clock_mode="surprise",
                wake_threshold=thr,
                measure_throughput=True,
            )
            pm["threshold"] = thr
            pm["speedup_vs_sync_pct"] = round(((pm["throughput_tok_s"] / max(sync_tok_s, 1e-6)) - 1.0) * 100.0, 2)
            pareto_curve.append(pm)
        print(
            "  Pareto Sweep: "
            + " | ".join(
                f"thr={p['threshold']:.2f}->T={p['avg_swarm_steps']:.2f},PPL={p['ppl']:.2f},{p['throughput_tok_s']:.0f}tok/s"
                for p in pareto_curve
            ),
            flush=True,
        )

    # 2) Causal Control Ablation at Matched Wake Rate
    nat_wake = test_default["wake_rate"]
    # Random wake probability for non-bootstrap chunks to match overall nat_wake:
    # nat_wake = (1 + 14 * rp) / 15  =>  rp = clamp((15 * nat_wake - 1) / 14, 0, 1)
    rp_match = max(0.0, min(1.0, (15.0 * nat_wake - 1.0) / 14.0))
    rand_ppls = []
    rand_wakes = []
    rand_steps = []
    for seed in [101, 202, 303]:
        torch.manual_seed(seed)
        rm = evaluate_v50(
            model,
            test_loader,
            test_bytes,
            test_toks,
            device,
            clock_mode="random",
            random_wake_prob=rp_match,
        )
        rand_ppls.append(rm["ppl"])
        rand_wakes.append(rm["wake_rate"])
        rand_steps.append(rm["avg_swarm_steps"])

    inv_thr = calibrate_inverted_threshold(model, val_loader, target_wake_rate=nat_wake, device=device)
    inv_m = evaluate_v50(
        model, test_loader, test_bytes, test_toks, device, clock_mode="inverted", wake_threshold=inv_thr
    )
    always_on_m = evaluate_v50(
        model, test_loader, test_bytes, test_toks, device, clock_mode="always_on", measure_throughput=True
    )
    always_off_m = evaluate_v50(
        model, test_loader, test_bytes, test_toks, device, clock_mode="always_off", measure_throughput=True
    )

    causal_controls = {
        "surprise_default": {
            "ppl": test_default["ppl"],
            "wake_rate": test_default["wake_rate"],
            "avg_swarm_steps": test_default["avg_swarm_steps"],
            "throughput_tok_s": test_default["throughput_tok_s"],
        },
        "random_matched_3seed_mean": {
            "ppl": round(sum(rand_ppls) / len(rand_ppls), 2),
            "ppl_seeds": rand_ppls,
            "wake_rate": round(sum(rand_wakes) / len(rand_wakes), 4),
            "avg_swarm_steps": round(sum(rand_steps) / len(rand_steps), 4),
        },
        "inverted_surprise_matched": {
            "calibrated_thr": inv_thr,
            "ppl": inv_m["ppl"],
            "wake_rate": inv_m["wake_rate"],
            "avg_swarm_steps": inv_m["avg_swarm_steps"],
        },
        "always_on": {
            "ppl": always_on_m["ppl"],
            "wake_rate": always_on_m["wake_rate"],
            "avg_swarm_steps": always_on_m["avg_swarm_steps"],
            "throughput_tok_s": always_on_m["throughput_tok_s"],
        },
        "always_off": {
            "ppl": always_off_m["ppl"],
            "wake_rate": always_off_m["wake_rate"],
            "avg_swarm_steps": always_off_m["avg_swarm_steps"],
            "throughput_tok_s": always_off_m["throughput_tok_s"],
        },
    }
    print(
        f"  Causal Controls: Surprise={causal_controls['surprise_default']['ppl']:.2f} "
        f"(wake={nat_wake*100:.1f}%) | Random={causal_controls['random_matched_3seed_mean']['ppl']:.2f} | "
        f"Inverted={inv_m['ppl']:.2f} (wake={inv_m['wake_rate']*100:.1f}%) | "
        f"AlwaysOn={always_on_m['ppl']:.2f} | AlwaysOff={always_off_m['ppl']:.2f}",
        flush=True,
    )

    # 3) Counterfactual LOO per specialist under sparse clock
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

    # 4) Surprise-Wake Real WikiText-2 Text Trace
    text_traces = inspect_surprise_text_traces(
        model, test_ids, tokenizer, device, seq_len=256, chunk_size=model.config.chunk_size, num_samples=2
    )

    # 5) Optional v4.3 + v5.0 Synergy: Zero-Shot Developmental Scaffold Pruning of Explorer!
    pruning_synergy = None
    if run_pruning_synergy and "Explorer" in model.agent_names:
        exp_bid = (test_default.get("mean_bid_weights") or {}).get("Explorer", 1.0)
        if exp_bid < 0.06:
            freed = model.prune_agent("Explorer")
            pruned_m = evaluate_v50(
                model, test_loader, test_bytes, test_toks, device, clock_mode="surprise", measure_throughput=True
            )
            pruned_speedup = round(((pruned_m["throughput_tok_s"] / max(sync_tok_s, 1e-6)) - 1.0) * 100.0, 2)
            pruning_synergy = {
                "explorer_bid_before_prune": exp_bid,
                "freed_params": freed,
                "params_after_prune": count_parameters(model),
                "test_ppl_after_zero_shot_prune": pruned_m["ppl"],
                "delta_ppl_zero_shot": round(pruned_m["ppl"] - test_default["ppl"], 2),
                "throughput_tok_s_after_prune": pruned_m["throughput_tok_s"],
                "combined_speedup_vs_sync_pct": pruned_speedup,
            }
            print(
                f"  v4.3+v5.0 Synergy (Zero-Shot Prune Explorer): freed={freed:,} -> {pruning_synergy['params_after_prune']:,} params | "
                f"PPL={pruned_m['ppl']:.2f} (Δ={pruning_synergy['delta_ppl_zero_shot']:+.2f}) | "
                f"{pruned_m['throughput_tok_s']:.0f} tok/s ({pruned_speedup:+.1f}% vs sync v4.1!)",
                flush=True,
            )

    return {
        "test_default": test_default,
        "clock_diagnostics": model.surprise_clock.diagnostic_summary() if model.surprise_clock is not None else {},
        "pareto_curve": pareto_curve,
        "causal_controls": causal_controls,
        "loo_ppl_increase": loo_drop,
        "pruning_synergy": pruning_synergy,
        "text_traces": text_traces,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--only", choices=["both", "sparse", "burst"], default="both")
    parser.add_argument("--out", default="results/swarmlm_v50_surprise_clock_mps.json")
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
        f"\n=== SwarmLM v5.0 Surprise-Triggered Asynchronous Slow Clock on WikiText-2 "
        f"(device={device}, epochs={args.epochs}, batch={args.batch_size}) ===",
        flush=True,
    )
    sync_tok_s = measure_v41_sync_throughput(SwarmLMConfig(**base_kwargs), test_loader, device)
    print(f"Reference Synchronous SwarmLM v4.1 (100% always-on T=1) Throughput: {sync_tok_s:.1f} tok/s", flush=True)

    payload: Dict[str, Any] = {
        "config": {
            "task": "wikitext2_lm_v50_surprise_clock",
            "vocab_size": vocab_size,
            "seq_len": 256,
            "chunk_size": 16,
            "d_model": 192,
            "d_swarm": 128,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "reference_sync_v41_tok_s": sync_tok_s,
            "reference_v41_single_jepa_ppl": 87.19,
            "reference_monogpt_same_param_ppl": 91.15,
        },
        "models": [],
    }

    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs = []
    if args.only in ("both", "sparse"):
        runs.append(
            (
                "SwarmLM_v5.0_SparseWake",
                SwarmLMConfig(
                    **base_kwargs,
                    use_surprise_clock=True,
                    allow_deep_burst=False,
                    target_wake_rate=0.45,
                    lambda_wake=0.35,
                ),
                True,
                root / "checkpoints" / "swarmlm_v50_sparse_wake.pt",
            )
        )
    if args.only in ("both", "burst"):
        runs.append(
            (
                "SwarmLM_v5.0_AsyncBurst",
                SwarmLMConfig(
                    **base_kwargs,
                    use_surprise_clock=True,
                    allow_deep_burst=True,
                    target_wake_rate=0.65,
                    lambda_wake=0.35,
                ),
                False,
                root / "checkpoints" / "swarmlm_v50_async_burst.pt",
            )
        )

    for name, cfg, run_pareto, ckpt_path in runs:
        torch.manual_seed(42)
        model = SwarmLM(cfg)
        n_params = count_parameters(model)
        print(f"\n>>> Training {name} ({n_params:,} params, target_wake_rate={cfg.target_wake_rate})...", flush=True)
        history, train_sec = train_v50_model(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            device=device,
            epochs=args.epochs,
            lr=1.0e-3,
        )
        # Save checkpoint before optional in-place pruning synergy test
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.__dict__, "state_dict": model.cpu().state_dict()}, ckpt_path)
        model.to(device)

        audit = run_full_audit(
            name=name,
            model=model,
            val_loader=val_loader,
            test_loader=test_loader,
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            test_bytes=int(data["test_bytes"]),
            test_toks=len(data["test_ids"]),
            test_ids=data["test_ids"],
            tokenizer=tokenizer,
            device=device,
            sync_tok_s=sync_tok_s,
            run_pareto=run_pareto,
            run_pruning_synergy=True,
        )
        payload["models"].append(
            {
                "model_name": name,
                "num_params": n_params,
                "train_seconds": train_sec,
                "history": history,
                **audit,
            }
        )
        # Incremental save after each model completes
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"  Saved incremental v5.0 results to {out_path}", flush=True)

    print(f"\n=== SwarmLM v5.0 Benchmark Complete! Results saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
