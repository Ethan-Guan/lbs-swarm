"""
Main-Track 3-Seed Verification (Seeds 42, 137, 2026) of SwarmLM v6.0/v6.1:
Dual-Timescale Beyond-Window Associative Memory & Orthogonal Double Dissociation (Apple M6 MPS).

Produces publication-grade mean ± std across 3 random seeds for:
  1) SwarmLM_v6.0_MultiTimescale (+6 params: Fast->Slow slot inertia + Selective Convex Update)
  2) SwarmLM_v6.0_UniformSlots   (Symmetric streaming blackboard ablation)
  3) MonoGPT_W32_SameParam       (Strictly parameter-matched W=32 Transformer baseline)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

import torch

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import SwarmLM, SwarmLMConfig, build_param_matched_gpt
from lbs_swarm.training.trainer import select_device

from run_v60_beyond_window_recall import VOCAB_SIZE, eval_dual_horizon, sample_dual_timescale_batch, forward_dual_windows
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler
import torch.nn.functional as F
import time


def _mean_std(vals: List[float]) -> Dict[str, float]:
    n = max(len(vals), 1)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / n
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4)}


def train_one_seed(
    name: str,
    model: torch.nn.Module,
    seed: int,
    window_size: int,
    device: torch.device,
    steps: int = 600,
    batch_size: int = 64,
    lr: float = 2.0e-3,
) -> Dict[str, Any]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, total_steps=steps, warmup_ratio=0.08)
    rng_py = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        d_wins = 1 if step <= 180 else rng_py.choice([1, 2])
        wins, ep_tgt, loc_tgt = sample_dual_timescale_batch(batch_size, window_size, d_wins, device, rng=gen)
        opt.zero_grad(set_to_none=True)
        ep_lg, loc_lg = forward_dual_windows(model, wins)
        loss = 0.5 * (F.cross_entropy(ep_lg, ep_tgt) + F.cross_entropy(loc_lg, loc_tgt))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    elapsed = round(time.perf_counter() - t0, 1)
    horizons = {}
    for d in [1, 2, 4, 8, 16]:
        horizons[f"D={d}"] = eval_dual_horizon(model, window_size, d, device, num_batches=12, batch_size=64)

    res: Dict[str, Any] = {
        "seed": seed,
        "num_params": count_parameters(model),
        "train_seconds": elapsed,
        "horizon_metrics": horizons,
    }
    if isinstance(model, SwarmLM):
        full_d4 = horizons["D=4"]
        no_fast = eval_dual_horizon(model, window_size, 4, device, num_batches=12, batch_size=64, ablate_slots=[0, 1, 2])
        no_slow = eval_dual_horizon(model, window_size, 4, device, num_batches=12, batch_size=64, ablate_slots=[3, 4, 5])
        res["double_dissociation_D4"] = {
            "fast_ablation_ep_drop": round(full_d4["episodic_acc"] - no_fast["episodic_acc"], 4),
            "fast_ablation_loc_drop": round(full_d4["local_acc"] - no_fast["local_acc"], 4),
            "slow_ablation_ep_drop": round(full_d4["episodic_acc"] - no_slow["episodic_acc"], 4),
            "slow_ablation_loc_drop": round(full_d4["local_acc"] - no_slow["local_acc"], 4),
        }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", default="results/swarmlm_v61_multiseed_beyond_window_mps.json")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    base_cfg = dict(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        d_swarm=96,
        num_heads=4,
        d_ff=256,
        stem_layers=2,
        upper_layers=2,
        chunk_size=16,
        num_slots=6,
        num_delib_steps=1,
        agent_roster="quad",
        dropout=0.05,
        residual_scale=0.35,
        use_jepa=False,
        lambda_jepa=0.0,
    )

    print(f"\n=== 3-Seed Beyond-Window Double Dissociation (seeds={args.seeds}, device={device}) ===", flush=True)
    per_model: Dict[str, List[Dict[str, Any]]] = {
        "SwarmLM_v6.0_MultiTimescale": [],
        "SwarmLM_v6.0_UniformSlots": [],
        "MonoGPT_W32_SameParam": [],
    }

    for seed in args.seeds:
        print(f"\n--- Seed {seed} ---", flush=True)
        torch.manual_seed(seed)
        m_mt = SwarmLM(SwarmLMConfig(**base_cfg, use_multitimescale_slots=True))
        target_p = count_parameters(m_mt)

        torch.manual_seed(seed)
        m_uni = SwarmLM(SwarmLMConfig(**base_cfg, use_multitimescale_slots=False))

        torch.manual_seed(seed)
        m_mono, _ = build_param_matched_gpt(target_p, vocab_size=VOCAB_SIZE, d_model=128, num_heads=4, dropout=0.05)

        for name, model in [
            ("SwarmLM_v6.0_MultiTimescale", m_mt),
            ("SwarmLM_v6.0_UniformSlots", m_uni),
            ("MonoGPT_W32_SameParam", m_mono),
        ]:
            r = train_one_seed(name, model, seed=seed, window_size=32, device=device, steps=args.steps)
            per_model[name].append(r)
            hm = r["horizon_metrics"]
            dd_str = ""
            if "double_dissociation_D4" in r:
                dd = r["double_dissociation_D4"]
                dd_str = (
                    f" | DD(D=4): FastDrop(Ep={dd['fast_ablation_ep_drop']*100:.1f}%,Loc={dd['fast_ablation_loc_drop']*100:.1f}%) "
                    f"SlowDrop(Ep={dd['slow_ablation_ep_drop']*100:.1f}%,Loc={dd['slow_ablation_loc_drop']*100:.1f}%)"
                )
            print(
                f"  [{name} s={seed}] D=1:{hm['D=1']['episodic_acc']*100:.1f}%/{hm['D=1']['local_acc']*100:.1f}% | "
                f"D=4:{hm['D=4']['episodic_acc']*100:.1f}%/{hm['D=4']['local_acc']*100:.1f}% | "
                f"D=8:{hm['D=8']['episodic_acc']*100:.1f}%/{hm['D=8']['local_acc']*100:.1f}% | "
                f"D=16:{hm['D=16']['episodic_acc']*100:.1f}%/{hm['D=16']['local_acc']*100:.1f}%{dd_str}",
                flush=True,
            )

    # Aggregate mean ± std across seeds
    summary: Dict[str, Any] = {}
    for name, runs in per_model.items():
        agg_h: Dict[str, Any] = {}
        for d_key in ["D=1", "D=2", "D=4", "D=8", "D=16"]:
            agg_h[d_key] = {
                "episodic": _mean_std([r["horizon_metrics"][d_key]["episodic_acc"] for r in runs]),
                "local": _mean_std([r["horizon_metrics"][d_key]["local_acc"] for r in runs]),
            }
        entry: Dict[str, Any] = {
            "num_params": runs[0]["num_params"],
            "horizons": agg_h,
        }
        if "double_dissociation_D4" in runs[0]:
            entry["double_dissociation_D4"] = {
                k: _mean_std([r["double_dissociation_D4"][k] for r in runs])
                for k in runs[0]["double_dissociation_D4"].keys()
            }
        summary[name] = entry

    payload = {"seeds": args.seeds, "steps": args.steps, "window_size": 32, "summary": summary, "per_model": per_model}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n=== 3-Seed Beyond-Window Summary saved to {out_path} ===", flush=True)
    for name, s in summary.items():
        h = s["horizons"]
        print(
            f"  {name:28s}: D=1 Ep={h['D=1']['episodic']['mean']*100:.1f}±{h['D=1']['episodic']['std']*100:.1f}% | "
            f"D=8 Ep={h['D=8']['episodic']['mean']*100:.1f}±{h['D=8']['episodic']['std']*100:.1f}% | "
            f"D=16 Ep={h['D=16']['episodic']['mean']*100:.1f}±{h['D=16']['episodic']['std']*100:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
