"""
SwarmLM v4.2 Purified Complementary Triad [Formalizer, Memory, Critic] on Official WikiText-2 (M6 MPS).

Compares against exact ~5.00M parameter parity (MonoGPT_SameParam_v41 = 91.15 PPL, SwarmLM_v4.1 = 87.19 PPL):
  1) SwarmLM_v4.2_Triad       (3 complementary agents, d_swarm=128, d_ff=512, S=8, C=16, T=1, Crisp +16 JEPA)
  2) SwarmLM_v4.2_Triad_RandT (Same Triad trained with randomized T ~ Uniform(1, 2) for test-time scaling!)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import SwarmLM, SwarmLMConfig, compute_swarmlm_loss
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_wikitext2 import TokenChunkDataset, evaluate_lm, load_or_build_wikitext2


def train_v42_model(
    name: str,
    model: SwarmLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    val_bytes: int,
    val_toks: int,
    test_bytes: int,
    test_toks: int,
    device: torch.device,
    epochs: int,
    lr: float,
    step_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, epochs * len(train_loader), warmup_ratio=0.08)

    best_val_nll = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_nll = 0.0
        n_b = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            steps = random.randint(step_range[0], step_range[1]) if step_range else model.config.num_delib_steps
            out = model(x, num_delib_steps=steps)
            loss, m = compute_swarmlm_loss(model, x, y, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_nll += m["nll"]
            n_b += 1

        eval_t = step_range[1] if step_range else model.config.num_delib_steps
        val_m = evaluate_lm(model, val_loader, device, val_bytes, val_toks, num_delib_steps=eval_t)
        if val_m["nll"] < best_val_nll:
            best_val_nll = val_m["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 2, epochs):
            print(
                f"    [Ep {ep:02d}/{epochs}] train_nll={ep_nll/max(n_b,1):.3f} | "
                f"val_ppl={val_m['ppl']:.2f} (bpb={val_m['bpb']:.4f})",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    eval_t = step_range[1] if step_range else model.config.num_delib_steps
    val_best = evaluate_lm(model, val_loader, device, val_bytes, val_toks, num_delib_steps=eval_t)
    test_m = evaluate_lm(model, test_loader, device, test_bytes, test_toks, num_delib_steps=eval_t)

    scaling = {
        t: evaluate_lm(model, test_loader, device, test_bytes, test_toks, num_delib_steps=t)
        for t in (1, 2, 3, 4)
    }
    base_ppl = test_m["ppl"]
    loo = {
        ag: round(
            evaluate_lm(
                model, test_loader, device, test_bytes, test_toks, num_delib_steps=eval_t, mask_agent_id=i
            )["ppl"]
            - base_ppl,
            3,
        )
        for i, ag in enumerate(model.agent_names)
    }
    with torch.no_grad():
        x0, _ = next(iter(test_loader))
        bids = model(x0.to(device), num_delib_steps=eval_t).mean_bid_weights

    return {
        "model_name": name,
        "num_params": count_parameters(model),
        "train_seconds": round(elapsed, 1),
        "val_metrics": val_best,
        "test_metrics": test_m,
        "test_time_scaling": scaling,
        "loo_ppl_increase": loo,
        "mean_bid_weights": bids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out", default="results/swarmlm_v42_triad_wikitext2_mps.json")
    parser.add_argument("--save-ckpt", default="checkpoints/swarmlm_v42_triad_wikitext2.pt")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=4096)
    vocab_size = int(data["vocab_size"])

    train_ds = TokenChunkDataset(data["train_ids"], seq_len=256)
    val_ds = TokenChunkDataset(data["val_ids"], seq_len=256)
    test_ds = TokenChunkDataset(data["test_ids"], seq_len=256)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Purified 3-Agent Triad: reinvests freed Explorer params (~265K) into d_ff=512 + num_slots=8
    # to land right on ~4.96M-4.99M (strict parity with MonoGPT_SameParam_v41 = 4,997,792)!
    triad_cfg = SwarmLMConfig(
        vocab_size=vocab_size,
        d_model=192,
        d_swarm=128,
        num_heads=4,
        d_ff=512,
        stem_layers=3,
        upper_layers=3,
        chunk_size=16,
        num_slots=8,
        num_delib_steps=1,
        agent_roster="triad",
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

    torch.manual_seed(42)
    m_triad = SwarmLM(triad_cfg)
    torch.manual_seed(42)
    m_triad_rand = SwarmLM(triad_cfg)

    p_cnt = count_parameters(m_triad)
    print(
        f"\n=== SwarmLM v4.2 Purified Triad on WikiText-2 (device={device}, params={p_cnt:,} "
        f"vs MonoGPT_SameParam=4,997,792, diff={(p_cnt-4997792)/4997792*100:+.2f}%) ===",
        flush=True,
    )

    results = []
    for name, model, s_range in [
        ("SwarmLM_v4.2_Triad_T1", m_triad, None),
        ("SwarmLM_v4.2_Triad_RandT12", m_triad_rand, (1, 2)),
    ]:
        print(f"\n>>> Training {name} ({count_parameters(model):,} params, step_range={s_range})...", flush=True)
        torch.manual_seed(42)
        res = train_v42_model(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            test_bytes=int(data["test_bytes"]),
            test_toks=len(data["test_ids"]),
            device=device,
            epochs=args.epochs,
            lr=1.0e-3,
            step_range=s_range,
        )
        results.append(res)
        tm = res["test_metrics"]
        sc = ", ".join(f"T={k}:{v['ppl']:.2f}" for k, v in res["test_time_scaling"].items())
        print(
            f"    Done in {res['train_seconds']}s | TEST PPL={tm['ppl']:.2f} | BPB={tm['bpb']:.4f} | "
            f"EarlyPPL={tm['early_ppl']:.2f} → LatePPL={tm['late_ppl']:.2f}",
            flush=True,
        )
        print(f"    Test-Time Latent Scaling: {sc}", flush=True)
        print(f"    LOO PPL Increase: {res['loo_ppl_increase']}", flush=True)
        print(f"    Mean Bid Weights: {res['mean_bid_weights']}", flush=True)

    # Save best of the two Triad models
    best_idx = 0 if results[0]["test_metrics"]["ppl"] <= results[1]["test_metrics"]["ppl"] else 1
    best_model = m_triad if best_idx == 0 else m_triad_rand
    cp = Path(args.save_ckpt)
    cp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": triad_cfg.__dict__, "state_dict": best_model.cpu().state_dict()}, cp)
    print(f"\nSaved best v4.2 Triad checkpoint ({results[best_idx]['model_name']}) to {cp}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "task": "wikitext2_lm_v42_triad",
                    "vocab_size": vocab_size,
                    "d_model": 192,
                    "d_swarm": 128,
                    "chunk_size": 16,
                    "epochs": args.epochs,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved SwarmLM v4.2 Triad benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
