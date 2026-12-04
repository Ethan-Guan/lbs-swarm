"""Fast Apple M6 MPS smoke benchmark comparing Native LBS-Swarm vs Param-Matched Monolithic."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from lbs_swarm.tasks import MiniARCDataset, MultiHopLogicDataset
from lbs_swarm.training import SwarmLossConfig
from lbs_swarm.training.trainer import build_task_suite, select_device, train_and_evaluate


def run_smoke(task: str) -> None:
    torch.manual_seed(42)
    device = select_device()
    print(f"\n=== Smoke Benchmark [{task.upper()}] on device={device} ===")

    if task == "logic":
        train_ds = MultiHopLogicDataset(num_samples=900, min_hops=2, max_hops=4, seed=42)
        id_ds = MultiHopLogicDataset(num_samples=240, min_hops=2, max_hops=4, seed=101)
        ood_ds = MultiHopLogicDataset(num_samples=240, min_hops=5, max_hops=7, seed=202)
        batch_size, epochs, ood_steps = 64, 8, 7
    else:
        train_ds = MiniARCDataset(num_samples=900, split="train", seed=42)
        id_ds = MiniARCDataset(num_samples=200, split="id_val", seed=101)
        ood_ds = MiniARCDataset(num_samples=200, split="ood_comp", seed=202)
        batch_size, epochs, ood_steps = 32, 8, 6

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    id_loader = DataLoader(id_ds, batch_size=batch_size, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=batch_size, shuffle=False)

    swarm, mono, rel_err = build_task_suite(task=task, d_model=96, num_heads=4, num_steps=4)
    print(f"Param parity check: Swarm={sum(p.numel() for p in swarm.parameters()):,} vs "
          f"Monolithic={sum(p.numel() for p in mono.parameters()):,} (rel_err={rel_err*100:.2f}%)")

    loss_cfg = SwarmLossConfig(lambda_orth=0.05, lambda_cf=0.15, cf_prob=0.5, lambda_budget=0.02)
    res_swarm = train_and_evaluate(
        task=task,
        model=swarm,
        model_name="LBS-Swarm v2.1 (Native 4-Agent)",
        train_loader=train_loader,
        id_loader=id_loader,
        ood_loader=ood_loader,
        device=device,
        epochs=epochs,
        lr=2e-3,
        loss_config=loss_cfg,
        train_step_range=(2, 5),
        ood_eval_steps=[2, 4, ood_steps],
        run_loo_audit=True,
    )
    res_mono = train_and_evaluate(
        task=task,
        model=mono,
        model_name="Monolithic Transformer (Same Params)",
        train_loader=train_loader,
        id_loader=id_loader,
        ood_loader=ood_loader,
        device=device,
        epochs=epochs,
        lr=2e-3,
    )

    for res in (res_swarm, res_mono):
        print(f"- {res.model_name} | params={res.num_params:,} | time={res.train_seconds:.1f}s", flush=True)
        print(f"    ID  : {res.id_metrics}", flush=True)
        print(f"    OOD : {res.ood_metrics}", flush=True)
        if res.ood_scaling_curve:
            print(f"    OOD Test-Time Scaling: {res.ood_scaling_curve}", flush=True)
        if res.mean_bid_weights:
            print(f"    Mean Bid Weights: {res.mean_bid_weights}", flush=True)
        if res.loo_ablation_drop:
            print(f"    LOO Agent Drop (higher=more essential): {res.loo_ablation_drop}", flush=True)


if __name__ == "__main__":
    run_smoke("logic")
    run_smoke("mini_arc")
