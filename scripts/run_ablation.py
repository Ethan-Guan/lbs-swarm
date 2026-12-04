"""Full 5-group ablation experiment runner (M1..M5) for LBS-Swarm v2.1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from torch.utils.data import DataLoader

from lbs_swarm.core import (
    NativeSwarmModel,
    SwarmConfig,
    build_param_matched_monolithic,
    count_parameters,
)
from lbs_swarm.tasks import (
    LogicClassificationHead,
    LogicRuleEncoder,
    MiniARCDataset,
    MiniARCEncoder,
    MiniARCGridHead,
    MultiHopLogicDataset,
)
from lbs_swarm.tasks.mini_arc import NUM_COLORS
from lbs_swarm.training import SwarmLossConfig
from lbs_swarm.training.trainer import TrainRunResult, select_device, train_and_evaluate


def build_loaders(cfg: Dict[str, Any]):
    task = cfg["task"]
    d = cfg["data"]
    bs = cfg["training"]["batch_size"]
    seed = cfg["seed"]

    if task == "logic":
        train_ds = MultiHopLogicDataset(
            num_samples=d["train_samples"],
            num_entities=d["num_entities"],
            min_hops=d["train_min_hops"],
            max_hops=d["train_max_hops"],
            num_distractors=d["num_distractors"],
            max_seq_len=d["max_seq_len"],
            seed=seed,
        )
        id_ds = MultiHopLogicDataset(
            num_samples=d["id_val_samples"],
            num_entities=d["num_entities"],
            min_hops=d["train_min_hops"],
            max_hops=d["train_max_hops"],
            num_distractors=d["num_distractors"],
            max_seq_len=d["max_seq_len"],
            seed=seed + 100,
        )
        ood_ds = MultiHopLogicDataset(
            num_samples=d["ood_val_samples"],
            num_entities=d["num_entities"],
            min_hops=d["ood_min_hops"],
            max_hops=d["ood_max_hops"],
            num_distractors=d["num_distractors"],
            max_seq_len=d["max_seq_len"],
            seed=seed + 200,
        )
    elif task == "mini_arc":
        train_ds = MiniARCDataset(
            num_samples=d["train_samples"],
            split="train",
            num_demos=d["num_demos"],
            grid_size=d["grid_size"],
            seed=seed,
        )
        id_ds = MiniARCDataset(
            num_samples=d["id_val_samples"],
            split="id_val",
            num_demos=d["num_demos"],
            grid_size=d["grid_size"],
            seed=seed + 100,
        )
        ood_ds = MiniARCDataset(
            num_samples=d["ood_val_samples"],
            split="ood_comp",
            num_demos=d["num_demos"],
            grid_size=d["grid_size"],
            seed=seed + 200,
        )
    else:
        raise ValueError(f"Unsupported task: {task}")

    return (
        DataLoader(train_ds, batch_size=bs, shuffle=True),
        DataLoader(id_ds, batch_size=bs, shuffle=False),
        DataLoader(ood_ds, batch_size=bs, shuffle=False),
    )


def make_factories(cfg: Dict[str, Any]):
    task = cfg["task"]
    m = cfg["model"]
    d = cfg["data"]
    if task == "logic":
        enc_fn = lambda: LogicRuleEncoder(
            num_entities=d["num_entities"], d_model=m["d_model"], dropout=m["dropout"]
        )
        head_fn = lambda: LogicClassificationHead(d_model=m["d_model"], num_classes=3)
    else:
        enc_fn = lambda: MiniARCEncoder(
            d_model=m["d_model"],
            num_demos=d["num_demos"],
            grid_size=d["grid_size"],
            num_colors=NUM_COLORS,
            dropout=m["dropout"],
        )
        head_fn = lambda: MiniARCGridHead(
            d_model=m["d_model"],
            num_slots=m["num_slots"],
            grid_size=d["grid_size"],
            num_colors=NUM_COLORS,
        )
    return enc_fn, head_fn


def run_ablation_suite(config_path: str, output_json: str, save_best_ckpt: str = "") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    task = cfg["task"]
    m = cfg["model"]
    t = cfg["training"]
    device = select_device(None if cfg.get("device", "auto") == "auto" else cfg["device"])
    train_loader, id_loader, ood_loader = build_loaders(cfg)
    enc_fn, head_fn = make_factories(cfg)

    print(f"=== Running v2.2 5-Group Ablation Suite [{task.upper()}] on {device} ===", flush=True)

    base_swarm_cfg = SwarmConfig(
        d_model=m["d_model"],
        num_slots=m["num_slots"],
        num_heads=m["num_heads"],
        num_steps=m["num_steps_train"],
        dropout=m["dropout"],
        heterogeneous=True,
        spatial_2d=(task == "mini_arc"),
        peer_aware_critic=m.get("peer_aware_critic", True),
        use_slot_gate=m.get("use_slot_gate", True),
        residual_scale=m.get("residual_scale", 0.35),
    )
    full_loss = SwarmLossConfig(
        deep_step_gamma=t.get("deep_step_gamma", 0.18),
        lambda_orth=t["lambda_orth"],
        lambda_cf=t["lambda_cf"],
        cf_prob=t["cf_prob"],
        lambda_budget=t["lambda_budget"],
        lambda_mono=t.get("lambda_mono", 0.20),
        lambda_stab=t.get("lambda_stab", 0.0),
    )
    no_credit_loss = SwarmLossConfig(
        deep_step_gamma=t.get("deep_step_gamma", 0.18),
        lambda_orth=0.0,
        lambda_cf=0.0,
        cf_prob=0.0,
        lambda_budget=0.0,
        lambda_mono=0.0,
        lambda_stab=0.0,
    )

    step_range_cfg = m.get("train_step_range")
    train_step_range = (int(step_range_cfg[0]), int(step_range_cfg[1])) if step_range_cfg else None
    ood_eval_steps = m.get("ood_eval_steps", [2, 4, 6, 8])

    torch.manual_seed(cfg["seed"])
    m5_swarm = NativeSwarmModel(base_swarm_cfg, enc_fn(), head_fn())
    target_params = count_parameters(m5_swarm)

    torch.manual_seed(cfg["seed"])
    m4_no_credit = NativeSwarmModel(base_swarm_cfg, enc_fn(), head_fn())

    torch.manual_seed(cfg["seed"])
    homo_cfg = SwarmConfig(
        **{**base_swarm_cfg.__dict__, "heterogeneous": False, "peer_aware_critic": False}
    )
    m3_homo = NativeSwarmModel(homo_cfg, enc_fn(), head_fn())

    torch.manual_seed(cfg["seed"])
    m1_mono, err1 = build_param_matched_monolithic(
        target_params=target_params,
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=m["d_model"],
        num_slots=m["num_slots"],
        num_heads=m["num_heads"],
        dropout=m["dropout"],
    )

    torch.manual_seed(cfg["seed"])
    m2_mono_2x, err2 = build_param_matched_monolithic(
        target_params=target_params * 2,
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=m["d_model"],
        num_slots=m["num_slots"],
        num_heads=m["num_heads"],
        dropout=m["dropout"],
        max_layers=24,
    )
    print(
        f"Target Swarm params={target_params:,} | M1 rel_err={err1*100:.2f}% | "
        f"M2(2x) rel_err={err2*100:.2f}%",
        flush=True,
    )

    runs = [
        ("M5_LBS_Swarm_v2.2_Ours", m5_swarm, full_loss, t["lr"], train_step_range, ood_eval_steps, True),
        ("M4_Ablation_NoCredit", m4_no_credit, no_credit_loss, t["lr"], train_step_range, ood_eval_steps, True),
        ("M3_Homogeneous_Swarm", m3_homo, full_loss, t["lr"], train_step_range, ood_eval_steps, True),
        ("M1_Monolithic_SameParam", m1_mono, None, t.get("mono_lr", t["lr"]), None, None, False),
        ("M2_Monolithic_2xParam", m2_mono_2x, None, t.get("mono_2x_lr", t["lr"] * 0.6), None, None, False),
    ]

    results: List[Dict[str, Any]] = []
    for name, model, lcfg, run_lr, s_range, eval_steps, do_loo in runs:
        print(f"\n>>> Training {name} ({count_parameters(model):,} params, lr={run_lr})...", flush=True)
        torch.manual_seed(cfg["seed"])
        res: TrainRunResult = train_and_evaluate(
            task=task,
            model=model,
            model_name=name,
            train_loader=train_loader,
            id_loader=id_loader,
            ood_loader=ood_loader,
            device=device,
            epochs=t["epochs"],
            lr=run_lr,
            warmup_ratio=t.get("warmup_ratio", 0.10),
            loss_config=lcfg,
            train_step_range=s_range,
            ood_eval_steps=eval_steps,
            run_loo_audit=do_loo,
        )
        results.append(res.__dict__)
        print(f"    Done in {res.train_seconds:.1f}s | ID={res.id_metrics} | OOD={res.ood_metrics}", flush=True)
        if res.ood_scaling_curve:
            key = "acc" if task == "logic" else "cell_acc"
            curve_str = ", ".join(f"T={k}:{v[key]:.4f}" for k, v in res.ood_scaling_curve.items())
            print(f"    Test-Time Scaling (OOD {key}): {curve_str}", flush=True)
        if res.mean_bid_weights:
            print(f"    Mean Bid Weights: {res.mean_bid_weights}", flush=True)
        if res.loo_ablation_drop:
            print(f"    LOO Agent Drops:  {res.loo_ablation_drop}", flush=True)

        if save_best_ckpt and name == "M5_LBS_Swarm_v2.2_Ours":
            ckpt_path = Path(save_best_ckpt)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "state_dict": model.cpu().state_dict()}, ckpt_path)
            print(f"    Saved trained M5 checkpoint to {ckpt_path}", flush=True)

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "results": results}, f, indent=2)
    print(f"\nSaved full v2.2 ablation report to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 5-group LBS-Swarm v2.1 ablation suite.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--out", type=str, default="results/ablation.json", help="Output JSON path.")
    parser.add_argument("--save-ckpt", type=str, default="", help="Optional path to save M5 checkpoint.")
    args = parser.parse_args()
    run_ablation_suite(args.config, args.out, save_best_ckpt=args.save_ckpt)
