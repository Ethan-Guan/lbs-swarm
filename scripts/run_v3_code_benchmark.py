"""
v3.0 Dynamic Swarm Composition Benchmark on Real Executable Python Code Bug Localization.
Compares:
  1) V3_DynamicSwarm (6-agent heterogeneous gene pool, Top-4 routed per sample + Fixed Zero-Centered LOO + LB)
  2) V2_StaticHeteroSwarm (4-agent static heterogeneous swarm, param-matched via d_model)
  3) M1_Monolithic_SameParam (Pre-LN Monolithic Transformer strictly matched to V3 params)
  4) M2_Monolithic_2xParam (2x parameter Monolithic Transformer)
Includes full per-bug-category Routing Specialization Audit and OOD longer-program generalization!
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lbs_swarm.core import (
    NativeSwarmModel,
    SwarmConfig,
    build_param_matched_monolithic,
    count_parameters,
)
from lbs_swarm.tasks import BUG_CATEGORIES, CodeBugDataset, CodeBugEncoder, CodeBugHead
from lbs_swarm.training import SwarmLossComputer, SwarmLossConfig
from lbs_swarm.training.trainer import (
    _build_warmup_cosine_scheduler,
    move_inputs_to_device,
    select_device,
)


def ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, targets)


def eval_code_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_steps: Optional[int] = None,
    mask_agent_id: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    tot_loss = 0.0
    tot_top1 = 0.0
    tot_top2 = 0.0
    n = 0
    with torch.no_grad():
        for raw_x, y in loader:
            x = move_inputs_to_device(raw_x, device)
            y = y.to(device)
            if isinstance(model, NativeSwarmModel):
                logits = model(x, num_steps=num_steps, mask_agent_id=mask_agent_id).final_logits
            else:
                logits = model(x)
            tot_loss += float(ce_loss(logits, y).item())
            tot_top1 += float((logits.argmax(dim=-1) == y).float().mean().item())
            top2 = logits.topk(2, dim=-1).indices
            tot_top2 += float((top2 == y.unsqueeze(-1)).any(dim=-1).float().mean().item())
            n += 1
    d = max(n, 1)
    return {"loss": tot_loss / d, "top1_acc": tot_top1 / d, "top2_acc": tot_top2 / d}


def audit_routing_by_bug_type(
    model: NativeSwarmModel,
    dataset: CodeBugDataset,
    device: torch.device,
) -> Dict[str, Any]:
    """Inspect which specialists the v3.0 Router selects for each real bug category + per-category acc."""
    model.eval()
    cat_probs: Dict[str, List[List[float]]] = defaultdict(list)
    cat_dispatch: Dict[str, List[List[float]]] = defaultdict(list)
    cat_correct: Dict[str, List[float]] = defaultdict(list)

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    offset = 0
    with torch.no_grad():
        for raw_x, y in loader:
            x = move_inputs_to_device(raw_x, device)
            y = y.to(device)
            out = model(x)
            preds = out.final_logits.argmax(dim=-1)
            bsz = y.shape[0]
            for i in range(bsz):
                cat = dataset.samples[offset + i].bug_category
                cat_correct[cat].append(float(preds[i].item() == y[i].item()))
                if out.router_probs is not None and out.team_mask is not None:
                    cat_probs[cat].append(out.router_probs[i].cpu().tolist())
                    cat_dispatch[cat].append((out.team_mask[i] > 0.5).float().cpu().tolist())
            offset += bsz

    report: Dict[str, Any] = {}
    for cat in BUG_CATEGORIES:
        if not cat_correct[cat]:
            continue
        entry: Dict[str, Any] = {
            "acc": round(sum(cat_correct[cat]) / len(cat_correct[cat]), 4),
            "count": len(cat_correct[cat]),
        }
        if cat_dispatch[cat]:
            disp_t = torch.tensor(cat_dispatch[cat]).mean(dim=0).tolist()
            entry["selection_rate"] = {
                name: round(val, 3) for name, val in zip(model.agent_names, disp_t)
            }
        report[cat] = entry
    return report


def train_code_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    id_loader: DataLoader,
    ood_loader: DataLoader,
    id_ds: CodeBugDataset,
    ood_ds: CodeBugDataset,
    device: torch.device,
    epochs: int,
    lr: float,
    loss_cfg: Optional[SwarmLossConfig] = None,
    step_range: Optional[Tuple[int, int]] = (2, 6),
    eval_steps: Sequence[int] = (1, 2, 4, 6, 8),
) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = _build_warmup_cosine_scheduler(opt, epochs * len(train_loader), warmup_ratio=0.12)
    swarm_loss = SwarmLossComputer(loss_cfg or SwarmLossConfig())

    t0 = time.perf_counter()
    for _ep in range(epochs):
        model.train()
        for raw_x, y in train_loader:
            x = move_inputs_to_device(raw_x, device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            if isinstance(model, NativeSwarmModel):
                s = random.randint(step_range[0], step_range[1]) if step_range else model.config.num_steps
                out = model(x, num_steps=s)
                loss, _ = swarm_loss(model, x, y, out, ce_loss)
            else:
                loss = ce_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    elapsed = time.perf_counter() - t0
    id_m = eval_code_model(model, id_loader, device)
    ood_m = eval_code_model(model, ood_loader, device)

    res: Dict[str, Any] = {
        "model_name": name,
        "num_params": count_parameters(model),
        "train_seconds": round(elapsed, 1),
        "id_metrics": id_m,
        "ood_metrics": ood_m,
    }
    if isinstance(model, NativeSwarmModel):
        res["ood_scaling_curve"] = {
            t: eval_code_model(model, ood_loader, device, num_steps=t) for t in eval_steps
        }
        base_acc = id_m["top1_acc"]
        res["loo_ablation_drop"] = {
            ag: round(base_acc - eval_code_model(model, id_loader, device, mask_agent_id=i)["top1_acc"], 4)
            for i, ag in enumerate(model.agent_names)
        }
        res["routing_audit_id"] = audit_routing_by_bug_type(model, id_ds, device)
        res["routing_audit_ood"] = audit_routing_by_bug_type(model, ood_ds, device)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--d-model", type=int, default=112)
    parser.add_argument("--out", default="results/code_bug_v3_mps_ablation.json")
    parser.add_argument("--save-ckpt", default="checkpoints/code_bug_v3_mps.pt")
    args = parser.parse_args()

    device = select_device(args.device)
    print(f"=== v3.0 Dynamic Swarm Real Python Bug Localization on {device} ===", flush=True)

    train_ds = CodeBugDataset(num_samples=args.train_samples, min_lines=6, max_lines=9, seed=42)
    id_ds = CodeBugDataset(num_samples=500, min_lines=6, max_lines=9, seed=142)
    ood_ds = CodeBugDataset(num_samples=500, min_lines=10, max_lines=12, seed=242)

    train_loader = DataLoader(train_ds, batch_size=96, shuffle=True)
    id_loader = DataLoader(id_ds, batch_size=96, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=96, shuffle=False)

    d_m = args.d_model
    enc_fn = lambda: CodeBugEncoder(d_model=d_m, dropout=0.05)
    head_fn = lambda: CodeBugHead(d_model=d_m)

    torch.manual_seed(42)
    v3_cfg = SwarmConfig(
        d_model=d_m,
        num_slots=16,
        num_heads=4,
        num_steps=4,
        dropout=0.05,
        dynamic_routing=True,
        k_active_agents=4,
        peer_aware_critic=True,
        use_slot_gate=True,
        residual_scale=0.35,
    )
    v3_dynamic = NativeSwarmModel(v3_cfg, enc_fn(), head_fn())
    target_params = count_parameters(v3_dynamic)

    # Static 4-agent heterogeneous swarm baseline (same d_model)
    torch.manual_seed(42)
    v2_cfg = SwarmConfig(
        d_model=d_m,
        num_slots=16,
        num_heads=4,
        num_steps=4,
        dropout=0.05,
        heterogeneous=True,
        dynamic_routing=False,
        peer_aware_critic=True,
        use_slot_gate=True,
        residual_scale=0.35,
    )
    v2_static = NativeSwarmModel(v2_cfg, enc_fn(), head_fn())

    torch.manual_seed(42)
    m1_mono, err1 = build_param_matched_monolithic(
        target_params=target_params,
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=d_m,
        num_slots=16,
        num_heads=4,
        dropout=0.05,
        max_layers=20,
    )

    torch.manual_seed(42)
    m2_mono_2x, err2 = build_param_matched_monolithic(
        target_params=target_params * 2,
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=d_m,
        num_slots=16,
        num_heads=4,
        dropout=0.05,
        max_layers=28,
    )

    print(
        f"V3_Dynamic={target_params:,} | V2_Static={count_parameters(v2_static):,} | "
        f"M1={count_parameters(m1_mono):,} (err={err1*100:.2f}%) | "
        f"M2_2x={count_parameters(m2_mono_2x):,} (err={err2*100:.2f}%)",
        flush=True,
    )

    v3_loss = SwarmLossConfig(
        deep_step_gamma=0.18,
        lambda_orth=0.05,
        lambda_cf=0.10,
        cf_prob=0.35,
        lambda_budget=0.02,
        lambda_mono=0.20,
        lambda_stab=0.0,
        lambda_lb=0.08,
    )
    v2_loss = SwarmLossConfig(
        deep_step_gamma=0.18,
        lambda_orth=0.05,
        lambda_cf=0.10,
        cf_prob=0.35,
        lambda_budget=0.02,
        lambda_mono=0.20,
        lambda_stab=0.0,
        lambda_lb=0.0,
    )

    specs = [
        ("V3_DynamicSwarm_6Pool_Top4", v3_dynamic, v3_loss, 0.0018),
        ("V2_StaticHeteroSwarm_4Agent", v2_static, v2_loss, 0.0018),
        ("M1_Monolithic_SameParam", m1_mono, None, 0.0014),
        ("M2_Monolithic_2xParam", m2_mono_2x, None, 0.0008),
    ]

    results = []
    for name, model, lcfg, lr in specs:
        print(f"\n>>> Training {name} ({count_parameters(model):,} params, lr={lr})...", flush=True)
        torch.manual_seed(42)
        res = train_code_model(
            name=name,
            model=model,
            train_loader=train_loader,
            id_loader=id_loader,
            ood_loader=ood_loader,
            id_ds=id_ds,
            ood_ds=ood_ds,
            device=device,
            epochs=args.epochs,
            lr=lr,
            loss_cfg=lcfg,
        )
        results.append(res)
        print(
            f"    Done in {res['train_seconds']}s | ID Top1={res['id_metrics']['top1_acc']*100:.2f}% "
            f"(Top2={res['id_metrics']['top2_acc']*100:.2f}%, loss={res['id_metrics']['loss']:.3f}) | "
            f"OOD(10-12L) Top1={res['ood_metrics']['top1_acc']*100:.2f}% "
            f"(Top2={res['ood_metrics']['top2_acc']*100:.2f}%)",
            flush=True,
        )
        if "ood_scaling_curve" in res:
            curve = ", ".join(
                f"T={k}:{v['top1_acc']*100:.1f}%" for k, v in res["ood_scaling_curve"].items()
            )
            print(f"    OOD Test-Time Scaling: {curve}", flush=True)
            print(f"    LOO Drops: {res['loo_ablation_drop']}", flush=True)
        if name == "V3_DynamicSwarm_6Pool_Top4":
            print("    V3 Router Selection Rate by Bug Category (ID):", flush=True)
            for cat, info in res["routing_audit_id"].items():
                print(f"      - {cat:16s} (acc={info['acc']*100:5.1f}%): {info.get('selection_rate')}", flush=True)
            ckpt = Path(args.save_ckpt)
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"d_model": d_m, "state_dict": model.cpu().state_dict()}, ckpt)
            print(f"    Saved V3 checkpoint to {ckpt}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "task": "code_bug",
                    "data": {"train_samples": args.train_samples},
                    "model": {"d_model": d_m},
                    "training": {"epochs": args.epochs},
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved v3.0 Code Bug Localization benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
