"""Unified training & evaluation harness for Dual Testbeds (Apple MPS / CUDA / CPU)."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lbs_swarm.core.baselines import (
    MonolithicTransformerModel,
    build_param_matched_monolithic,
    count_parameters,
)
from lbs_swarm.core.swarm_model import NativeSwarmModel, SwarmConfig
from lbs_swarm.tasks.mini_arc import (
    GRID_SIZE,
    NUM_COLORS,
    MiniARCDataset,
    MiniARCEncoder,
    MiniARCGridHead,
    compute_grid_metrics,
)
from lbs_swarm.tasks.multihop_logic import (
    LogicClassificationHead,
    LogicRuleEncoder,
    MultiHopLogicDataset,
)
from lbs_swarm.training.losses import SwarmLossComputer, SwarmLossConfig


def select_device(preferred: Optional[str] = None) -> torch.device:
    """Auto-select Apple Silicon MPS, CUDA, or CPU."""
    if preferred:
        return torch.device(preferred)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_inputs_to_device(inputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in inputs.items()}


def logic_loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, targets)


def arc_loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


@dataclass
class TrainRunResult:
    """Summary metrics from a training + ID/OOD evaluation run."""

    model_name: str
    num_params: int
    train_seconds: float
    final_train_loss: float
    id_metrics: Dict[str, float]
    ood_metrics: Dict[str, float]
    ood_scaling_curve: Optional[Dict[int, Dict[str, float]]] = None
    loo_ablation_drop: Optional[Dict[str, float]] = None
    mean_bid_weights: Optional[Dict[str, float]] = None


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    task: str,
    device: torch.device,
    num_steps: Optional[int] = None,
    mask_agent_id: Optional[int] = None,
    early_stop: bool = False,
) -> Dict[str, float]:
    """Evaluate either NativeSwarmModel or MonolithicTransformerModel on Logic or Mini-ARC."""
    model.eval()
    total_loss = 0.0
    total_primary = 0.0
    total_secondary = 0.0
    total_steps = 0.0
    n_batches = 0

    with torch.no_grad():
        for raw_inputs, targets in loader:
            inputs = move_inputs_to_device(raw_inputs, device)
            targets = targets.to(device)

            if isinstance(model, NativeSwarmModel):
                out = model(
                    inputs,
                    num_steps=num_steps,
                    mask_agent_id=mask_agent_id,
                    early_stop=early_stop,
                )
                logits = out.final_logits
                total_steps += out.steps_executed
            else:
                logits = model(inputs)
                total_steps += 1.0

            if task == "logic":
                loss = logic_loss_fn(logits, targets)
                acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
                total_primary += acc
                total_secondary += acc
            else:
                loss = arc_loss_fn(logits, targets)
                m = compute_grid_metrics(logits, targets)
                total_primary += m["cell_acc"]
                total_secondary += m["exact_match"]

            total_loss += float(loss.item())
            n_batches += 1

    denom = max(n_batches, 1)
    if task == "logic":
        return {
            "loss": total_loss / denom,
            "acc": total_primary / denom,
            "avg_steps": total_steps / denom,
        }
    return {
        "loss": total_loss / denom,
        "cell_acc": total_primary / denom,
        "exact_match": total_secondary / denom,
        "avg_steps": total_steps / denom,
    }


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.10,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup followed by cosine decay (crucial for fair, stable deep monolithic M1/M2)."""
    total_steps = max(total_steps, 1)
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_and_evaluate(
    task: str,
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    id_loader: DataLoader,
    ood_loader: DataLoader,
    device: torch.device,
    epochs: int = 8,
    lr: float = 1.5e-3,
    warmup_ratio: float = 0.10,
    loss_config: Optional[SwarmLossConfig] = None,
    train_step_range: Optional[Tuple[int, int]] = None,
    ood_eval_steps: Optional[Sequence[int]] = None,
    run_loo_audit: bool = False,
) -> TrainRunResult:
    """Train model from scratch (with warmup+cosine LR & optional randomized horizon) and evaluate."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = max(epochs * len(train_loader), 1)
    scheduler = _build_warmup_cosine_scheduler(optimizer, total_steps, warmup_ratio=warmup_ratio)
    loss_fn = logic_loss_fn if task == "logic" else arc_loss_fn
    swarm_loss = SwarmLossComputer(loss_config or SwarmLossConfig())

    t0 = time.perf_counter()
    last_loss = 0.0

    for _epoch in range(epochs):
        model.train()
        for raw_inputs, targets in train_loader:
            inputs = move_inputs_to_device(raw_inputs, device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            if isinstance(model, NativeSwarmModel):
                sampled_steps = (
                    random.randint(train_step_range[0], train_step_range[1])
                    if train_step_range is not None
                    else model.config.num_steps
                )
                out = model(inputs, num_steps=sampled_steps)
                loss, _metrics = swarm_loss(model, inputs, targets, out, loss_fn)
            else:
                logits = model(inputs)
                loss = loss_fn(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            last_loss = float(loss.item())

    elapsed = time.perf_counter() - t0
    id_metrics = evaluate_model(model, id_loader, task, device)
    ood_metrics = evaluate_model(model, ood_loader, task, device)

    ood_scaling_curve: Optional[Dict[int, Dict[str, float]]] = None
    loo_drops: Optional[Dict[str, float]] = None
    mean_bids: Optional[Dict[str, float]] = None

    if isinstance(model, NativeSwarmModel):
        if ood_eval_steps:
            ood_scaling_curve = {
                int(t_steps): evaluate_model(model, ood_loader, task, device, num_steps=int(t_steps))
                for t_steps in ood_eval_steps
            }
        # Compute mean arbiter bid weights on ID validation set for interpretability.
        model.eval()
        bid_accum = torch.zeros(model.num_agents)
        bid_batches = 0
        with torch.no_grad():
            for raw_inputs, _ in id_loader:
                inputs = move_inputs_to_device(raw_inputs, device)
                out = model(inputs)
                avg_alpha = torch.stack(out.step_alphas, dim=0).mean(dim=(0, 1)).cpu()
                bid_accum += avg_alpha
                bid_batches += 1
        if bid_batches > 0:
            avg_bids = (bid_accum / bid_batches).tolist()
            mean_bids = {name: round(val, 4) for name, val in zip(model.agent_names, avg_bids)}

        if run_loo_audit:
            base_key = "acc" if task == "logic" else "cell_acc"
            base_score = id_metrics[base_key]
            loo_drops = {}
            for idx, name in enumerate(model.agent_names):
                masked_m = evaluate_model(model, id_loader, task, device, mask_agent_id=idx)
                loo_drops[name] = round(base_score - masked_m[base_key], 4)

    return TrainRunResult(
        model_name=model_name,
        num_params=count_parameters(model),
        train_seconds=elapsed,
        final_train_loss=last_loss,
        id_metrics=id_metrics,
        ood_metrics=ood_metrics,
        ood_scaling_curve=ood_scaling_curve,
        loo_ablation_drop=loo_drops,
        mean_bid_weights=mean_bids,
    )


def build_task_suite(
    task: str,
    d_model: int = 128,
    num_heads: int = 4,
    num_steps: int = 4,
    dropout: float = 0.05,
    num_entities: int = 18,
    num_demos: int = 2,
) -> Tuple[NativeSwarmModel, MonolithicTransformerModel, float]:
    """Construct a NativeSwarmModel and a strictly parameter-matched MonolithicTransformerModel."""
    if task == "logic":
        num_slots = 16
        enc_fn = lambda: LogicRuleEncoder(num_entities=num_entities, d_model=d_model, dropout=dropout)
        head_fn = lambda: LogicClassificationHead(d_model=d_model, num_classes=3)
    elif task == "mini_arc":
        num_slots = GRID_SIZE * GRID_SIZE  # 36 slots -> enables Spatialist 6x6 2D conv!
        enc_fn = lambda: MiniARCEncoder(
            d_model=d_model, num_demos=num_demos, grid_size=GRID_SIZE, num_colors=NUM_COLORS, dropout=dropout
        )
        head_fn = lambda: MiniARCGridHead(
            d_model=d_model, num_slots=num_slots, grid_size=GRID_SIZE, num_colors=NUM_COLORS
        )
    else:
        raise ValueError(f"Unsupported task: {task}")

    cfg = SwarmConfig(
        d_model=d_model,
        num_slots=num_slots,
        num_heads=num_heads,
        num_steps=num_steps,
        dropout=dropout,
        heterogeneous=True,
        spatial_2d=(task == "mini_arc"),
    )
    swarm = NativeSwarmModel(config=cfg, encoder=enc_fn(), head=head_fn())
    mono, rel_err = build_param_matched_monolithic(
        target_params=count_parameters(swarm),
        encoder_factory=enc_fn,
        head_factory=head_fn,
        d_model=d_model,
        num_slots=num_slots,
        num_heads=num_heads,
        dropout=dropout,
    )
    return swarm, mono, rel_err
