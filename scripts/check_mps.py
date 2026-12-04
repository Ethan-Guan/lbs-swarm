"""Quick Apple Silicon MPS GPU forward+backward verification for both Dual Testbeds."""

from __future__ import annotations

import sys
import torch
from torch.utils.data import DataLoader

from lbs_swarm.tasks import MiniARCDataset, MultiHopLogicDataset
from lbs_swarm.training import SwarmLossComputer, SwarmLossConfig
from lbs_swarm.training.trainer import arc_loss_fn, build_task_suite, logic_loss_fn, move_inputs_to_device


def main() -> None:
    mps_ok = torch.backends.mps.is_available()
    print(f"torch={torch.__version__} | mps_available={mps_ok}", flush=True)
    if not mps_ok:
        print("ERROR: MPS GPU not available in this execution environment.", flush=True)
        sys.exit(2)

    device = torch.device("mps")
    loss_comp = SwarmLossComputer(SwarmLossConfig(cf_prob=1.0))

    for task in ("logic", "mini_arc"):
        swarm, _, _ = build_task_suite(task=task, d_model=128, num_heads=4, num_steps=4)
        swarm = swarm.to(device)
        ds = (
            MultiHopLogicDataset(num_samples=8, num_entities=18, min_hops=2, max_hops=4, seed=1)
            if task == "logic"
            else MiniARCDataset(num_samples=4, split="train", seed=1)
        )
        raw_x, y = next(iter(DataLoader(ds, batch_size=len(ds))))
        x = move_inputs_to_device(raw_x, device)
        y = y.to(device)
        out = swarm(x)
        lfn = logic_loss_fn if task == "logic" else arc_loss_fn
        loss, metrics = loss_comp(swarm, x, y, out, lfn, forced_cf_agent_id=2)
        loss.backward()
        torch.mps.synchronize()
        print(f"MPS OK [{task}]: loss={metrics['loss_total']:.4f}, cf_loss={metrics['loss_cf']:.4f}", flush=True)


if __name__ == "__main__":
    main()
