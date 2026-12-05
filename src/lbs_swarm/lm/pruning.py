"""
SwarmLM v6.2 Strict Retirement-Gated Developmental Pruning & Optimizer-Safe Surgery.

Resolves the v6.1 multi-seed variance finding: never force-prune an active specialist!
Automatically prunes a developmental scaffold (e.g. 'Explorer') ONLY after it empirically
retires (mean bid weight < threshold for `patience` consecutive evaluation checks), while
preserving all surviving parameters' AdamW momentum & second-moment buffers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from lbs_swarm.lm.swarmlm import SwarmLM


@dataclass
class RetirementPruningTracker:
    """Tracks empirical bid history and gates safe developmental scaffold pruning."""

    agent_name: str = "Explorer"
    bid_threshold: float = 0.05
    patience: int = 2
    min_evals_before_prune: int = 2
    eval_count: int = 0
    consecutive_low_evals: int = 0
    pruned: bool = False
    bid_history: List[float] = field(default_factory=list)

    def observe(self, mean_bids: Optional[Dict[str, float]], model: SwarmLM) -> bool:
        """
        Record an evaluation checkpoint's bid weights and return True iff pruning should trigger now.
        """
        if self.pruned or self.agent_name not in model.agent_names or not mean_bids:
            return False
        if self.agent_name not in mean_bids:
            return False

        self.eval_count += 1
        bid = float(mean_bids[self.agent_name])
        self.bid_history.append(round(bid, 5))

        if bid < self.bid_threshold:
            self.consecutive_low_evals += 1
        else:
            self.consecutive_low_evals = 0

        return (
            self.eval_count >= self.min_evals_before_prune
            and self.consecutive_low_evals >= self.patience
        )

    def state_dict(self) -> Dict[str, object]:
        return {
            "agent_name": self.agent_name,
            "bid_threshold": self.bid_threshold,
            "patience": self.patience,
            "min_evals_before_prune": self.min_evals_before_prune,
            "eval_count": self.eval_count,
            "consecutive_low_evals": self.consecutive_low_evals,
            "pruned": self.pruned,
            "bid_history": list(self.bid_history),
        }

    @classmethod
    def from_state_dict(cls, data: Dict[str, object]) -> "RetirementPruningTracker":
        return cls(
            agent_name=str(data.get("agent_name", "Explorer")),
            bid_threshold=float(data.get("bid_threshold", 0.05)),
            patience=int(data.get("patience", 2)),
            min_evals_before_prune=int(data.get("min_evals_before_prune", 2)),
            eval_count=int(data.get("eval_count", 0)),
            consecutive_low_evals=int(data.get("consecutive_low_evals", 0)),
            pruned=bool(data.get("pruned", False)),
            bid_history=[float(x) for x in data.get("bid_history", [])],
        )


def prune_agent_with_optimizer(
    model: SwarmLM,
    optimizer: Optional[torch.optim.Optimizer],
    agent_name: str = "Explorer",
) -> int:
    """
    Physically prune `agent_name` from `model` AND surgically remove only its parameter tensors
    and state entries from `optimizer`, preserving AdamW momentum/variance for all surviving weights!
    """
    if agent_name not in model.agent_names:
        return 0
    idx = model.agent_names.index(agent_name)
    dead_param_ids = {id(p) for p in model.agents[idx].parameters()}

    freed = model.prune_agent(agent_name)

    if optimizer is not None:
        for group in optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in dead_param_ids]
        for p in list(optimizer.state.keys()):
            if id(p) in dead_param_ids:
                del optimizer.state[p]

    return freed
