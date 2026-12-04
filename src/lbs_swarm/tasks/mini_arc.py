"""Testbed 2: Procedural Mini-ARC Spatial-Symbolic Grid Induction with Compositional OOD."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

GRID_SIZE = 6
NUM_COLORS = 6  # 0 = background, 1..5 = foreground colors


def rule_flip_h(grid: np.ndarray) -> np.ndarray:
    """Horizontal mirror reflection."""
    return np.fliplr(grid).copy()


def rule_flip_v(grid: np.ndarray) -> np.ndarray:
    """Vertical mirror reflection."""
    return np.flipud(grid).copy()


def rule_gravity_down(grid: np.ndarray) -> np.ndarray:
    """All non-zero pixels fall to the bottom of each column preserving relative order."""
    h, w = grid.shape
    out = np.zeros_like(grid)
    for col in range(w):
        nz = grid[:, col][grid[:, col] != 0]
        if len(nz) > 0:
            out[h - len(nz) :, col] = nz
    return out


def rule_color_shift(grid: np.ndarray) -> np.ndarray:
    """Cyclic color shift on non-zero pixels: c -> (c % 5) + 1."""
    out = grid.copy()
    mask = out > 0
    out[mask] = (out[mask] % (NUM_COLORS - 1)) + 1
    return out


def rule_mirror_union(grid: np.ndarray) -> np.ndarray:
    """Complete horizontal symmetry by copying non-zero cells into empty mirrored positions."""
    flipped = np.fliplr(grid)
    out = grid.copy()
    empty = out == 0
    out[empty] = flipped[empty]
    return out


def rule_cross_project(grid: np.ndarray) -> np.ndarray:
    """Project horizontal & vertical arms from anchor cells of color 1 onto empty cells."""
    out = grid.copy()
    anchors = np.argwhere(grid == 1)
    for r, c in anchors:
        for cc in range(grid.shape[1]):
            if out[r, cc] == 0:
                out[r, cc] = 1
        for rr in range(grid.shape[0]):
            if out[rr, c] == 0:
                out[rr, c] = 1
    return out


ATOMIC_RULES: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "flip_h": rule_flip_h,
    "flip_v": rule_flip_v,
    "gravity_down": rule_gravity_down,
    "color_shift": rule_color_shift,
    "mirror_union": rule_mirror_union,
    "cross_project": rule_cross_project,
}

# Disjoint training vs OOD compositional rule pairs
TRAIN_COMBO_RULES: List[Tuple[str, str]] = [
    ("flip_h", "gravity_down"),
    ("flip_v", "color_shift"),
    ("mirror_union", "color_shift"),
    ("gravity_down", "cross_project"),
    ("flip_h", "cross_project"),
]

OOD_COMBO_RULES: List[Tuple[str, str]] = [
    ("gravity_down", "color_shift"),
    ("flip_h", "color_shift"),
    ("mirror_union", "gravity_down"),
    ("flip_v", "cross_project"),
    ("flip_v", "gravity_down"),
]


def apply_rule_sequence(grid: np.ndarray, rule_names: Sequence[str]) -> np.ndarray:
    out = grid.copy()
    for name in rule_names:
        out = ATOMIC_RULES[name](out)
    return out


def _sample_random_grid(rng: random.Random, rule_names: Sequence[str], size: int = GRID_SIZE) -> np.ndarray:
    """Generate a sparse structured 6x6 input grid that produces non-trivial outputs under rule_names."""
    grid = np.zeros((size, size), dtype=np.int64)
    num_cells = rng.randint(4, 9)
    positions = rng.sample([(r, c) for r in range(size) for c in range(size)], k=num_cells)

    needs_anchor = "cross_project" in rule_names
    for idx, (r, c) in enumerate(positions):
        if needs_anchor and idx == 0:
            grid[r, c] = 1
        elif needs_anchor and idx == 1 and rng.random() < 0.4:
            grid[r, c] = 1
        else:
            grid[r, c] = rng.randint(2 if needs_anchor else 1, NUM_COLORS - 1)
    return grid


@dataclass
class MiniARCSample:
    """Single Mini-ARC episode with demonstration pairs and a query grid."""

    demo_inputs: List[np.ndarray]
    demo_outputs: List[np.ndarray]
    query_input: np.ndarray
    query_output: np.ndarray
    rule_names: Tuple[str, ...]


def generate_mini_arc_sample(
    rng: random.Random,
    rule_pool: Sequence[Tuple[str, ...]],
    num_demos: int = 2,
    grid_size: int = GRID_SIZE,
) -> MiniARCSample:
    rule_names = rng.choice(rule_pool)
    demo_inputs: List[np.ndarray] = []
    demo_outputs: List[np.ndarray] = []

    for _ in range(num_demos):
        # Avoid degenerate no-op demonstrations where input == output.
        for _attempt in range(8):
            inp = _sample_random_grid(rng, rule_names, size=grid_size)
            out = apply_rule_sequence(inp, rule_names)
            if not np.array_equal(inp, out):
                break
        demo_inputs.append(inp)
        demo_outputs.append(out)

    q_in = _sample_random_grid(rng, rule_names, size=grid_size)
    q_out = apply_rule_sequence(q_in, rule_names)
    return MiniARCSample(
        demo_inputs=demo_inputs,
        demo_outputs=demo_outputs,
        query_input=q_in,
        query_output=q_out,
        rule_names=tuple(rule_names),
    )


class MiniARCDataset(Dataset):
    """PyTorch Dataset for Mini-ARC supporting atomic, in-distribution combo, and OOD combo splits."""

    def __init__(
        self,
        num_samples: int,
        split: str = "train",
        num_demos: int = 2,
        grid_size: int = GRID_SIZE,
        seed: int = 42,
    ) -> None:
        self.num_demos = num_demos
        self.grid_size = grid_size
        self.split = split

        atomic_pool = [(name,) for name in ATOMIC_RULES.keys()]
        if split == "train":
            rule_pool: List[Tuple[str, ...]] = atomic_pool + list(TRAIN_COMBO_RULES)
        elif split == "id_val":
            rule_pool = atomic_pool + list(TRAIN_COMBO_RULES)
        elif split == "ood_comp":
            rule_pool = list(OOD_COMBO_RULES)
        else:
            raise ValueError(f"Unknown split: {split}. Expected 'train', 'id_val', or 'ood_comp'.")

        rng = random.Random(seed)
        self.samples: List[MiniARCSample] = [
            generate_mini_arc_sample(rng, rule_pool, num_demos=num_demos, grid_size=grid_size)
            for _ in range(num_samples)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        s = self.samples[idx]
        # Stack all grids in sequence: [demo0_in, demo0_out, ..., query_in] -> shape (2*D+1, H, W).
        grids = []
        for d_in, d_out in zip(s.demo_inputs, s.demo_outputs):
            grids.append(d_in)
            grids.append(d_out)
        grids.append(s.query_input)

        grids_tensor = torch.tensor(np.stack(grids, axis=0), dtype=torch.long)  # (G, H, W)
        target_flat = torch.tensor(s.query_output.reshape(-1), dtype=torch.long)  # (H*W,)
        return {"grids": grids_tensor}, target_flat


class MiniARCEncoder(nn.Module):
    """
    v2.2 Mini-ARC Encoder:
    Encodes demonstration + query grids into 2D-position, pair-index, and io-type aware tokens
    of shape (B, G*H*W, d), shared identically by Swarm and Monolithic baselines.
    """

    def __init__(
        self,
        d_model: int,
        num_demos: int = 2,
        grid_size: int = GRID_SIZE,
        num_colors: int = NUM_COLORS,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_demos = num_demos
        self.num_grids = num_demos * 2 + 1
        self.grid_size = grid_size
        self.color_emb = nn.Embedding(num_colors, d_model)
        self.row_emb = nn.Embedding(grid_size, d_model)
        self.col_emb = nn.Embedding(grid_size, d_model)
        # Explicit pair_id (0..num_demos-1 for demos, num_demos for query) + io_type (0=in, 1=out, 2=query)
        self.pair_emb = nn.Embedding(num_demos + 1, d_model)
        self.io_emb = nn.Embedding(3, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        rows = torch.arange(grid_size).unsqueeze(1).expand(grid_size, grid_size).reshape(-1)
        cols = torch.arange(grid_size).unsqueeze(0).expand(grid_size, grid_size).reshape(-1)
        pair_ids = []
        io_types = []
        for d_idx in range(num_demos):
            pair_ids.extend([d_idx, d_idx])
            io_types.extend([0, 1])
        pair_ids.append(num_demos)
        io_types.append(2)

        self.register_buffer("cell_rows", rows, persistent=False)
        self.register_buffer("cell_cols", cols, persistent=False)
        self.register_buffer("grid_pair_ids", torch.tensor(pair_ids, dtype=torch.long), persistent=False)
        self.register_buffer("grid_io_types", torch.tensor(io_types, dtype=torch.long), persistent=False)

    def forward(
        self, task_inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        grids = task_inputs["grids"]  # (B, G, H, W)
        bsz, num_g, h, w = grids.shape
        num_cells = h * w
        flat_colors = grids.reshape(bsz, num_g, num_cells)

        c_emb = self.color_emb(flat_colors)  # (B, G, H*W, d)
        r_emb = self.row_emb(self.cell_rows).view(1, 1, num_cells, -1)
        col_emb = self.col_emb(self.cell_cols).view(1, 1, num_cells, -1)
        p_emb = self.pair_emb(self.grid_pair_ids[:num_g]).view(1, num_g, 1, -1)
        io_emb = self.io_emb(self.grid_io_types[:num_g]).view(1, num_g, 1, -1)

        tokens = (c_emb + r_emb + col_emb + p_emb + io_emb).reshape(bsz, num_g * num_cells, -1)
        return self.drop(self.norm(tokens)), None


class MiniARCGridHead(nn.Module):
    """
    Decodes blackboard B^(t) ∈ R^(B × S × d) into per-cell color logits (B, H*W, num_colors).
    When S == H*W (e.g. S=36 for 6x6), maps slot-to-cell directly, aligning with Spatialist 2D conv!
    """

    def __init__(
        self,
        d_model: int,
        num_slots: int = GRID_SIZE * GRID_SIZE,
        grid_size: int = GRID_SIZE,
        num_colors: int = NUM_COLORS,
    ) -> None:
        super().__init__()
        self.num_cells = grid_size * grid_size
        self.direct_map = num_slots == self.num_cells
        if not self.direct_map:
            self.cell_queries = nn.Parameter(torch.randn(1, self.num_cells, d_model) * 0.02)
            self.cross_attn = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_colors),
        )

    def forward(self, blackboard: torch.Tensor) -> torch.Tensor:
        if self.direct_map:
            cell_states = blackboard
        else:
            q = self.cell_queries.expand(blackboard.shape[0], -1, -1)
            cell_states, _ = self.cross_attn(q, blackboard, blackboard, need_weights=False)
        return self.head(cell_states)  # (B, H*W, C)


def compute_grid_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    """Compute cell-level accuracy and strict exact-grid match rate."""
    preds = logits.argmax(dim=-1)  # (B, H*W)
    cell_acc = float((preds == targets).float().mean().item())
    exact_match = float((preds == targets).all(dim=-1).float().mean().item())
    return {"cell_acc": cell_acc, "exact_match": exact_match}
