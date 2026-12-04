"""Testbed 1: Procedural Multi-Hop Symbolic Deduction & Contradiction Verification with OOD depth."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Statement relation types (0 = PAD)
REL_PAD = 0
REL_FACT_TRUE = 1
REL_FACT_FALSE = 2
REL_IMPLIES = 3  # u -> v (if u is TRUE, v is TRUE)
REL_NEG_IMPLIES = 4  # u -> NOT v (if u is TRUE, v is FALSE)
REL_QUERY = 5  # query(target)
NUM_REL_TYPES = 6

# Target labels
LABEL_FALSE = 0
LABEL_TRUE = 1
LABEL_CONTRADICTION = 2
LOGIC_LABELS = {
    LABEL_FALSE: "FALSE",
    LABEL_TRUE: "TRUE",
    LABEL_CONTRADICTION: "CONTRADICTION",
}


@dataclass
class MultiHopLogicSample:
    """Single symbolic logic reasoning instance."""

    triples: List[Tuple[int, int, int]]  # (rel_type, arg1, arg2)
    label: int  # 0=FALSE, 1=TRUE, 2=CONTRADICTION
    hop_depth: int
    query_entity: int
    num_entities: int


def solve_logic_graph(
    triples: List[Tuple[int, int, int]],
    query_entity: int,
) -> Tuple[int, Set[int], Set[int]]:
    """
    Exact fixed-point forward chaining verifier for symbolic implication + negation rules.

    Returns:
        (label, true_entities, false_entities)
    """
    true_set: Set[int] = set()
    false_set: Set[int] = set()
    pos_edges: List[Tuple[int, int]] = []
    neg_edges: List[Tuple[int, int]] = []

    for rel, a, b in triples:
        if rel == REL_FACT_TRUE:
            true_set.add(a)
        elif rel == REL_FACT_FALSE:
            false_set.add(a)
        elif rel == REL_IMPLIES:
            pos_edges.append((a, b))
        elif rel == REL_NEG_IMPLIES:
            neg_edges.append((a, b))

    changed = True
    while changed:
        changed = False
        for u, v in pos_edges:
            if u in true_set and v not in true_set:
                true_set.add(v)
                changed = True
        for u, v in neg_edges:
            if u in true_set and v not in false_set:
                false_set.add(v)
                changed = True

    is_t = query_entity in true_set
    is_f = query_entity in false_set
    if is_t and is_f:
        label = LABEL_CONTRADICTION
    elif is_t:
        label = LABEL_TRUE
    else:
        label = LABEL_FALSE
    return label, true_set, false_set


def generate_logic_sample(
    rng: random.Random,
    num_entities: int = 16,
    min_hops: int = 2,
    max_hops: int = 4,
    num_distractors: int = 6,
    target_label: Optional[int] = None,
) -> MultiHopLogicSample:
    """
    Generate a balanced, non-trivial multi-hop reasoning graph with exact hop depth and distractors.
    Shuffles all rules to eliminate positional shortcuts.
    """
    if target_label is None:
        target_label = rng.choice([LABEL_FALSE, LABEL_TRUE, LABEL_CONTRADICTION])

    hop_depth = rng.randint(min_hops, max_hops)
    # Need at least hop_depth + 1 nodes on primary chain; keep margin for secondary & distractors.
    effective_entities = max(num_entities, hop_depth + 4)
    nodes = list(range(1, effective_entities + 1))  # 1-indexed; 0 reserved for PAD/unused
    rng.shuffle(nodes)

    chain = nodes[: hop_depth + 1]
    query_entity = chain[-1]
    remaining = nodes[hop_depth + 1 :]

    triples: List[Tuple[int, int, int]] = []

    if target_label == LABEL_TRUE:
        # Root axiom -> h-hop positive chain -> query_entity
        triples.append((REL_FACT_TRUE, chain[0], 0))
        for i in range(hop_depth):
            triples.append((REL_IMPLIES, chain[i], chain[i + 1]))

    elif target_label == LABEL_FALSE:
        # Either broken chain (root is FALSE / unasserted) or ends in a NEG_IMPLIES to query_entity.
        variant = rng.choice(["broken_chain", "negated_chain"])
        if variant == "broken_chain":
            triples.append((REL_FACT_FALSE, chain[0], 0))
            for i in range(hop_depth):
                triples.append((REL_IMPLIES, chain[i], chain[i + 1]))
        else:
            triples.append((REL_FACT_TRUE, chain[0], 0))
            for i in range(hop_depth - 1):
                triples.append((REL_IMPLIES, chain[i], chain[i + 1]))
            triples.append((REL_NEG_IMPLIES, chain[hop_depth - 1], query_entity))

    else:  # LABEL_CONTRADICTION
        # Primary positive chain proves query_entity TRUE; secondary path proves query_entity FALSE.
        triples.append((REL_FACT_TRUE, chain[0], 0))
        for i in range(hop_depth):
            triples.append((REL_IMPLIES, chain[i], chain[i + 1]))

        if len(remaining) >= 2 and rng.random() < 0.75:
            # Multi-hop negative branch from an independent TRUE root.
            neg_len = rng.randint(1, min(len(remaining), max(1, hop_depth - 1)))
            neg_chain = remaining[:neg_len]
            remaining = remaining[neg_len:]
            triples.append((REL_FACT_TRUE, neg_chain[0], 0))
            for i in range(neg_len - 1):
                triples.append((REL_IMPLIES, neg_chain[i], neg_chain[i + 1]))
            triples.append((REL_NEG_IMPLIES, neg_chain[-1], query_entity))
        else:
            # Direct negation conflict at the end of the positive chain.
            triples.append((REL_FACT_FALSE, query_entity, 0))

    # Add realistic distractor edges that do NOT corrupt the intended label of query_entity.
    candidate_pool = nodes[:]
    attempts = 0
    added = 0
    while added < num_distractors and attempts < num_distractors * 5:
        attempts += 1
        u = rng.choice(candidate_pool)
        v = rng.choice(candidate_pool)
        if u == v or v == query_entity:
            continue
        rel = rng.choice([REL_IMPLIES, REL_NEG_IMPLIES])
        cand = (rel, u, v)
        if cand in triples:
            continue
        test_triples = triples + [cand]
        lbl, _, _ = solve_logic_graph(test_triples, query_entity)
        if lbl == target_label:
            triples = test_triples
            added += 1

    rng.shuffle(triples)
    triples.append((REL_QUERY, query_entity, 0))

    verified_label, _, _ = solve_logic_graph(triples, query_entity)
    assert verified_label == target_label, f"Label mismatch: {verified_label} != {target_label}"

    return MultiHopLogicSample(
        triples=triples,
        label=verified_label,
        hop_depth=hop_depth,
        query_entity=query_entity,
        num_entities=effective_entities,
    )


class MultiHopLogicDataset(Dataset):
    """PyTorch Dataset for Multi-Hop Symbolic Logic (supports ID and OOD depth splits)."""

    def __init__(
        self,
        num_samples: int,
        num_entities: int = 16,
        min_hops: int = 2,
        max_hops: int = 4,
        num_distractors: int = 6,
        max_seq_len: int = 32,
        seed: int = 42,
    ) -> None:
        self.num_entities = max(num_entities, max_hops + 4)
        self.max_seq_len = max_seq_len
        rng = random.Random(seed)
        self.samples: List[MultiHopLogicSample] = []

        for idx in range(num_samples):
            lbl = idx % 3  # Strictly balanced classes
            sample = generate_logic_sample(
                rng=rng,
                num_entities=self.num_entities,
                min_hops=min_hops,
                max_hops=max_hops,
                num_distractors=num_distractors,
                target_label=lbl,
            )
            self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        sample = self.samples[idx]
        seq_len = self.max_seq_len
        rels = torch.zeros(seq_len, dtype=torch.long)
        arg1 = torch.zeros(seq_len, dtype=torch.long)
        arg2 = torch.zeros(seq_len, dtype=torch.long)
        pad_mask = torch.ones(seq_len, dtype=torch.bool)  # True = padded

        triples = sample.triples[:seq_len]
        for i, (r, a1, a2) in enumerate(triples):
            rels[i] = r
            arg1[i] = a1
            arg2[i] = a2
            pad_mask[i] = False

        inputs = {
            "rel": rels,
            "arg1": arg1,
            "arg2": arg2,
            "pad_mask": pad_mask,
        }
        return inputs, torch.tensor(sample.label, dtype=torch.long)


class LogicRuleEncoder(nn.Module):
    """Encodes symbolic statement triples (rel, arg1, arg2) into context embeddings (B, L, d)."""

    def __init__(self, num_entities: int, d_model: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.rel_emb = nn.Embedding(NUM_REL_TYPES, d_model, padding_idx=REL_PAD)
        self.ent_emb = nn.Embedding(num_entities + 1, d_model, padding_idx=0)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self, task_inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        rel = self.rel_emb(task_inputs["rel"])
        a1 = self.ent_emb(task_inputs["arg1"])
        a2 = self.ent_emb(task_inputs["arg2"])
        ctx = self.fuse(torch.cat([rel, a1, a2], dim=-1))
        return ctx, task_inputs["pad_mask"]


class LogicClassificationHead(nn.Module):
    """Attention-pools blackboard slots B^(t) ∈ R^(B × S × d) to 3-class logical truth logits."""

    def __init__(self, d_model: int, num_classes: int = 3) -> None:
        super().__init__()
        self.pool_attn = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, blackboard: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.pool_attn(blackboard), dim=1)  # (B, S, 1)
        attn_pool = (weights * blackboard).sum(dim=1)  # (B, d)
        mean_pool = blackboard.mean(dim=1)  # (B, d)
        return self.classifier(torch.cat([attn_pool, mean_pool], dim=-1))
