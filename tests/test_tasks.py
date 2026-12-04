"""Unit tests for Dual Verifiable Testbeds: MultiHopLogic and MiniARC."""

from __future__ import annotations

import numpy as np

from lbs_swarm.tasks.mini_arc import (
    ATOMIC_RULES,
    OOD_COMBO_RULES,
    TRAIN_COMBO_RULES,
    MiniARCDataset,
    apply_rule_sequence,
)
from lbs_swarm.tasks.multihop_logic import (
    LABEL_CONTRADICTION,
    LABEL_FALSE,
    LABEL_TRUE,
    MultiHopLogicDataset,
    solve_logic_graph,
)


def test_multihop_logic_balance_and_ood_depths() -> None:
    ds_id = MultiHopLogicDataset(num_samples=90, min_hops=2, max_hops=4, seed=10)
    ds_ood = MultiHopLogicDataset(num_samples=90, min_hops=5, max_hops=8, seed=11)

    labels_id = [s.label for s in ds_id.samples]
    assert labels_id.count(LABEL_FALSE) == 30
    assert labels_id.count(LABEL_TRUE) == 30
    assert labels_id.count(LABEL_CONTRADICTION) == 30

    for s in ds_id.samples:
        assert 2 <= s.hop_depth <= 4
        lbl, _, _ = solve_logic_graph(s.triples, s.query_entity)
        assert lbl == s.label

    for s in ds_ood.samples:
        assert 5 <= s.hop_depth <= 8
        lbl, _, _ = solve_logic_graph(s.triples, s.query_entity)
        assert lbl == s.label


def test_mini_arc_disjoint_ood_compositions_and_rules() -> None:
    # Train combo rules and OOD combo rules must be strictly disjoint.
    assert set(TRAIN_COMBO_RULES).isdisjoint(set(OOD_COMBO_RULES))

    ds_train = MiniARCDataset(num_samples=40, split="train", seed=20)
    ds_ood = MiniARCDataset(num_samples=40, split="ood_comp", seed=21)

    for s in ds_train.samples:
        assert s.query_input.shape == (6, 6)
        assert s.query_output.shape == (6, 6)
        recomputed = apply_rule_sequence(s.query_input, s.rule_names)
        assert np.array_equal(recomputed, s.query_output)

    for s in ds_ood.samples:
        assert s.rule_names in OOD_COMBO_RULES
        assert len(s.rule_names) == 2
        recomputed = apply_rule_sequence(s.query_input, s.rule_names)
        assert np.array_equal(recomputed, s.query_output)

    # Sanity check atomic rules on a simple grid.
    g = np.zeros((6, 6), dtype=np.int64)
    g[0, 0] = 2
    g[1, 0] = 3
    grav = ATOMIC_RULES["gravity_down"](g)
    assert grav[4, 0] == 2 and grav[5, 0] == 3 and grav[0, 0] == 0
