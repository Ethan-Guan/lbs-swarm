"""Smoke tests for FastAPI inference & observability endpoints."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("fastapi")

from lbs_swarm.server.app import (
    CodeBugSolveRequest,
    LogicSolveRequest,
    MiniARCSolveRequest,
    get_benchmarks,
    health,
    list_models,
    solve_code_bug,
    solve_logic,
    solve_mini_arc,
)


def test_health_and_dual_endpoints() -> None:
    torch.manual_seed(42)
    h = health()
    assert h["status"] == "ok"

    models_info = list_models()
    assert "logic" in models_info["models"]
    assert "mini_arc" in models_info["models"]
    assert "code_bug" in models_info["models"]

    bench = get_benchmarks()
    assert isinstance(bench["reports"], dict)

    res_logic = solve_logic(LogicSolveRequest(num_steps=3, mask_agent_id=1, seed=7))
    assert res_logic["steps_executed"] == 3
    assert res_logic["masked_agent"] == "Formalizer"
    assert len(res_logic["rules_readable"]) > 0
    assert len(res_logic["trace"]) == 3
    assert res_logic["trace"][0]["bid_weights"][1] == 0.0

    res_arc = solve_mini_arc(MiniARCSolveRequest(ood=True, num_steps=3, seed=9))
    assert res_arc["steps_executed"] == 3
    assert len(res_arc["demos"]) == 2
    assert len(res_arc["final_prediction"]) == 6
    assert len(res_arc["final_prediction"][0]) == 6
    assert len(res_arc["trace"]) == 3

    res_code = solve_code_bug(CodeBugSolveRequest(category="loop_off_by_one", num_steps=4, mask_agent_id=4, seed=11))
    assert res_code["steps_executed"] == 4
    assert res_code["masked_agent"] == "Memory"
    assert len(res_code["active_team"]) == 4
    assert len(res_code["code_lines"]) >= 6
    assert res_code["trace"][0]["bid_weights"][4] == 0.0
