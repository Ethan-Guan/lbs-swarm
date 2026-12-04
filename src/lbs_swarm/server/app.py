"""Deployable FastAPI Observatory server for Native LBS-Swarm with live UI & LOO fault injection."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lbs_swarm.core import NativeSwarmModel, SwarmConfig, count_parameters
from lbs_swarm.tasks.code_bug_task import (
    BUG_CATEGORIES,
    MAX_CODE_LINES,
    NO_BUG_CLASS,
    STMT_TEST_OBS,
    CodeBugEncoder,
    CodeBugHead,
    _clip_bucket,
    generate_code_bug_sample,
)
from lbs_swarm.tasks.mini_arc import (
    ATOMIC_RULES,
    GRID_SIZE,
    OOD_COMBO_RULES,
    TRAIN_COMBO_RULES,
    generate_mini_arc_sample,
)
from lbs_swarm.tasks.multihop_logic import (
    LOGIC_LABELS,
    REL_FACT_FALSE,
    REL_FACT_TRUE,
    REL_IMPLIES,
    REL_NEG_IMPLIES,
    REL_QUERY,
    generate_logic_sample,
)
from lbs_swarm.training.trainer import build_task_suite, select_device

BASE_DIR = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="LBS-Swarm Observatory",
    version="0.2.2",
    description="Pure Native Latent-Blackboard Heterogeneous Swarm interactive observatory & fault-injection API.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _format_triple_readable(rel: int, a1: int, a2: int) -> Dict[str, Any]:
    if rel == REL_FACT_TRUE:
        return {"type": "FACT_TRUE", "text": f"E{a1} = TRUE", "raw": [rel, a1, a2]}
    if rel == REL_FACT_FALSE:
        return {"type": "FACT_FALSE", "text": f"E{a1} = FALSE", "raw": [rel, a1, a2]}
    if rel == REL_IMPLIES:
        return {"type": "IMPLIES", "text": f"E{a1} → E{a2}", "raw": [rel, a1, a2]}
    if rel == REL_NEG_IMPLIES:
        return {"type": "NEG_IMPLIES", "text": f"E{a1} ↛ E{a2}", "raw": [rel, a1, a2]}
    if rel == REL_QUERY:
        return {"type": "QUERY", "text": f"? Status(E{a1})", "raw": [rel, a1, a2]}
    return {"type": "PAD", "text": "PAD", "raw": [rel, a1, a2]}


class _ModelRegistry:
    """Lazy model loader that auto-detects d_model & architecture from newest trained checkpoint."""

    def __init__(self) -> None:
        self.device = select_device()
        self.models: Dict[str, NativeSwarmModel] = {}
        self.meta: Dict[str, Dict[str, Any]] = {}
        self._ckpt_dir = BASE_DIR / "checkpoints"

    def reload(self) -> Dict[str, Any]:
        self.models.clear()
        self.meta.clear()
        for task in ("logic", "mini_arc", "code_bug"):
            self.get(task)
        return self.summary()

    def summary(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "models": self.meta,
        }

    def get(self, task: str) -> NativeSwarmModel:
        if task not in self.models:
            loaded_ckpt: Optional[str] = None
            d_model = 96
            num_heads = 4
            num_steps = 4
            state_dict = None

            if task == "code_bug":
                d_model = 112
                ckpt_path = self._ckpt_dir / "code_bug_v3_mps.pt"
                if ckpt_path.exists():
                    payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                    d_model = int(payload.get("d_model", 112))
                    state_dict = payload["state_dict"]
                    loaded_ckpt = ckpt_path.name
                cfg = SwarmConfig(
                    d_model=d_model,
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
                swarm = NativeSwarmModel(
                    config=cfg,
                    encoder=CodeBugEncoder(d_model=d_model, dropout=0.05),
                    head=CodeBugHead(d_model=d_model),
                )
                if state_dict is not None:
                    swarm.load_state_dict(state_dict, strict=True)
            else:
                for suffix in ("v22_full", "v22", "v21"):
                    ckpt_path = self._ckpt_dir / f"{task}_m5_{suffix}.pt"
                    if ckpt_path.exists():
                        try:
                            payload = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                            m_cfg = payload.get("config", {}).get("model", {})
                            cand_d = int(m_cfg.get("d_model", 96))
                            cand_h = int(m_cfg.get("num_heads", 4))
                            cand_t = int(m_cfg.get("num_steps_train", 4))
                            cand_swarm, _, _ = build_task_suite(
                                task=task, d_model=cand_d, num_heads=cand_h, num_steps=cand_t
                            )
                            cand_swarm.load_state_dict(payload["state_dict"], strict=True)
                            d_model, num_heads, num_steps = cand_d, cand_h, cand_t
                            state_dict = payload["state_dict"]
                            loaded_ckpt = ckpt_path.name
                            swarm = cand_swarm
                            break
                        except RuntimeError:
                            continue

                if state_dict is None:
                    swarm, _, _ = build_task_suite(
                        task=task, d_model=d_model, num_heads=num_heads, num_steps=num_steps
                    )

            swarm = swarm.to(self.device).eval()
            self.models[task] = swarm
            self.meta[task] = {
                "checkpoint": loaded_ckpt or "untrained (random init)",
                "d_model": d_model,
                "num_params": count_parameters(swarm),
                "agents": list(swarm.agent_names),
                "dynamic_routing": bool(swarm.router is not None),
            }
        return self.models[task]


registry = _ModelRegistry()


class LogicSolveRequest(BaseModel):
    triples: Optional[List[List[int]]] = Field(
        default=None,
        description="Optional list of [rel_type, arg1, arg2] triples; if omitted, generates a sample.",
    )
    min_hops: int = Field(default=3, ge=2, le=8)
    max_hops: int = Field(default=6, ge=2, le=8)
    num_steps: int = Field(default=6, ge=1, le=12)
    mask_agent_id: Optional[int] = Field(default=None, ge=0, le=3)
    early_stop: bool = False
    seed: int = 42


class MiniARCSolveRequest(BaseModel):
    ood: bool = False
    num_steps: int = Field(default=6, ge=1, le=12)
    mask_agent_id: Optional[int] = Field(default=None, ge=0, le=3)
    early_stop: bool = False
    seed: int = 42


class CodeBugSolveRequest(BaseModel):
    ood: bool = False
    category: Optional[str] = Field(
        default=None,
        description="Optional bug category (no_bug, arith_op_flip, cond_cmp_flip, loop_off_by_one, wrong_var_ref)",
    )
    num_steps: int = Field(default=6, ge=1, le=12)
    mask_agent_id: Optional[int] = Field(default=None, ge=0, le=5)
    early_stop: bool = False
    seed: int = 42


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "device": str(registry.device),
        "loaded_tasks": list(registry.models.keys()),
        "meta": registry.meta,
    }


@app.get("/v1/swarm/models")
def list_models() -> Dict[str, Any]:
    for task in ("logic", "mini_arc", "code_bug"):
        registry.get(task)
    return registry.summary()


@app.post("/v1/swarm/reload")
def reload_models() -> Dict[str, Any]:
    return registry.reload()


@app.get("/v1/swarm/benchmarks")
def get_benchmarks() -> Dict[str, Any]:
    """Return all saved ablation JSON files from results/ for live leaderboard visualization."""
    results_dir = BASE_DIR / "results"
    reports: Dict[str, Any] = {}
    if results_dir.exists():
        for path in sorted(results_dir.glob("*_ablation.json")):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    reports[path.stem] = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
    return {"reports": reports}


@app.post("/v1/swarm/logic/solve")
def solve_logic(req: LogicSolveRequest) -> Dict[str, Any]:
    model = registry.get("logic")
    device = registry.device

    if req.triples is None:
        rng = random.Random(req.seed)
        sample = generate_logic_sample(
            rng=rng,
            num_entities=18,
            min_hops=req.min_hops,
            max_hops=max(req.min_hops, req.max_hops),
        )
        triples = sample.triples
        ground_truth = LOGIC_LABELS[sample.label]
        hop_depth = sample.hop_depth
        query_entity = sample.query_entity
    else:
        triples = [(int(t[0]), int(t[1]), int(t[2])) for t in req.triples]
        ground_truth = None
        hop_depth = None
        query_entity = None

    max_len = 32
    rels = torch.zeros(1, max_len, dtype=torch.long, device=device)
    arg1 = torch.zeros(1, max_len, dtype=torch.long, device=device)
    arg2 = torch.zeros(1, max_len, dtype=torch.long, device=device)
    pad_mask = torch.ones(1, max_len, dtype=torch.bool, device=device)
    for i, (r, a1, a2) in enumerate(triples[:max_len]):
        rels[0, i] = r
        arg1[0, i] = a1
        arg2[0, i] = a2
        pad_mask[0, i] = False

    inputs = {"rel": rels, "arg1": arg1, "arg2": arg2, "pad_mask": pad_mask}

    def decode_logic(logits: torch.Tensor) -> Dict[str, Any]:
        probs = torch.softmax(logits[0], dim=-1).cpu().tolist()
        pred_idx = int(logits[0].argmax(dim=-1).item())
        return {
            "label": LOGIC_LABELS[pred_idx],
            "probs": {LOGIC_LABELS[i]: round(probs[i], 4) for i in range(3)},
        }

    with torch.no_grad():
        out = model(
            inputs,
            num_steps=req.num_steps,
            mask_agent_id=req.mask_agent_id,
            early_stop=req.early_stop,
            return_trace=True,
            decode_fn=decode_logic,
        )

    final_pred = decode_logic(out.final_logits)
    return {
        "task": "logic",
        "checkpoint": registry.meta["logic"]["checkpoint"],
        "num_params": count_parameters(model),
        "steps_executed": out.steps_executed,
        "masked_agent": model.agent_names[req.mask_agent_id] if req.mask_agent_id is not None else None,
        "hop_depth": hop_depth,
        "query_entity": query_entity,
        "rules_readable": [_format_triple_readable(r, a1, a2) for r, a1, a2 in triples],
        "ground_truth": ground_truth,
        "is_correct": (final_pred["label"] == ground_truth) if ground_truth is not None else None,
        "final_prediction": final_pred,
        "trace": [asdict(s) for s in out.trace],
    }


@app.post("/v1/swarm/mini_arc/solve")
def solve_mini_arc(req: MiniARCSolveRequest) -> Dict[str, Any]:
    model = registry.get("mini_arc")
    device = registry.device

    rng = random.Random(req.seed)
    if req.ood:
        pool = list(OOD_COMBO_RULES)
    else:
        pool = [(k,) for k in ATOMIC_RULES.keys()] + list(TRAIN_COMBO_RULES)
    sample = generate_mini_arc_sample(rng=rng, rule_pool=pool, num_demos=2, grid_size=GRID_SIZE)

    grids = []
    for d_in, d_out in zip(sample.demo_inputs, sample.demo_outputs):
        grids.append(d_in)
        grids.append(d_out)
    grids.append(sample.query_input)
    grids_t = (
        torch.from_numpy(np.stack(grids, axis=0))
        .to(dtype=torch.long, device=device)
        .unsqueeze(0)
    )

    def decode_grid(logits: torch.Tensor) -> List[List[int]]:
        return logits[0].argmax(dim=-1).view(GRID_SIZE, GRID_SIZE).cpu().tolist()

    with torch.no_grad():
        out = model(
            {"grids": grids_t},
            num_steps=req.num_steps,
            mask_agent_id=req.mask_agent_id,
            early_stop=req.early_stop,
            return_trace=True,
            decode_fn=decode_grid,
        )

    final_grid = decode_grid(out.final_logits)
    gt_arr = sample.query_output
    pred_arr = np.array(final_grid, dtype=np.int64)
    cell_acc = float((pred_arr == gt_arr).mean())
    exact_match = bool(np.array_equal(pred_arr, gt_arr))

    return {
        "task": "mini_arc",
        "checkpoint": registry.meta["mini_arc"]["checkpoint"],
        "num_params": count_parameters(model),
        "rules": list(sample.rule_names),
        "ood": req.ood,
        "steps_executed": out.steps_executed,
        "masked_agent": model.agent_names[req.mask_agent_id] if req.mask_agent_id is not None else None,
        "demos": [
            {"input": d_in.tolist(), "output": d_out.tolist()}
            for d_in, d_out in zip(sample.demo_inputs, sample.demo_outputs)
        ],
        "query_input": sample.query_input.tolist(),
        "ground_truth": gt_arr.tolist(),
        "final_prediction": final_grid,
        "cell_acc": round(cell_acc, 4),
        "exact_match": exact_match,
        "trace": [asdict(s) for s in out.trace],
    }


@app.post("/v1/swarm/code_bug/solve")
def solve_code_bug(req: CodeBugSolveRequest) -> Dict[str, Any]:
    model = registry.get("code_bug")
    device = registry.device

    rng = random.Random(req.seed)
    min_l, max_l = (10, 12) if req.ood else (6, 9)
    cat = req.category if req.category in BUG_CATEGORIES else None
    sample = generate_code_bug_sample(
        rng=rng, min_lines=min_l, max_lines=max_l, target_category=cat, num_tests=3
    )

    seq_len = MAX_CODE_LINES + 3
    stmt = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    f1 = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    f2 = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    f3 = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    f4 = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    pos = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    pad_mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)

    for i, ln in enumerate(sample.lines[:MAX_CODE_LINES]):
        stmt[0, i] = ln.stmt_type
        f1[0, i] = ln.dst_var
        f2[0, i] = ln.src_var
        f3[0, i] = _clip_bucket(ln.imm)
        pos[0, i] = i + 1
        pad_mask[0, i] = False

    for t_i, (x, y, exp, act) in enumerate(sample.test_cases[:3]):
        p = MAX_CODE_LINES + t_i
        stmt[0, p] = STMT_TEST_OBS
        f1[0, p] = _clip_bucket(x)
        f2[0, p] = _clip_bucket(y)
        f3[0, p] = _clip_bucket(exp)
        f4[0, p] = _clip_bucket(act)
        pos[0, p] = MAX_CODE_LINES + t_i + 1
        pad_mask[0, p] = False

    inputs = {"stmt": stmt, "f1": f1, "f2": f2, "f3": f3, "f4": f4, "pos": pos, "pad_mask": pad_mask}

    def decode_code(logits: torch.Tensor) -> Dict[str, Any]:
        probs = torch.softmax(logits[0], dim=-1).cpu().tolist()
        pred_line = int(logits[0].argmax(dim=-1).item())
        return {
            "pred_line": pred_line,
            "pred_label": "NO_BUG" if pred_line == NO_BUG_CLASS else f"Line {pred_line}",
            "line_probs": [round(p, 4) for p in probs],
        }

    with torch.no_grad():
        out = model(
            inputs,
            num_steps=req.num_steps,
            mask_agent_id=req.mask_agent_id,
            early_stop=req.early_stop,
            return_trace=True,
            decode_fn=decode_code,
        )

    final_pred = decode_code(out.final_logits)
    router_probs = (
        {name: round(val, 4) for name, val in zip(model.agent_names, out.router_probs[0].cpu().tolist())}
        if out.router_probs is not None
        else {}
    )
    active_team = (
        [name for name, v in zip(model.agent_names, out.team_mask[0].cpu().tolist()) if v > 0.5]
        if out.team_mask is not None
        else list(model.agent_names)
    )

    return {
        "task": "code_bug",
        "checkpoint": registry.meta["code_bug"]["checkpoint"],
        "num_params": count_parameters(model),
        "steps_executed": out.steps_executed,
        "masked_agent": model.agent_names[req.mask_agent_id] if req.mask_agent_id is not None else None,
        "bug_category": sample.bug_category,
        "ood": req.ood,
        "code_lines": [ln.to_python() for ln in sample.lines],
        "test_cases": [
            {"x": x, "y": y, "expected": exp, "actual": act, "passed": exp == act}
            for x, y, exp, act in sample.test_cases
        ],
        "ground_truth_line": sample.bug_line,
        "ground_truth_label": "NO_BUG" if sample.bug_line == NO_BUG_CLASS else f"Line {sample.bug_line}",
        "is_correct": final_pred["pred_line"] == sample.bug_line,
        "final_prediction": final_pred,
        "router_probs": router_probs,
        "active_team": active_team,
        "trace": [asdict(s) for s in out.trace],
    }
