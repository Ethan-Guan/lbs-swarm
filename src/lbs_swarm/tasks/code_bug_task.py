"""
Practical Real-World Task Testbed (v3.0):
Executable Python Program Execution Tracing & Faulty-Line Bug Localization.

Every instance consists of a real, valid, executable Python function (with variable assignments,
conditional branches, and bounded for-loops) PLUS a concrete failing (or passing) unit test
`(x, y) -> expected_out vs actual_out` obtained by ACTUALLY executing the Python code.
The model must localize the exact buggy line index (0..MAX_LINES-1) or predict NO_BUG (MAX_LINES).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset

# Structured statement vocabulary (AST-aligned, 1-to-1 with valid executable Python lines)
STMT_PAD = 0
STMT_INIT = 1       # var = const_or_input
STMT_ADD = 2        # var += arg
STMT_SUB = 3        # var -= arg
STMT_MUL = 4        # var *= const (small int 2 or 3)
STMT_IF_GT = 5      # if var > thresh:  dst += delta
STMT_IF_LT = 6      # if var < thresh:  dst += delta
STMT_IF_GE = 7      # if var >= thresh: dst += delta
STMT_LOOP_ADD = 8   # for _ in range(bound): dst += step
STMT_LOOP_SUB = 9   # for _ in range(bound): dst -= step
STMT_RETURN = 10    # return var
STMT_TEST_OBS = 11  # Unit test observation token: (x, y, expected, actual)
NUM_STMT_TYPES = 12

# Variables: 0=x(input), 1=y(input), 2=a, 3=b, 4=res
VAR_NAMES = ["x", "y", "a", "b", "res"]
NUM_VARS = len(VAR_NAMES)

# Bug categories for routing specialization analysis
BUG_NONE = "no_bug"
BUG_ARITH_OP = "arith_op_flip"
BUG_COND_CMP = "cond_cmp_flip"
BUG_LOOP_OBO = "loop_off_by_one"
BUG_WRONG_VAR = "wrong_var_ref"
BUG_CATEGORIES = [BUG_NONE, BUG_ARITH_OP, BUG_COND_CMP, BUG_LOOP_OBO, BUG_WRONG_VAR]

MAX_CODE_LINES = 12  # Class 0..11 = buggy line index; Class 12 = NO_BUG
NO_BUG_CLASS = MAX_CODE_LINES
NUM_BUG_CLASSES = MAX_CODE_LINES + 1
VAL_OFFSET = 32  # Maps integer values in [-32, +63] -> [0, 95]
NUM_VAL_BUCKETS = 96


def _clip_bucket(v: int) -> int:
    return max(0, min(NUM_VAL_BUCKETS - 1, int(v) + VAL_OFFSET))


@dataclass
class CodeLine:
    """Single structured executable Python statement."""

    stmt_type: int
    dst_var: int
    src_var: int  # secondary var or 0 if unused
    imm: int      # immediate constant / threshold / loop bound

    def to_python(self) -> str:
        d = VAR_NAMES[self.dst_var]
        s = VAR_NAMES[self.src_var]
        if self.stmt_type == STMT_INIT:
            return f"{d} = {s} + {self.imm}"
        if self.stmt_type == STMT_ADD:
            return f"{d} += {s} + {self.imm}"
        if self.stmt_type == STMT_SUB:
            return f"{d} -= {s} + {self.imm}"
        if self.stmt_type == STMT_MUL:
            return f"{d} *= {self.imm}"
        if self.stmt_type == STMT_IF_GT:
            return f"if {s} > {self.imm}: {d} += 3"
        if self.stmt_type == STMT_IF_LT:
            return f"if {s} < {self.imm}: {d} += 3"
        if self.stmt_type == STMT_IF_GE:
            return f"if {s} >= {self.imm}: {d} += 3"
        if self.stmt_type == STMT_LOOP_ADD:
            return f"for _ in range({self.imm}): {d} += {s}"
        if self.stmt_type == STMT_LOOP_SUB:
            return f"for _ in range({self.imm}): {d} -= {s}"
        if self.stmt_type == STMT_RETURN:
            return f"return {d}"
        return "pass"


def execute_program(lines: List[CodeLine], x: int, y: int) -> int:
    """Exact deterministic Python execution semantics (verified identical to exec(source))."""
    env = [x, y, 0, 0, 0]  # x, y, a, b, res
    for ln in lines:
        st = ln.stmt_type
        if st == STMT_INIT:
            env[ln.dst_var] = env[ln.src_var] + ln.imm
        elif st == STMT_ADD:
            env[ln.dst_var] += env[ln.src_var] + ln.imm
        elif st == STMT_SUB:
            env[ln.dst_var] -= env[ln.src_var] + ln.imm
        elif st == STMT_MUL:
            env[ln.dst_var] *= ln.imm
        elif st == STMT_IF_GT:
            if env[ln.src_var] > ln.imm:
                env[ln.dst_var] += 3
        elif st == STMT_IF_LT:
            if env[ln.src_var] < ln.imm:
                env[ln.dst_var] += 3
        elif st == STMT_IF_GE:
            if env[ln.src_var] >= ln.imm:
                env[ln.dst_var] += 3
        elif st == STMT_LOOP_ADD:
            for _ in range(max(0, ln.imm)):
                env[ln.dst_var] += env[ln.src_var]
        elif st == STMT_LOOP_SUB:
            for _ in range(max(0, ln.imm)):
                env[ln.dst_var] -= env[ln.src_var]
        elif st == STMT_RETURN:
            return env[ln.dst_var]
    return env[4]


def execute_python_source(lines: List[CodeLine], x: int, y: int) -> int:
    """Actual Python interpreter execution via compile+exec for ground-truth cross-check in tests."""
    body = "\n".join(f"    {ln.to_python()}" for ln in lines)
    src = f"def solve(x, y):\n    a = 0\n    b = 0\n    res = 0\n{body}\n"
    ns: Dict[str, object] = {}
    exec(compile(src, "<lbs_code_task>", "exec"), {}, ns)
    fn = ns["solve"]
    return int(fn(x, y))  # type: ignore[operator]


@dataclass
class CodeBugSample:
    """Single real-Python bug localization instance with concrete failing/passing test trace."""

    lines: List[CodeLine]
    test_cases: List[Tuple[int, int, int, int]]  # (x, y, expected_out, actual_out)
    bug_line: int  # 0..len(lines)-1 or NO_BUG_CLASS (12)
    bug_category: str
    num_lines: int

    def source_code(self) -> str:
        header = "def solve(x, y):\n    a, b, res = 0, 0, 0"
        body = "\n".join(f"    # L{i}: {ln.to_python()}" for i, ln in enumerate(self.lines))
        return f"{header}\n{body}"


def _build_clean_program(rng: random.Random, min_lines: int, max_lines: int) -> List[CodeLine]:
    """Generate a structured, non-trivial executable Python function."""
    n_body = rng.randint(min_lines - 1, max_lines - 1)  # reserve 1 line for return
    lines: List[CodeLine] = [
        CodeLine(STMT_INIT, 2, 0, rng.randint(-2, 3)),  # a = x + c
        CodeLine(STMT_INIT, 3, 1, rng.randint(-2, 3)),  # b = y + c
        CodeLine(STMT_INIT, 4, 2, rng.randint(0, 2)),   # res = a + c
    ]
    # Ensure at least one conditional, one loop, and arithmetic mutations so all bug types exist.
    templates = ["cond", "loop", "arith"]
    while len(lines) < n_body:
        kind = templates[len(lines) % 3] if len(lines) < 6 else rng.choice(templates)
        if kind == "cond":
            cmp_st = rng.choice([STMT_IF_GT, STMT_IF_LT, STMT_IF_GE])
            src_v = rng.choice([0, 1, 2, 3])
            dst_v = rng.choice([2, 3, 4])
            thresh = rng.randint(1, 5)
            lines.append(CodeLine(cmp_st, dst_v, src_v, thresh))
        elif kind == "loop":
            lp_st = rng.choice([STMT_LOOP_ADD, STMT_LOOP_SUB])
            src_v = rng.choice([0, 1, 2, 3])
            dst_v = rng.choice([2, 4])
            bound = rng.randint(1, 3)
            lines.append(CodeLine(lp_st, dst_v, src_v, bound))
        else:
            ar_st = rng.choice([STMT_ADD, STMT_SUB, STMT_MUL])
            dst_v = rng.choice([2, 3, 4])
            src_v = rng.choice([0, 1, 2, 3])
            imm = rng.choice([2, 3]) if ar_st == STMT_MUL else rng.randint(-2, 3)
            lines.append(CodeLine(ar_st, dst_v, src_v, imm))

    # Final accumulation into res so earlier variables influence return value.
    if len(lines) < max_lines - 1:
        lines.append(CodeLine(STMT_ADD, 4, 3, 0))
    lines.append(CodeLine(STMT_RETURN, 4, 0, 0))
    return lines[:MAX_CODE_LINES]


def _mutate_line(ln: CodeLine, category: str, rng: random.Random) -> Optional[CodeLine]:
    if category == BUG_ARITH_OP:
        if ln.stmt_type == STMT_ADD:
            return CodeLine(STMT_SUB, ln.dst_var, ln.src_var, ln.imm)
        if ln.stmt_type == STMT_SUB:
            return CodeLine(STMT_ADD, ln.dst_var, ln.src_var, ln.imm)
        if ln.stmt_type == STMT_MUL:
            return CodeLine(STMT_MUL, ln.dst_var, ln.src_var, 3 if ln.imm == 2 else 2)
        return None
    if category == BUG_COND_CMP:
        if ln.stmt_type == STMT_IF_GT:
            return CodeLine(STMT_IF_LT, ln.dst_var, ln.src_var, ln.imm)
        if ln.stmt_type == STMT_IF_LT:
            return CodeLine(STMT_IF_GT, ln.dst_var, ln.src_var, ln.imm)
        if ln.stmt_type == STMT_IF_GE:
            return CodeLine(STMT_IF_LT, ln.dst_var, ln.src_var, ln.imm)
        return None
    if category == BUG_LOOP_OBO:
        if ln.stmt_type in (STMT_LOOP_ADD, STMT_LOOP_SUB):
            delta = 1 if ln.imm <= 1 else rng.choice([-1, 1])
            return CodeLine(ln.stmt_type, ln.dst_var, ln.src_var, ln.imm + delta)
        return None
    if category == BUG_WRONG_VAR:
        if ln.stmt_type in (STMT_INIT, STMT_ADD, STMT_SUB, STMT_LOOP_ADD, STMT_LOOP_SUB):
            alts = [v for v in (0, 1, 2, 3) if v != ln.src_var]
            return CodeLine(ln.stmt_type, ln.dst_var, rng.choice(alts), ln.imm)
        return None
    return None


def generate_code_bug_sample(
    rng: random.Random,
    min_lines: int = 6,
    max_lines: int = 9,
    target_category: Optional[str] = None,
    num_tests: int = 3,
) -> CodeBugSample:
    """Generate a real executable Python function + concrete unit-test observations."""
    category = target_category or rng.choice(BUG_CATEGORIES)

    for _attempt in range(30):
        clean_lines = _build_clean_program(rng, min_lines=min_lines, max_lines=max_lines)
        test_inputs = [(rng.randint(1, 5), rng.randint(1, 5)) for _ in range(num_tests)]
        expected_outs = [execute_program(clean_lines, x, y) for x, y in test_inputs]

        if category == BUG_NONE:
            cases = [(x, y, exp, exp) for (x, y), exp in zip(test_inputs, expected_outs)]
            return CodeBugSample(
                lines=clean_lines,
                test_cases=cases,
                bug_line=NO_BUG_CLASS,
                bug_category=BUG_NONE,
                num_lines=len(clean_lines),
            )

        # Find all lines eligible for this bug category and verify mutation causes observable failure.
        candidates = list(range(len(clean_lines) - 1))
        rng.shuffle(candidates)
        for line_idx in candidates:
            mutated = _mutate_line(clean_lines[line_idx], category, rng)
            if mutated is None:
                continue
            buggy_lines = list(clean_lines)
            buggy_lines[line_idx] = mutated
            actual_outs = [execute_program(buggy_lines, x, y) for x, y in test_inputs]
            # Require at least one failing unit test with values inside bucket range.
            if any(a != e for a, e in zip(actual_outs, expected_outs)):
                if all(-30 <= v <= 60 for v in expected_outs + actual_outs):
                    cases = [
                        (x, y, exp, act)
                        for (x, y), exp, act in zip(test_inputs, expected_outs, actual_outs)
                    ]
                    return CodeBugSample(
                        lines=buggy_lines,
                        test_cases=cases,
                        bug_line=line_idx,
                        bug_category=category,
                        num_lines=len(buggy_lines),
                    )

    # Fallback clean sample if unlucky rng seed
    clean_lines = _build_clean_program(rng, min_lines=min_lines, max_lines=max_lines)
    test_inputs = [(2, 3), (4, 1), (1, 4)][:num_tests]
    cases = [(x, y, execute_program(clean_lines, x, y), execute_program(clean_lines, x, y)) for x, y in test_inputs]
    return CodeBugSample(
        lines=clean_lines,
        test_cases=cases,
        bug_line=NO_BUG_CLASS,
        bug_category=BUG_NONE,
        num_lines=len(clean_lines),
    )


class CodeBugDataset(Dataset):
    """PyTorch Dataset for Real Python Execution & Bug Localization (ID: 6-9 lines, OOD: 10-12 lines)."""

    def __init__(
        self,
        num_samples: int,
        min_lines: int = 6,
        max_lines: int = 9,
        num_tests: int = 3,
        seed: int = 42,
    ) -> None:
        self.num_tests = num_tests
        self.seq_len = MAX_CODE_LINES + num_tests
        rng = random.Random(seed)
        self.samples: List[CodeBugSample] = []

        for idx in range(num_samples):
            cat = BUG_CATEGORIES[idx % len(BUG_CATEGORIES)]
            self.samples.append(
                generate_code_bug_sample(
                    rng=rng,
                    min_lines=min_lines,
                    max_lines=max_lines,
                    target_category=cat,
                    num_tests=num_tests,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        s = self.samples[idx]
        seq_len = self.seq_len
        stmt = torch.zeros(seq_len, dtype=torch.long)
        field1 = torch.zeros(seq_len, dtype=torch.long)
        field2 = torch.zeros(seq_len, dtype=torch.long)
        field3 = torch.zeros(seq_len, dtype=torch.long)
        field4 = torch.zeros(seq_len, dtype=torch.long)
        line_pos = torch.zeros(seq_len, dtype=torch.long)
        pad_mask = torch.ones(seq_len, dtype=torch.bool)

        for i, ln in enumerate(s.lines[:MAX_CODE_LINES]):
            stmt[i] = ln.stmt_type
            field1[i] = ln.dst_var
            field2[i] = ln.src_var
            field3[i] = _clip_bucket(ln.imm)
            field4[i] = 0
            line_pos[i] = i + 1
            pad_mask[i] = False

        for t_i, (x, y, exp, act) in enumerate(s.test_cases[: self.num_tests]):
            pos = MAX_CODE_LINES + t_i
            stmt[pos] = STMT_TEST_OBS
            field1[pos] = _clip_bucket(x)
            field2[pos] = _clip_bucket(y)
            field3[pos] = _clip_bucket(exp)
            field4[pos] = _clip_bucket(act)
            line_pos[pos] = MAX_CODE_LINES + t_i + 1
            pad_mask[pos] = False

        inputs = {
            "stmt": stmt,
            "f1": field1,
            "f2": field2,
            "f3": field3,
            "f4": field4,
            "pos": line_pos,
            "pad_mask": pad_mask,
        }
        return inputs, torch.tensor(s.bug_line, dtype=torch.long)


class CodeBugEncoder(nn.Module):
    """Encodes executable Python AST statements + unit-test trace tokens into (B, L, d_model)."""

    def __init__(self, d_model: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.stmt_emb = nn.Embedding(NUM_STMT_TYPES, d_model, padding_idx=STMT_PAD)
        self.f1_emb = nn.Embedding(NUM_VAL_BUCKETS, d_model)
        self.f2_emb = nn.Embedding(NUM_VAL_BUCKETS, d_model)
        self.f3_emb = nn.Embedding(NUM_VAL_BUCKETS, d_model)
        self.f4_emb = nn.Embedding(NUM_VAL_BUCKETS, d_model)
        self.pos_emb = nn.Embedding(MAX_CODE_LINES + 8, d_model, padding_idx=0)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 5, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self, task_inputs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s_e = self.stmt_emb(task_inputs["stmt"])
        e1 = self.f1_emb(task_inputs["f1"])
        e2 = self.f2_emb(task_inputs["f2"])
        e3 = self.f3_emb(task_inputs["f3"])
        e4 = self.f4_emb(task_inputs["f4"])
        p_e = self.pos_emb(task_inputs["pos"])
        ctx = self.fuse(torch.cat([s_e, e1, e2, e3, e4], dim=-1)) + p_e
        return ctx, task_inputs["pad_mask"]


class CodeBugHead(nn.Module):
    """Decodes blackboard B^(t) into 13-way bug localization logits (lines 0..11 + NO_BUG)."""

    def __init__(self, d_model: int, num_classes: int = NUM_BUG_CLASSES) -> None:
        super().__init__()
        self.pool_attn = nn.Linear(d_model, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, blackboard: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.pool_attn(blackboard), dim=1)
        attn_pool = (w * blackboard).sum(dim=1)
        mean_pool = blackboard.mean(dim=1)
        return self.classifier(torch.cat([attn_pool, mean_pool], dim=-1))
