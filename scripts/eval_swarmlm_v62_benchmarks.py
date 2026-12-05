#!/usr/bin/env python3
"""
SwarmLM v6.2 Authoritative Benchmark Evaluator:
  Suite A: Infinite-Horizon Long-Book Streaming (PG-19 / WikiText-103) at 4K / 16K / 64K horizons
           with Carry vs ColdReset vs ShuffledBoard causal controls, Boundary Chunk-0 PPL,
           Surprise Clock wake rate, and 64K-token norm-drift audit.
  Suite B: Zero-Shot Downstream LM Benchmarks (exact EleutherAI lm-eval log-likelihood protocol):
           - LAMBADA (OpenAI) : last-word exact accuracy & target PPL
           - HellaSwag        : 4-way commonsense completion acc & acc_norm
           - PIQA             : 2-way physical reasoning acc & acc_norm
           - ARC-Easy         : 4-way science QA acc & acc_norm

Usage:
  python scripts/eval_swarmlm_v62_benchmarks.py \
      --swarm-ckpt runs/route_b_125m/swarm/best.pt \
      --mono-ckpt runs/route_b_125m/mono/best.pt \
      --pg19-dir data/pg19_eval \
      --downstream lambada,hellaswag,piqa,arc_easy \
      --out results/v62_route_b_125m_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import MonoGPT, MonoGPTConfig, SwarmLM, SwarmLMConfig


def select_eval_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_v62_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, str, Dict[str, Any]]:
    """Reconstruct SwarmLM (pre- or post-prune) or MonoGPT cleanly from a v6.2 checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = str(ckpt["arch"])
    m_cfg = ckpt["model_config"]
    if arch == "swarm":
        model: nn.Module = SwarmLM(SwarmLMConfig(**m_cfg))
        for dead in ckpt.get("pruned_agents", []):
            if dead in model.agent_names:
                model.prune_agent(dead)
    elif arch == "mono":
        model = MonoGPT(MonoGPTConfig(**m_cfg))
    else:
        raise ValueError(f"Unknown arch '{arch}' in {ckpt_path}")

    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()
    meta = {
        "ckpt": str(ckpt_path),
        "arch": arch,
        "preset": ckpt.get("preset"),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "params": count_parameters(model),
        "agent_names": list(model.agent_names) if arch == "swarm" else [],
    }
    return model, arch, meta


def _amp_ctx(device: torch.device, amp_mode: str):
    if amp_mode == "none" or device.type == "mps":
        return nullcontext()
    dtype = torch.bfloat16 if amp_mode == "bf16" else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def eval_long_books_streaming(
    model: nn.Module,
    arch: str,
    bin_path: Path,
    books_json: Path,
    device: torch.device,
    amp_mode: str = "bf16",
    seq_len: int = 512,
    max_tokens_per_book: int = 65536,
    max_books: int = 30,
    clock_mode: str = "surprise",
    memory_mode: str = "carry",
) -> Dict[str, Any]:
    """
    Evaluate per-book streaming PPL across horizon buckets (0-4K, 4K-16K, 16K-64K) and Boundary Chunk-0.
    memory_mode (SwarmLM): 'carry' | 'cold' | 'shuffled'
    """
    is_swarm = arch == "swarm"
    c_size = model.config.chunk_size if is_swarm else 16
    data = np.memmap(bin_path, dtype=np.uint16, mode="r")
    books = json.loads(books_json.read_text(encoding="utf-8"))[:max_books]

    buckets = [
        ("0_4k", 0, 4096),
        ("4k_16k", 4096, 16384),
        ("16k_64k", 16384, 65536),
    ]
    bucket_nll = {name: 0.0 for name, _, _ in buckets}
    bucket_tok = {name: 0 for name, _, _ in buckets}

    total_nll = 0.0
    total_tok = 0
    c0_nll = 0.0
    c0_tok = 0
    wake_vals: List[float] = []
    norm_first: List[float] = []
    norm_last: List[float] = []
    all_norms: List[float] = []

    # Optional mismatched donor board from a different book for ShuffledBoard causal control
    donor_board: Optional[torch.Tensor] = None
    if is_swarm and memory_mode == "shuffled" and len(books) >= 2:
        b_donor = books[-1]
        d_toks = torch.from_numpy(np.asarray(data[b_donor["start"] : b_donor["start"] + seq_len], dtype=np.int64)).unsqueeze(0).to(device)
        with _amp_ctx(device, amp_mode):
            donor_out = model(d_toks, return_final_board=True, clock_mode=clock_mode, collect_metrics=False)
        donor_board = donor_out.final_board

    for b_info in books:
        start = int(b_info["start"])
        end = min(int(b_info["end"]), start + max_tokens_per_book + 1)
        book_arr = np.asarray(data[start:end], dtype=np.int64)
        n_win = (len(book_arr) - 1) // seq_len
        if n_win < 2:
            continue

        board = None
        gist = None
        book_norms: List[float] = []

        for w_idx in range(n_win):
            pos = w_idx * seq_len
            x = torch.from_numpy(book_arr[pos : pos + seq_len]).unsqueeze(0).to(device)
            y = torch.from_numpy(book_arr[pos + 1 : pos + seq_len + 1]).unsqueeze(0).to(device)

            with _amp_ctx(device, amp_mode):
                if is_swarm:
                    if memory_mode == "cold":
                        in_b, in_g = None, None
                    elif memory_mode == "shuffled":
                        in_b = donor_board if w_idx > 0 else None
                        in_g = None
                    else:
                        in_b, in_g = board, gist

                    out = model(
                        x,
                        init_board_state=in_b,
                        prev_chunk_gist=in_g,
                        return_final_board=True,
                        clock_mode=clock_mode,
                        collect_metrics=True,
                    )
                    logits = out.logits.float()
                    board = out.final_board
                    gist = out.final_chunk_gist
                    if out.wake_rate is not None:
                        wake_vals.append(out.wake_rate)
                    if board is not None:
                        bn = float(board.float().norm(dim=-1).mean().item())
                        book_norms.append(bn)
                        all_norms.append(bn)
                else:
                    logits = model(x).float()

            w_loss_sum = float(
                F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item()
            )
            total_nll += w_loss_sum
            total_tok += seq_len

            for bname, lo, hi in buckets:
                if lo <= pos < hi:
                    bucket_nll[bname] += w_loss_sum
                    bucket_tok[bname] += seq_len
                    break

            if w_idx >= 1:
                c0_loss_sum = float(
                    F.cross_entropy(
                        logits[:, :c_size, :].reshape(-1, logits.shape[-1]),
                        y[:, :c_size].reshape(-1),
                        reduction="sum",
                    ).item()
                )
                c0_nll += c0_loss_sum
                c0_tok += c_size

        if book_norms:
            norm_first.append(book_norms[0])
            norm_last.append(book_norms[-1])

    horizon_ppl = {
        bname: (round(math.exp(min(bucket_nll[bname] / bucket_tok[bname], 20.0)), 4) if bucket_tok[bname] > 0 else None)
        for bname, _, _ in buckets
    }
    res: Dict[str, Any] = {
        "mode": memory_mode if is_swarm else "mono",
        "clock_mode": clock_mode if is_swarm else None,
        "seq_len": seq_len,
        "books_evaluated": len(books),
        "total_tokens": total_tok,
        "overall_ppl": round(math.exp(min(total_nll / max(total_tok, 1), 20.0)), 4),
        "chunk0_ppl": round(math.exp(min(c0_nll / max(c0_tok, 1), 20.0)), 4) if c0_tok > 0 else None,
        "horizon_ppl": horizon_ppl,
    }
    if is_swarm:
        if wake_vals:
            res["wake_rate"] = round(sum(wake_vals) / len(wake_vals), 4)
        if all_norms:
            m_first = sum(norm_first) / max(len(norm_first), 1)
            m_last = sum(norm_last) / max(len(norm_last), 1)
            res["board_norm_min"] = round(min(all_norms), 4)
            res["board_norm_max"] = round(max(all_norms), 4)
            res["board_norm_drift_pct"] = round(100.0 * abs(m_last - m_first) / max(m_first, 1e-6), 3)
    return res


@torch.no_grad()
def _score_continuation_logprob(
    model: nn.Module,
    arch: str,
    context_ids: List[int],
    cont_ids: List[int],
    device: torch.device,
    amp_mode: str,
    max_seq_len: int = 512,
) -> Tuple[float, bool]:
    """
    Compute exact sum log-probability of `cont_ids` given `context_ids` AND whether argmax
    greedy decoding matches `cont_ids` exactly. Handles contexts > max_seq_len via streaming
    blackboard carry for SwarmLM (and standard left-truncation for MonoGPT)!
    """
    is_swarm = arch == "swarm"
    full = context_ids + cont_ids
    cont_len = len(cont_ids)
    if cont_len == 0:
        return 0.0, True

    board = None
    gist = None
    # For SwarmLM, stream any prefix overflow cleanly into the O(1) persistent blackboard!
    if len(full) > max_seq_len:
        overflow = len(full) - max_seq_len
        if is_swarm:
            pos = 0
            while pos < overflow:
                end = min(overflow, pos + max_seq_len)
                prefix_chunk = torch.tensor([full[pos:end]], dtype=torch.long, device=device)
                with _amp_ctx(device, amp_mode):
                    p_out = model(
                        prefix_chunk,
                        init_board_state=board,
                        prev_chunk_gist=gist,
                        return_final_board=True,
                        clock_mode="surprise",
                        collect_metrics=False,
                    )
                board = p_out.final_board
                gist = p_out.final_chunk_gist
                pos = end
        full = full[overflow:]

    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with _amp_ctx(device, amp_mode):
        if is_swarm:
            logits = model(
                x,
                init_board_state=board,
                prev_chunk_gist=gist,
                clock_mode="surprise",
                collect_metrics=False,
            ).logits.float()
        else:
            logits = model(x).float()

    # Slice the last `cont_len` target positions
    cont_logits = logits[0, -cont_len:, :]  # (C, V)
    cont_targets = y[0, -cont_len:]  # (C,)
    log_probs = F.log_softmax(cont_logits, dim=-1)
    tok_lp = log_probs.gather(-1, cont_targets.unsqueeze(-1)).squeeze(-1)
    exact_match = bool(torch.equal(cont_logits.argmax(dim=-1), cont_targets))
    return float(tok_lp.sum().item()), exact_match


def eval_lambada(
    model: nn.Module,
    arch: str,
    tok,
    device: torch.device,
    amp_mode: str,
    max_seq_len: int = 512,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    from datasets import load_dataset

    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    n_exact = 0
    total_lp = 0.0
    n = 0
    for ex in ds:
        text = ex["text"].strip()
        last_space = text.rfind(" ")
        if last_space <= 0:
            continue
        ctx = text[:last_space]
        tgt = text[last_space:]  # includes leading space for GPT-2 BPE!
        ctx_ids = tok.encode(ctx, add_special_tokens=False)
        tgt_ids = tok.encode(tgt, add_special_tokens=False)
        if not ctx_ids or not tgt_ids:
            continue
        lp, exact = _score_continuation_logprob(model, arch, ctx_ids, tgt_ids, device, amp_mode, max_seq_len)
        total_lp += lp
        n_exact += int(exact)
        n += 1

    return {
        "task": "lambada_openai",
        "num_examples": n,
        "acc": round(n_exact / max(n, 1), 4),
        "ppl": round(math.exp(min(-total_lp / max(n, 1), 20.0)), 4),
    }


def _eval_multiple_choice(
    task_name: str,
    examples: List[Tuple[str, List[str], int]],
    model: nn.Module,
    arch: str,
    tok,
    device: torch.device,
    amp_mode: str,
    max_seq_len: int = 512,
) -> Dict[str, Any]:
    correct_raw = 0
    correct_norm = 0
    n = 0
    for ctx, choices, label in examples:
        ctx_ids = tok.encode(ctx, add_special_tokens=False)
        if not ctx_ids:
            continue
        raw_scores: List[float] = []
        norm_scores: List[float] = []
        for ch in choices:
            ch_str = ch if ch.startswith(" ") else (" " + ch)
            ch_ids = tok.encode(ch_str, add_special_tokens=False)
            lp, _ = _score_continuation_logprob(model, arch, ctx_ids, ch_ids, device, amp_mode, max_seq_len)
            raw_scores.append(lp)
            norm_scores.append(lp / max(len(ch_str.encode("utf-8")), 1))
        if int(np.argmax(raw_scores)) == label:
            correct_raw += 1
        if int(np.argmax(norm_scores)) == label:
            correct_norm += 1
        n += 1
    return {
        "task": task_name,
        "num_examples": n,
        "acc": round(correct_raw / max(n, 1), 4),
        "acc_norm": round(correct_norm / max(n, 1), 4),
    }


def eval_downstream_suite(
    model: nn.Module,
    arch: str,
    tasks: List[str],
    device: torch.device,
    amp_mode: str,
    max_seq_len: int = 512,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoTokenizer

    results: Dict[str, Any] = {}
    if "synthetic_mc" in tasks:
        # Offline smoke verification of _score_continuation_logprob (no HF download needed)
        v = model.config.vocab_size
        lp1, _ = _score_continuation_logprob(model, arch, [1, 2, 3, 4], [5, 6], device, amp_mode, max_seq_len)
        lp2, _ = _score_continuation_logprob(model, arch, list(range(1, max_seq_len + 20)), [5, 6], device, amp_mode, max_seq_len)
        results["synthetic_mc"] = {
            "short_logprob": round(lp1, 4),
            "overflow_stream_logprob": round(lp2, 4),
            "vocab_size": v,
        }
        tasks = [t for t in tasks if t != "synthetic_mc"]
        if not tasks:
            return results

    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    tok.model_max_length = 10**9

    for task in tasks:
        t0 = time.time()
        if task == "lambada":
            r = eval_lambada(model, arch, tok, device, amp_mode, max_seq_len, limit)
        elif task == "hellaswag":
            ds = load_dataset("Rowan/hellaswag", split="validation")
            if limit:
                ds = ds.select(range(min(limit, len(ds))))
            exs = [(ex["ctx"], list(ex["endings"]), int(ex["label"])) for ex in ds if str(ex["label"]).isdigit()]
            r = _eval_multiple_choice("hellaswag", exs, model, arch, tok, device, amp_mode, max_seq_len)
        elif task == "piqa":
            ds = None
            for repo in ("baber/piqa", "ybisk/piqa"):
                try:
                    ds = load_dataset(repo, split="validation")
                    break
                except Exception:
                    continue
            if ds is None:
                r = {"task": "piqa", "error": "Could not load PIQA dataset"}
            else:
                if limit:
                    ds = ds.select(range(min(limit, len(ds))))
                exs = [(f"Question: {ex['goal']}\nAnswer:", [ex["sol1"], ex["sol2"]], int(ex["label"])) for ex in ds]
                r = _eval_multiple_choice("piqa", exs, model, arch, tok, device, amp_mode, max_seq_len)
        elif task == "arc_easy":
            ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
            if limit:
                ds = ds.select(range(min(limit, len(ds))))
            exs = []
            for ex in ds:
                labels = list(ex["choices"]["label"])
                texts = list(ex["choices"]["text"])
                if ex["answerKey"] in labels:
                    exs.append((f"Question: {ex['question']}\nAnswer:", texts, labels.index(ex["answerKey"])))
            r = _eval_multiple_choice("arc_easy", exs, model, arch, tok, device, amp_mode, max_seq_len)
        else:
            raise ValueError(f"Unknown downstream task: {task}")
        r["elapsed_sec"] = round(time.time() - t0, 2)
        results[task] = r
        print(f"  [downstream:{arch}] {task} -> {r}", flush=True)

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="SwarmLM v6.2 PG-19 Streaming & Downstream Zero-Shot Evaluator")
    p.add_argument("--swarm-ckpt", type=Path, default=None)
    p.add_argument("--mono-ckpt", type=Path, default=None)
    p.add_argument("--pg19-dir", type=Path, default=None, help="Directory with pg19_test.bin & pg19_test_books.json")
    p.add_argument("--pg19-split", default="test")
    p.add_argument("--pg19-seq-len", type=int, default=512)
    p.add_argument("--pg19-max-books", type=int, default=30)
    p.add_argument("--pg19-max-tokens-per-book", type=int, default=65536)
    p.add_argument("--downstream", default="", help="Comma-separated: lambada,hellaswag,piqa,arc_easy,synthetic_mc")
    p.add_argument("--downstream-limit", type=int, default=None, help="Optional cap per task for fast checks")
    p.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    device = select_eval_device()
    report: Dict[str, Any] = {"device": str(device), "models": {}}

    ckpts: List[Tuple[str, Path]] = []
    if args.swarm_ckpt:
        ckpts.append(("swarm", args.swarm_ckpt))
    if args.mono_ckpt:
        ckpts.append(("mono", args.mono_ckpt))
    if not ckpts:
        raise ValueError("Provide at least one of --swarm-ckpt or --mono-ckpt.")

    ds_tasks = [t.strip() for t in args.downstream.split(",") if t.strip()]

    for label, ckpt_path in ckpts:
        model, arch, meta = load_v62_checkpoint(ckpt_path, device)
        print(f"\n[v6.2 Eval] Loaded {label} ({arch}, {meta['params']:,} params) from {ckpt_path}", flush=True)
        entry: Dict[str, Any] = {"meta": meta}

        if args.pg19_dir is not None:
            bin_p = args.pg19_dir / f"pg19_{args.pg19_split}.bin"
            books_p = args.pg19_dir / f"pg19_{args.pg19_split}_books.json"
            pg_res: Dict[str, Any] = {}
            if arch == "swarm":
                for mmode, cmode in [
                    ("carry_surprise", ("carry", "surprise")),
                    ("carry_always_on", ("carry", "always_on")),
                    ("cold_reset", ("cold", "surprise")),
                    ("shuffled_board", ("shuffled", "surprise")),
                ]:
                    r = eval_long_books_streaming(
                        model=model,
                        arch=arch,
                        bin_path=bin_p,
                        books_json=books_p,
                        device=device,
                        amp_mode=args.amp,
                        seq_len=args.pg19_seq_len,
                        max_tokens_per_book=args.pg19_max_tokens_per_book,
                        max_books=args.pg19_max_books,
                        clock_mode=cmode[1],
                        memory_mode=cmode[0],
                    )
                    pg_res[mmode] = r
                    print(f"  [pg19:{label}:{mmode}] overall={r['overall_ppl']} chunk0={r['chunk0_ppl']} horizons={r['horizon_ppl']} drift={r.get('board_norm_drift_pct')}%", flush=True)
            else:
                r = eval_long_books_streaming(
                    model=model,
                    arch=arch,
                    bin_path=bin_p,
                    books_json=books_p,
                    device=device,
                    amp_mode=args.amp,
                    seq_len=args.pg19_seq_len,
                    max_tokens_per_book=args.pg19_max_tokens_per_book,
                    max_books=args.pg19_max_books,
                )
                pg_res["mono"] = r
                print(f"  [pg19:{label}:mono] overall={r['overall_ppl']} chunk0={r['chunk0_ppl']} horizons={r['horizon_ppl']}", flush=True)
            entry["pg19_streaming"] = pg_res

        if ds_tasks:
            entry["downstream"] = eval_downstream_suite(
                model=model,
                arch=arch,
                tasks=ds_tasks,
                device=device,
                amp_mode=args.amp,
                max_seq_len=args.pg19_seq_len,
                limit=args.downstream_limit,
            )

        report["models"][label] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v6.2 Eval] Saved full evaluation report -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
