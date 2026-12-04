"""
SwarmLM v4.0 vs Strictly Parameter-Matched MonoGPT on Official WikiText-2 (wikitext-2-raw-v1).

Trained 100% FROM SCRATCH on Apple M6 MPS:
  1) SwarmLM_v4_Full   (Dual-Clock Hetero Blackboard + Chunk-JEPA Lookahead + Zero-Centered LOO)
  2) SwarmLM_v4_NoJEPA (Ablation without Chunk-JEPA Lookahead)
  3) MonoGPT_SameParam (Modern Pre-LN RoPE + SwiGLU GPT matched within <0.5% params)
  4) MonoGPT_1.5xParam (1.5x larger Monolithic GPT reference)

Evaluates: Official Test PPL, tokenizer-independent Bits-Per-Byte (BPB), Early vs Late Context PPL,
Test-Time Latent Deliberation Scaling (T=1,2,3,4), and Per-Agent LOO PPL Degradation!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    MonoGPT,
    SwarmLM,
    SwarmLMConfig,
    build_param_matched_gpt,
    compute_swarmlm_loss,
)
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device


class TokenChunkDataset(Dataset):
    """Non-overlapping contiguous token sequences (input_ids, target_ids) of length seq_len."""

    def __init__(self, token_ids: torch.Tensor, seq_len: int) -> None:
        self.seq_len = seq_len
        n_seqs = (len(token_ids) - 1) // seq_len
        usable = n_seqs * seq_len + 1
        self.data = token_ids[:usable]
        self.n_seqs = n_seqs

    def __len__(self) -> int:
        return self.n_seqs

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + self.seq_len + 1]
        return x, y


def load_or_build_wikitext2(
    cache_dir: Path,
    vocab_size: int = 4096,
) -> Dict[str, Any]:
    """Load official Salesforce/wikitext (wikitext-2-raw-v1) & train deterministic BPE tokenizer on train."""
    cache_file = cache_dir / f"wikitext2_bpe{vocab_size}.pt"
    if cache_file.exists():
        print(f"Loading cached WikiText-2 BPE-{vocab_size} tensors from {cache_file}...", flush=True)
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    print("Downloading official Salesforce/wikitext (wikitext-2-raw-v1)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    train_texts = [t for t in ds["train"]["text"] if t.strip()]
    val_texts = [t for t in ds["validation"]["text"] if t.strip()]
    test_texts = [t for t in ds["test"]["text"] if t.strip()]

    train_str = "\n".join(train_texts)
    val_str = "\n".join(val_texts)
    test_str = "\n".join(test_texts)

    print(f"Training ByteLevel BPE-{vocab_size} strictly on WikiText-2 train split...", flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=["<|eos|>"])
    tok.train_from_iterator(train_texts, trainer=trainer)

    train_ids = torch.tensor(tok.encode(train_str).ids, dtype=torch.long)
    val_ids = torch.tensor(tok.encode(val_str).ids, dtype=torch.long)
    test_ids = torch.tensor(tok.encode(test_str).ids, dtype=torch.long)

    payload = {
        "vocab_size": tok.get_vocab_size(),
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "val_bytes": len(val_str.encode("utf-8")),
        "test_bytes": len(test_str.encode("utf-8")),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_file)
    print(
        f"Prepared WikiText-2 BPE-{payload['vocab_size']}: train={len(train_ids):,} toks | "
        f"val={len(val_ids):,} toks ({payload['val_bytes']:,} B) | "
        f"test={len(test_ids):,} toks ({payload['test_bytes']:,} B)",
        flush=True,
    )
    return payload


def evaluate_lm(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    total_raw_bytes: int,
    total_raw_tokens: int,
    num_delib_steps: Optional[int] = None,
    mask_agent_id: Optional[int] = None,
) -> Dict[str, float]:
    """Compute exact NLL, Perplexity, tokenizer-independent BPB, and Early vs Late context PPL."""
    model.eval()
    tot_nll = 0.0
    tot_toks = 0
    early_nll = 0.0
    early_toks = 0
    late_nll = 0.0
    late_toks = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if isinstance(model, SwarmLM):
                logits = model(x, num_delib_steps=num_delib_steps, mask_agent_id=mask_agent_id).logits
            else:
                logits = model(x)

            # Per-position loss (B, L)
            loss_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
            ).view(y.shape)

            bsz, seq_len = y.shape
            half = seq_len // 2
            tot_nll += float(loss_tok.sum().item())
            tot_toks += bsz * seq_len
            early_nll += float(loss_tok[:, :half].sum().item())
            early_toks += bsz * half
            late_nll += float(loss_tok[:, half:].sum().item())
            late_toks += bsz * (seq_len - half)

    mean_nll = tot_nll / max(tot_toks, 1)
    ppl = math.exp(min(mean_nll, 20.0))
    # Exact bits per UTF-8 byte: nats_per_token * (tokens / bytes) / ln(2)
    bpb = mean_nll * (float(total_raw_tokens) / max(float(total_raw_bytes), 1.0)) / math.log(2.0)
    early_ppl = math.exp(min(early_nll / max(early_toks, 1), 20.0))
    late_ppl = math.exp(min(late_nll / max(late_toks, 1), 20.0))
    return {
        "nll": round(mean_nll, 4),
        "ppl": round(ppl, 2),
        "bpb": round(bpb, 4),
        "early_ppl": round(early_ppl, 2),
        "late_ppl": round(late_ppl, 2),
    }


def train_lm_model(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    val_bytes: int,
    val_toks: int,
    test_bytes: int,
    test_toks: int,
    device: torch.device,
    epochs: int,
    lr: float,
) -> Dict[str, Any]:
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, epochs * len(train_loader), warmup_ratio=0.08)

    best_val_nll = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_nll = 0.0
        n_b = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            if isinstance(model, SwarmLM):
                out = model(x)
                loss, m = compute_swarmlm_loss(model, x, y, out)
                ep_nll += m["nll"]
            else:
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                ep_nll += float(loss.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            n_b += 1

        val_m = evaluate_lm(model, val_loader, device, val_bytes, val_toks)
        if val_m["nll"] < best_val_nll:
            best_val_nll = val_m["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, epochs // 2, epochs):
            print(
                f"    [Ep {ep:02d}/{epochs}] train_nll={ep_nll/max(n_b,1):.3f} | "
                f"val_ppl={val_m['ppl']:.2f} (bpb={val_m['bpb']:.4f})",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    val_best = evaluate_lm(model, val_loader, device, val_bytes, val_toks)
    test_m = evaluate_lm(model, test_loader, device, test_bytes, test_toks)

    res: Dict[str, Any] = {
        "model_name": name,
        "num_params": count_parameters(model),
        "train_seconds": round(elapsed, 1),
        "val_metrics": val_best,
        "test_metrics": test_m,
    }

    if isinstance(model, SwarmLM):
        # Test-Time Latent Deliberation Scaling across T=1, 2, 3, 4 steps per chunk
        res["test_time_scaling"] = {
            t: evaluate_lm(model, test_loader, device, test_bytes, test_toks, num_delib_steps=t)
            for t in (1, 2, 3, 4)
        }
        # LOO Agent PPL Degradation (positive delta = agent is essential!)
        base_ppl = test_m["ppl"]
        res["loo_ppl_increase"] = {
            ag: round(
                evaluate_lm(model, test_loader, device, test_bytes, test_toks, mask_agent_id=i)["ppl"]
                - base_ppl,
                3,
            )
            for i, ag in enumerate(model.agent_names)
        }
        # Bid weights on one test batch
        with torch.no_grad():
            x0, _ = next(iter(test_loader))
            res["mean_bid_weights"] = model(x0.to(device)).mean_bid_weights

    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--out", default="results/swarmlm_v4_wikitext2_mps.json")
    parser.add_argument("--save-ckpt", default="checkpoints/swarmlm_v4_wikitext2.pt")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=args.vocab_size)
    vocab_size = int(data["vocab_size"])

    train_ds = TokenChunkDataset(data["train_ids"], seq_len=args.seq_len)
    val_ds = TokenChunkDataset(data["val_ids"], seq_len=args.seq_len)
    test_ds = TokenChunkDataset(data["test_ids"], seq_len=args.seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    print(
        f"\n=== SwarmLM v4.0 vs MonoGPT on WikiText-2 (device={device}, seq_len={args.seq_len}, "
        f"chunk={args.chunk_size}, train_seqs={len(train_ds):,}, epochs={args.epochs}) ===",
        flush=True,
    )

    torch.manual_seed(42)
    full_cfg = SwarmLMConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=4,
        d_ff=args.d_model * 2,
        stem_layers=2,
        upper_layers=2,
        chunk_size=args.chunk_size,
        num_slots=8,
        num_delib_steps=2,
        dropout=0.10,
        use_jepa=True,
        lambda_jepa=0.15,
        lambda_orth=0.03,
        lambda_budget=0.01,
        lambda_cf=0.06,
        cf_prob=0.20,
    )
    swarm_full = SwarmLM(full_cfg)
    target_params = count_parameters(swarm_full)

    torch.manual_seed(42)
    no_jepa_cfg = SwarmLMConfig(**{**full_cfg.__dict__, "use_jepa": False, "lambda_jepa": 0.0})
    swarm_no_jepa = SwarmLM(no_jepa_cfg)

    torch.manual_seed(42)
    mono_same, err1 = build_param_matched_gpt(
        target_params=target_params,
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=4,
        dropout=0.10,
    )

    torch.manual_seed(42)
    mono_15x, err2 = build_param_matched_gpt(
        target_params=int(target_params * 1.5),
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=4,
        dropout=0.10,
    )

    print(
        f"Param Parity: SwarmLM_v4={target_params:,} | Swarm_NoJEPA={count_parameters(swarm_no_jepa):,} | "
        f"MonoGPT_Same={count_parameters(mono_same):,} ({mono_same.config.num_layers}L, err={err1*100:.2f}%) | "
        f"MonoGPT_1.5x={count_parameters(mono_15x):,} ({mono_15x.config.num_layers}L, err={err2*100:.2f}%)",
        flush=True,
    )

    runs = [
        ("SwarmLM_v4_Full", swarm_full, 1.0e-3),
        ("SwarmLM_v4_NoJEPA", swarm_no_jepa, 1.0e-3),
        ("MonoGPT_SameParam", mono_same, 1.0e-3),
        ("MonoGPT_1.5xParam", mono_15x, 8.0e-4),
    ]

    results = []
    for name, model, lr in runs:
        print(f"\n>>> Training {name} ({count_parameters(model):,} params, lr={lr})...", flush=True)
        torch.manual_seed(42)
        res = train_lm_model(
            name=name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            val_bytes=int(data["val_bytes"]),
            val_toks=len(data["val_ids"]),
            test_bytes=int(data["test_bytes"]),
            test_toks=len(data["test_ids"]),
            device=device,
            epochs=args.epochs,
            lr=lr,
        )
        results.append(res)
        tm = res["test_metrics"]
        print(
            f"    Done in {res['train_seconds']}s | TEST PPL={tm['ppl']:.2f} | BPB={tm['bpb']:.4f} | "
            f"EarlyPPL={tm['early_ppl']:.2f} → LatePPL={tm['late_ppl']:.2f}",
            flush=True,
        )
        if "test_time_scaling" in res:
            sc = ", ".join(f"T={k}:{v['ppl']:.2f}" for k, v in res["test_time_scaling"].items())
            print(f"    Test-Time Latent Scaling (PPL, lower=better): {sc}", flush=True)
            print(f"    LOO PPL Increase (+=essential): {res['loo_ppl_increase']}", flush=True)
            print(f"    Mean Bid Weights: {res['mean_bid_weights']}", flush=True)
        if name == "SwarmLM_v4_Full" and args.save_ckpt:
            cp = Path(args.save_ckpt)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": full_cfg.__dict__, "state_dict": model.cpu().state_dict()}, cp)
            print(f"    Saved SwarmLM v4.0 checkpoint to {cp}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "task": "wikitext2_lm",
                    "vocab_size": vocab_size,
                    "seq_len": args.seq_len,
                    "chunk_size": args.chunk_size,
                    "d_model": args.d_model,
                    "epochs": args.epochs,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved SwarmLM v4.0 WikiText-2 benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
