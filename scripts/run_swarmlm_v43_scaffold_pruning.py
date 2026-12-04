"""
SwarmLM v4.3: Developmental Scaffold Pruning (Synaptic Pruning) + Live Logit Lens Semantic Audit.

Three-stage first-principles verification on Official WikiText-2 (Apple M6 MPS):
  Stage A (Developmental Bootstrap): Train 4-Agent Quad [Explorer, Formalizer, Memory, Critic] (4.96M)
      for 4 epochs so Explorer scaffolds coherent global blackboard representations.
  Stage B (Zero-Shot Synaptic Pruning): Physically prune Explorer via model.prune_agent('Explorer')
      (-265K params -> 4.70M, 300K smaller than 5.00M MonoGPT!), measuring immediate zero-shot PPL
      and MPS inference throughput speedup (tokens/sec).
  Stage C (Post-Pruning Recovery): Short 2-epoch recovery fine-tuning of the lean 4.70M Triad
      ([Formalizer, Memory, Critic]), followed by LOO audit and Zero-Overhead Logit Lens semantic
      decoding over real WikiText-2 test passages!
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import (
    BlackboardLogitLens,
    SwarmLM,
    SwarmLMConfig,
    compute_swarmlm_loss,
)
from lbs_swarm.training.trainer import _build_warmup_cosine_scheduler, select_device

from run_swarmlm_wikitext2 import TokenChunkDataset, evaluate_lm, load_or_build_wikitext2


def load_or_train_bpe_decoder(cache_dir: Path, vocab_size: int = 4096):
    """Ensure deterministic ByteLevel BPE-4096 tokenizer json exists for real English Logit Lens decoding."""
    tok_path = cache_dir / f"wikitext2_bpe{vocab_size}_tokenizer.json"
    from tokenizers import Tokenizer

    if tok_path.exists():
        return Tokenizer.from_file(str(tok_path))

    from datasets import load_dataset
    from tokenizers import decoders, models, pre_tokenizers, trainers

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    train_texts = [t for t in ds["train"]["text"] if t.strip()]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=["<|eos|>"])
    tok.train_from_iterator(train_texts, trainer=trainer)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))
    return tok


@torch.no_grad()
def benchmark_throughput(
    model: SwarmLM,
    loader: DataLoader,
    device: torch.device,
    num_batches: int = 12,
) -> float:
    """Measure steady-state MPS/CPU evaluation throughput in tokens/sec."""
    model.eval()
    # Warmup 2 batches
    it = iter(loader)
    for _ in range(2):
        x, _ = next(it)
        _ = model(x.to(device))
    if device.type == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    tot_tokens = 0
    for _ in range(num_batches):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, _ = next(it)
        _ = model(x.to(device))
        tot_tokens += int(x.numel())
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    return round(tot_tokens / elapsed, 1)


def run_epochs(
    model: SwarmLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_bytes: int,
    val_toks: int,
    device: torch.device,
    epochs: int,
    lr: float,
    warmup_ratio: float,
    stage_label: str,
) -> Dict[str, Any]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, betas=(0.9, 0.95))
    sched = _build_warmup_cosine_scheduler(opt, epochs * len(train_loader), warmup_ratio=warmup_ratio)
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
            out = model(x)
            loss, m = compute_swarmlm_loss(model, x, y, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_nll += m["nll"]
            n_b += 1

        val_m = evaluate_lm(model, val_loader, device, val_bytes, val_toks)
        if val_m["nll"] < best_val_nll:
            best_val_nll = val_m["nll"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"    [{stage_label} Ep {ep:02d}/{epochs}] train_nll={ep_nll/max(n_b,1):.3f} | "
            f"val_ppl={val_m['ppl']:.2f} (bpb={val_m['bpb']:.4f})",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 1)
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"seconds": elapsed, "best_val_nll": round(best_val_nll, 4)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dev-epochs", type=int, default=4)
    parser.add_argument("--rec-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--out", default="results/swarmlm_v43_scaffold_pruning_mps.json")
    parser.add_argument("--save-ckpt", default="checkpoints/swarmlm_v43_pruned_wikitext2.pt")
    args = parser.parse_args()

    device = select_device(args.device)
    root = Path(__file__).resolve().parents[1]
    data = load_or_build_wikitext2(root / "cache", vocab_size=4096)
    vocab_size = int(data["vocab_size"])

    train_ds = TokenChunkDataset(data["train_ids"], seq_len=256)
    val_ds = TokenChunkDataset(data["val_ids"], seq_len=256)
    test_ds = TokenChunkDataset(data["test_ids"], seq_len=256)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    val_bytes, val_toks = int(data["val_bytes"]), len(data["val_ids"])
    test_bytes, test_toks = int(data["test_bytes"]), len(data["test_ids"])

    torch.manual_seed(42)
    cfg = SwarmLMConfig(
        vocab_size=vocab_size,
        d_model=192,
        d_swarm=128,
        num_heads=4,
        d_ff=448,
        stem_layers=3,
        upper_layers=3,
        chunk_size=16,
        num_slots=6,
        num_delib_steps=1,
        agent_roster="quad",
        dropout=0.10,
        residual_scale=0.35,
        use_jepa=True,
        macro_jepa_chunks=1,
        lambda_jepa=0.20,
        lambda_orth=0.02,
        lambda_budget=0.01,
        lambda_cf=0.03,
        cf_margin=0.003,
        cf_prob=0.12,
    )
    model = SwarmLM(cfg).to(device)
    pre_params = count_parameters(model)

    print(
        f"\n=== SwarmLM v4.3 Developmental Scaffold Pruning on WikiText-2 ({device}) ===\n"
        f"Stage A: 4-Agent Quad Bootstrap ({pre_params:,} params) for {args.dev_epochs} epochs...",
        flush=True,
    )
    dev_stats = run_epochs(
        model, train_loader, val_loader, val_bytes, val_toks, device,
        epochs=args.dev_epochs, lr=1.0e-3, warmup_ratio=0.10, stage_label="Dev-Quad",
    )
    pre_test = evaluate_lm(model, test_loader, device, test_bytes, test_toks)
    pre_tps = benchmark_throughput(model, test_loader, device)
    with torch.no_grad():
        x0, _ = next(iter(test_loader))
        pre_bids = model(x0.to(device)).mean_bid_weights
    print(
        f"  [Pre-Prune Quad] params={pre_params:,} | TEST PPL={pre_test['ppl']:.2f} | "
        f"BPB={pre_test['bpb']:.4f} | throughput={pre_tps:,.0f} tok/s | bids={pre_bids}",
        flush=True,
    )

    # Stage B: Physically prune Explorer after developmental bootstrap!
    print("\nStage B: Structural Synaptic Pruning -> model.prune_agent('Explorer')...", flush=True)
    freed = model.prune_agent("Explorer")
    post_params = count_parameters(model)
    zs_test = evaluate_lm(model, test_loader, device, test_bytes, test_toks)
    post_tps = benchmark_throughput(model, test_loader, device)
    speedup = round((post_tps - pre_tps) / max(pre_tps, 1.0) * 100.0, 2)
    print(
        f"  [Zero-Shot Post-Prune] freed={freed:,} -> params={post_params:,} | "
        f"TEST PPL={zs_test['ppl']:.2f} (Δ={zs_test['ppl']-pre_test['ppl']:+.2f}) | "
        f"throughput={post_tps:,.0f} tok/s ({speedup:+.1f}%)",
        flush=True,
    )

    # Stage C: Short recovery fine-tuning of the lean 4.70M Triad
    print(
        f"\nStage C: Post-Pruning Recovery Fine-Tuning ({post_params:,} params) for {args.rec_epochs} epochs...",
        flush=True,
    )
    rec_stats = run_epochs(
        model, train_loader, val_loader, val_bytes, val_toks, device,
        epochs=args.rec_epochs, lr=4.0e-4, warmup_ratio=0.05, stage_label="Rec-Pruned",
    )
    final_test = evaluate_lm(model, test_loader, device, test_bytes, test_toks)
    final_scaling = {
        t: evaluate_lm(model, test_loader, device, test_bytes, test_toks, num_delib_steps=t)
        for t in (1, 2, 3, 4)
    }
    base_ppl = final_test["ppl"]
    final_loo = {
        ag: round(
            evaluate_lm(model, test_loader, device, test_bytes, test_toks, mask_agent_id=i)["ppl"] - base_ppl,
            3,
        )
        for i, ag in enumerate(model.agent_names)
    }
    with torch.no_grad():
        final_bids = model(x0.to(device)).mean_bid_weights

    print(
        f"  [Final Pruned Triad v4.3] params={post_params:,} | TEST PPL={final_test['ppl']:.2f} | "
        f"BPB={final_test['bpb']:.4f} | Early={final_test['early_ppl']:.2f} → Late={final_test['late_ppl']:.2f}",
        flush=True,
    )
    print(f"  LOO PPL Increase: {final_loo} | Bids: {final_bids}", flush=True)

    # Stage D: Live Zero-Overhead Logit Lens Semantic Audit on a real WikiText-2 test passage!
    print("\nStage D: Running Zero-Overhead Logit Lens Semantic Probe on real WikiText-2 test text...", flush=True)
    tok = load_or_train_bpe_decoder(root / "cache", vocab_size=vocab_size)
    probe = BlackboardLogitLens(model, decode_token_fn=lambda tid: tok.decode([tid]))
    sample_seq = test_ds[0][0].unsqueeze(0).to(device)  # (1, 256)
    snaps = probe.inspect_sequence(sample_seq, top_k=5)
    probe_dump: List[Dict[str, Any]] = []
    for sn in snaps[:6]:  # Print first 6 chunks cleanly
        chunk_txt = tok.decode(sample_seq[0, (sn.chunk_idx - 1) * 16 : sn.chunk_idx * 16].cpu().tolist()).replace("\n", " ")
        entry = asdict(sn)
        entry["source_chunk_text"] = chunk_txt
        probe_dump.append(entry)
        print(f"  Chunk {sn.chunk_idx:02d} text: {chunk_txt!r}", flush=True)
        print(f"    Board Top-5: {sn.board_top_tokens} | max_norm_ratio={sn.max_norm_ratio}", flush=True)
        for ag, toks in sn.agent_top_tokens.items():
            print(f"    {ag:10s} (α={sn.bid_weights[ag]:.2f}): {toks}", flush=True)

    cp = Path(args.save_ckpt)
    cp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": cfg.__dict__, "agent_names": model.agent_names, "state_dict": model.cpu().state_dict()},
        cp,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "v4.3 Developmental Scaffold Pruning (4ep Quad -> Prune Explorer -> 2ep Recovery)",
        "pre_prune": {
            "params": pre_params,
            "train_seconds": dev_stats["seconds"],
            "test_metrics": pre_test,
            "throughput_tok_s": pre_tps,
            "mean_bid_weights": pre_bids,
        },
        "zero_shot_post_prune": {
            "freed_params": freed,
            "params": post_params,
            "test_metrics": zs_test,
            "throughput_tok_s": post_tps,
            "throughput_gain_pct": speedup,
        },
        "final_pruned_v43": {
            "params": post_params,
            "recovery_seconds": rec_stats["seconds"],
            "test_metrics": final_test,
            "test_time_scaling": final_scaling,
            "loo_ppl_increase": final_loo,
            "mean_bid_weights": final_bids,
        },
        "logit_lens_samples": probe_dump,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved v4.3 Scaffold Pruning + Logit Lens report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
