"""
SwarmLM v4.1 Showdown on Official WikiText-2 (Apple M6 MPS):
  1) SwarmLM_v4.1_MultiJEPA  (3 stem + 3 upper, Bottleneck d_swarm=128, C=16 micro-chunks, +16/+64 Multi-Horizon JEPA)
  2) SwarmLM_v4.1_SingleJEPA (Ablation: +16 single-horizon JEPA only)
  3) MonoGPT_SameParam       (Strict <0.1% parameter-matched RoPE + SwiGLU Monolithic GPT)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lbs_swarm.core import count_parameters
from lbs_swarm.lm import SwarmLM, SwarmLMConfig, build_param_matched_gpt
from lbs_swarm.training.trainer import select_device

# Reuse clean dataset & evaluation utilities from v4.0 WikiText-2 runner
from run_swarmlm_wikitext2 import TokenChunkDataset, load_or_build_wikitext2, train_lm_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--d-swarm", type=int, default=128)
    parser.add_argument("--d-ff", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", default="results/swarmlm_v41_wikitext2_mps.json")
    parser.add_argument("--save-ckpt", default="checkpoints/swarmlm_v41_wikitext2.pt")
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
        f"\n=== SwarmLM v4.1 Showdown on WikiText-2 (device={device}, d={args.d_model}, "
        f"d_swarm={args.d_swarm}, chunk={args.chunk_size}, epochs={args.epochs}) ===",
        flush=True,
    )

    torch.manual_seed(42)
    multi_cfg = SwarmLMConfig(
        vocab_size=vocab_size,
        d_model=args.d_model,
        d_swarm=args.d_swarm,
        num_heads=4,
        d_ff=args.d_ff,
        stem_layers=3,
        upper_layers=3,
        chunk_size=args.chunk_size,
        num_slots=6,
        num_delib_steps=1,
        dropout=0.10,
        residual_scale=0.35,
        use_jepa=True,
        macro_jepa_chunks=4,  # +16 short-horizon AND +64 macro-horizon JEPA!
        lambda_jepa=0.20,
        lambda_orth=0.02,
        lambda_budget=0.01,
        lambda_cf=0.03,
        cf_margin=0.003,
        cf_prob=0.12,
    )
    swarm_multi = SwarmLM(multi_cfg)
    target_params = count_parameters(swarm_multi)

    torch.manual_seed(42)
    single_cfg = SwarmLMConfig(**{**multi_cfg.__dict__, "macro_jepa_chunks": 1})
    swarm_single = SwarmLM(single_cfg)

    torch.manual_seed(42)
    mono_same, rel_err = build_param_matched_gpt(
        target_params=target_params,
        vocab_size=vocab_size,
        d_model=args.d_model,
        num_heads=4,
        dropout=0.10,
    )

    print(
        f"Param Parity: SwarmLM_v4.1_MultiJEPA={target_params:,} | "
        f"SwarmLM_v4.1_SingleJEPA={count_parameters(swarm_single):,} | "
        f"MonoGPT_Same={count_parameters(mono_same):,} ({mono_same.config.num_layers}L, "
        f"d_ff={mono_same.config.d_ff}, err={rel_err*100:.2f}%)",
        flush=True,
    )

    runs = [
        ("SwarmLM_v4.1_MultiJEPA", swarm_multi, 1.0e-3),
        ("SwarmLM_v4.1_SingleJEPA", swarm_single, 1.0e-3),
        ("MonoGPT_SameParam_v41", mono_same, 1.0e-3),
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
        if name == "SwarmLM_v4.1_MultiJEPA" and args.save_ckpt:
            cp = Path(args.save_ckpt)
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": multi_cfg.__dict__, "state_dict": model.cpu().state_dict()}, cp)
            print(f"    Saved SwarmLM v4.1 checkpoint to {cp}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "task": "wikitext2_lm_v41",
                    "vocab_size": vocab_size,
                    "seq_len": args.seq_len,
                    "chunk_size": args.chunk_size,
                    "d_model": args.d_model,
                    "d_swarm": args.d_swarm,
                    "epochs": args.epochs,
                },
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nSaved SwarmLM v4.1 WikiText-2 showdown to {out_path}", flush=True)


if __name__ == "__main__":
    main()
