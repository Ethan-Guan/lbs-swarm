#!/usr/bin/env python3
"""
SwarmLM v6.2 Cloud Dataset Preparation Utility (uint16 flat memmap `.bin` shards).

Prepares pre-tokenized GPT-2 BPE (vocab_size=50257) binary shards for:
  - `wikitext103` : Route C Pre-Flight (~103M train tokens, ~245K val, ~280K test)
  - `fineweb_edu` : Route B Main-Track (streaming sample-10BT up to --max-tokens, default 2.5B)
  - `pg19`        : Infinite-Horizon Long-Book Benchmark (val/test books + exact book offsets)
  - `synthetic`   : Instant offline smoke shard (vocab=1024) for local CI / pipeline verification

Usage:
  python scripts/prepare_cloud_datasets.py --dataset wikitext103 --out-dir data/wikitext103
  python scripts/prepare_cloud_datasets.py --dataset fineweb_edu --max-tokens 2500000000 --out-dir data/fineweb_edu_2.5b
  python scripts/prepare_cloud_datasets.py --dataset pg19 --max-books 60 --out-dir data/pg19_eval
  python scripts/prepare_cloud_datasets.py --dataset synthetic --out-dir data/smoke_synth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


def _load_gpt2_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2", use_fast=True)
    tok.model_max_length = 10**9
    return tok


def _write_tokens_uint16(path: Path, token_chunks: List[np.ndarray]) -> int:
    total = sum(int(c.size) for c in token_chunks)
    arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
    pos = 0
    for c in token_chunks:
        n = int(c.size)
        arr[pos : pos + n] = c
        pos += n
    arr.flush()
    del arr
    return total


def prepare_wikitext103(out_dir: Path) -> Dict[str, object]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _load_gpt2_tokenizer()
    eos_id = int(tok.eos_token_id)

    t0 = time.time()
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    counts: Dict[str, int] = {}

    for split_src, split_dst in [("train", "train"), ("validation", "val"), ("test", "test")]:
        texts = [t for t in ds[split_src]["text"] if t and t.strip()]
        chunks: List[np.ndarray] = []
        batch_size = 2048
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, add_special_tokens=False)["input_ids"]
            flat: List[int] = []
            for ids in enc:
                flat.extend(ids)
                flat.append(eos_id)
            if flat:
                chunks.append(np.asarray(flat, dtype=np.uint16))
        out_path = out_dir / f"{split_dst}.bin"
        n_tok = _write_tokens_uint16(out_path, chunks)
        counts[split_dst] = n_tok
        print(f"[wikitext103] wrote {out_path} ({n_tok:,} tokens, {out_path.stat().st_size / 1e6:.1f} MB)")

    meta = {
        "dataset": "wikitext103",
        "tokenizer": "gpt2",
        "vocab_size": int(tok.vocab_size),
        "eos_token_id": eos_id,
        "dtype": "uint16",
        "splits": counts,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def prepare_fineweb_edu(
    out_dir: Path,
    subset: str = "sample-10BT",
    max_tokens: int = 2_500_000_000,
    val_tokens: int = 2_000_000,
) -> Dict[str, object]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _load_gpt2_tokenizer()
    eos_id = int(tok.eos_token_id)

    t0 = time.time()
    stream = load_dataset("HuggingFaceFW/fineweb-edu", name=subset, split="train", streaming=True)

    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"
    val_written = 0
    train_written = 0
    docs_seen = 0

    buf: List[int] = []
    flush_thresh = 4_000_000

    with open(val_path, "wb") as f_val, open(train_path, "wb") as f_train:
        batch_texts: List[str] = []
        for ex in stream:
            txt = ex.get("text", "")
            if not txt:
                continue
            batch_texts.append(txt)
            docs_seen += 1
            if len(batch_texts) < 256:
                continue

            enc = tok(batch_texts, add_special_tokens=False)["input_ids"]
            batch_texts.clear()
            for ids in enc:
                buf.extend(ids)
                buf.append(eos_id)

            if len(buf) >= flush_thresh:
                arr = np.asarray(buf, dtype=np.uint16)
                buf.clear()
                if val_written < val_tokens:
                    need_val = min(val_tokens - val_written, int(arr.size))
                    f_val.write(arr[:need_val].tobytes())
                    val_written += need_val
                    rem = arr[need_val:]
                else:
                    rem = arr

                if rem.size > 0 and train_written < max_tokens:
                    take = min(max_tokens - train_written, int(rem.size))
                    f_train.write(rem[:take].tobytes())
                    train_written += take

                elapsed = max(time.time() - t0, 1e-3)
                rate = (train_written + val_written) / elapsed
                eta_min = max(0.0, (max_tokens - train_written) / max(rate, 1.0) / 60.0)
                print(
                    f"[fineweb_edu] docs={docs_seen:,} | val={val_written:,} | "
                    f"train={train_written:,}/{max_tokens:,} ({100.0 * train_written / max_tokens:.1f}%) | "
                    f"{rate / 1e6:.2f}M tok/s | ETA {eta_min:.1f} min",
                    flush=True,
                )
                if train_written >= max_tokens:
                    break

        # Final flush if stream ended before hitting max_tokens
        if batch_texts and train_written < max_tokens:
            enc = tok(batch_texts, add_special_tokens=False)["input_ids"]
            for ids in enc:
                buf.extend(ids)
                buf.append(eos_id)
        if buf and train_written < max_tokens:
            arr = np.asarray(buf, dtype=np.uint16)
            if val_written < val_tokens:
                need_val = min(val_tokens - val_written, int(arr.size))
                f_val.write(arr[:need_val].tobytes())
                val_written += need_val
                arr = arr[need_val:]
            if arr.size > 0:
                take = min(max_tokens - train_written, int(arr.size))
                f_train.write(arr[:take].tobytes())
                train_written += take

    meta = {
        "dataset": f"fineweb_edu:{subset}",
        "tokenizer": "gpt2",
        "vocab_size": int(tok.vocab_size),
        "eos_token_id": eos_id,
        "dtype": "uint16",
        "splits": {"val": val_written, "train": train_written},
        "docs_seen": docs_seen,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[fineweb_edu] DONE! train={train_written:,} tokens, val={val_written:,} tokens.")
    return meta


def prepare_pg19(out_dir: Path, split: str = "test", max_books: int = 50, min_tokens: int = 16384) -> Dict[str, object]:
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _load_gpt2_tokenizer()
    eos_id = int(tok.eos_token_id)

    t0 = time.time()
    # Use streaming parquet-friendly mirror fallback if legacy loading script is deprecated in datasets>=4
    ds = None
    for repo in ("emozilla/pg19-test", "deepmind/pg19"):
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            print(f"[pg19] streaming from {repo} ({split})")
            break
        except Exception as exc:
            print(f"[pg19] fallback from {repo}: {exc}")
    if ds is None:
        raise RuntimeError("Could not stream PG-19 from Hugging Face.")

    chunks: List[np.ndarray] = []
    book_offsets: List[Dict[str, object]] = []
    cursor = 0

    for idx, ex in enumerate(ds):
        txt = ex.get("text", "")
        if not txt:
            continue
        ids = tok(txt, add_special_tokens=False)["input_ids"]
        if len(ids) < min_tokens:
            continue
        ids.append(eos_id)
        arr = np.asarray(ids, dtype=np.uint16)
        chunks.append(arr)
        book_offsets.append(
            {
                "book_idx": len(book_offsets),
                "title": str(ex.get("short_book_title", f"book_{idx}")),
                "start": cursor,
                "end": cursor + int(arr.size),
                "num_tokens": int(arr.size),
            }
        )
        cursor += int(arr.size)
        if len(book_offsets) >= max_books:
            break

    bin_path = out_dir / f"pg19_{split}.bin"
    total_toks = _write_tokens_uint16(bin_path, chunks)
    (out_dir / f"pg19_{split}_books.json").write_text(json.dumps(book_offsets, indent=2), encoding="utf-8")

    meta = {
        "dataset": f"pg19:{split}",
        "tokenizer": "gpt2",
        "vocab_size": int(tok.vocab_size),
        "dtype": "uint16",
        "num_books": len(book_offsets),
        "total_tokens": total_toks,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[pg19] wrote {len(book_offsets)} books ({total_toks:,} tokens) -> {bin_path}")
    return meta


def prepare_synthetic_smoke(
    out_dir: Path,
    vocab_size: int = 1024,
    train_tokens: int = 200_000,
    val_tokens: int = 24_000,
    seed: int = 42,
) -> Dict[str, object]:
    """
    Generate a structured synthetic corpus with persistent long-range document topics
    (spanning 1024-token chapters) so SwarmLM v6.2 streaming memory & pipeline can be
    end-to-end verified locally in seconds without network access!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    num_topics = 16
    tokens_per_topic = vocab_size // num_topics

    def make_stream(n_toks: int) -> np.ndarray:
        out = np.empty(n_toks, dtype=np.uint16)
        pos = 0
        while pos < n_toks:
            topic = int(rng.integers(0, num_topics))
            chap_len = min(int(rng.integers(512, 1536)), n_toks - pos)
            base = topic * tokens_per_topic
            # 80% topic-specific tokens + 20% shared syntax tokens [0..31]
            is_topic = rng.random(chap_len) < 0.80
            toks = np.where(
                is_topic,
                base + rng.integers(0, tokens_per_topic, size=chap_len),
                rng.integers(0, min(32, vocab_size), size=chap_len),
            )
            out[pos : pos + chap_len] = toks.astype(np.uint16)
            pos += chap_len
        return out

    tr = make_stream(train_tokens)
    va = make_stream(val_tokens)
    _write_tokens_uint16(out_dir / "train.bin", [tr])
    _write_tokens_uint16(out_dir / "val.bin", [va])
    # Also write 4 synthetic "books" of 4096 tokens for PG-19 evaluator smoke testing
    book_toks = make_stream(4 * 4096)
    _write_tokens_uint16(out_dir / "pg19_test.bin", [book_toks])
    books = [
        {"book_idx": i, "title": f"synth_book_{i}", "start": i * 4096, "end": (i + 1) * 4096, "num_tokens": 4096}
        for i in range(4)
    ]
    (out_dir / "pg19_test_books.json").write_text(json.dumps(books, indent=2), encoding="utf-8")

    meta = {
        "dataset": "synthetic_smoke",
        "tokenizer": "synthetic",
        "vocab_size": vocab_size,
        "dtype": "uint16",
        "splits": {"train": train_tokens, "val": val_tokens},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[synthetic] wrote train={train_tokens:,}, val={val_tokens:,} -> {out_dir}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare uint16 memmap shards for SwarmLM v6.2 cloud scaling.")
    p.add_argument("--dataset", required=True, choices=["wikitext103", "fineweb_edu", "pg19", "synthetic"])
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--subset", default="sample-10BT", help="FineWeb-Edu subset (default: sample-10BT)")
    p.add_argument("--max-tokens", type=int, default=2_500_000_000, help="Max train tokens for fineweb_edu")
    p.add_argument("--val-tokens", type=int, default=2_000_000, help="Held-out val tokens for fineweb_edu")
    p.add_argument("--max-books", type=int, default=50, help="Max books for pg19")
    p.add_argument("--split", default="test", help="Split for pg19 (test or validation)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.dataset == "wikitext103":
        prepare_wikitext103(args.out_dir)
    elif args.dataset == "fineweb_edu":
        prepare_fineweb_edu(args.out_dir, subset=args.subset, max_tokens=args.max_tokens, val_tokens=args.val_tokens)
    elif args.dataset == "pg19":
        prepare_pg19(args.out_dir, split=args.split, max_books=args.max_books)
    elif args.dataset == "synthetic":
        prepare_synthetic_smoke(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
