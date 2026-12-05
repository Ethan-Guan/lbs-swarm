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
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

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


def _fast_download_file(url: str, dst: Path, num_conns: int = 16) -> None:
    """
    Download a large file using aria2c (if available) or a built-in multi-connection HTTP Range
    downloader (16 threads) so mainland China mirrors (hf-mirror.com) run at full line speed!
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"[download] reusing existing {dst.name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)
        return

    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("aria2c"):
        print(f"[download] aria2c ({num_conns}x) -> {dst.name}", flush=True)
        cmd = [
            "aria2c",
            "-x",
            str(num_conns),
            "-s",
            str(num_conns),
            "-k",
            "8M",
            "-c",
            "--file-allocation=none",
            "--summary-interval=10",
            "-d",
            str(dst.parent),
            "-o",
            tmp.name,
            url,
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp, dst)
        return

    # Probe with GET Range: bytes=0-0 (avoids S3/CDN presigned-URL method mismatch on HEAD!)
    probe_req = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-0", "User-Agent": "Mozilla/5.0"},
    )
    total_size = 0
    final_url = url
    supports_range = False
    with urllib.request.urlopen(probe_req, timeout=30) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            try:
                total_size = int(cr.split("/")[-1])
                supports_range = total_size > 0
            except ValueError:
                total_size = 0
        if total_size <= 0:
            total_size = int(resp.headers.get("Content-Length", "0"))

    if not supports_range or total_size <= 0:
        print(f"[download] single-stream -> {dst.name}", flush=True)
        urllib.request.urlretrieve(final_url, tmp)
        os.replace(tmp, dst)
        return

    chunk_size = 16 * 1024 * 1024  # 16 MB per range task
    ranges = [(s, min(s + chunk_size - 1, total_size - 1)) for s in range(0, total_size, chunk_size)]
    with open(tmp, "wb") as f:
        f.truncate(total_size)

    t0 = time.time()
    done_bytes = 0
    print(f"[download] {num_conns}x parallel HTTP Range -> {dst.name} ({total_size / 1e9:.2f} GB)", flush=True)

    def fetch_range(start_end: tuple) -> int:
        s, e = start_end
        cur_url = final_url
        for attempt in range(5):
            try:
                r = urllib.request.Request(
                    cur_url,
                    headers={"Range": f"bytes={s}-{e}", "User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.urlopen(r, timeout=60) as resp:
                    data = resp.read()
                if len(data) != (e - s + 1):
                    raise IOError(f"Short read {len(data)} != {e - s + 1}")
                with open(tmp, "r+b") as f_out:
                    f_out.seek(s)
                    f_out.write(data)
                return len(data)
            except Exception:
                # Re-resolve original URL on retry in case signed CDN auth_key expired
                cur_url = url
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_conns) as ex:
        for i, n_bytes in enumerate(ex.map(fetch_range, ranges), 1):
            done_bytes += n_bytes
            if i % 8 == 0 or done_bytes == total_size:
                dt = max(time.time() - t0, 1e-3)
                mb_s = done_bytes / 1e6 / dt
                pct = 100.0 * done_bytes / total_size
                print(
                    f"  [{dst.name}] {done_bytes / 1e9:.2f}/{total_size / 1e9:.2f} GB ({pct:.1f}%) @ {mb_s:.1f} MB/s",
                    flush=True,
                )

    os.replace(tmp, dst)


def _fineweb_shard_urls(subset_path: str, fname: str, source: str) -> List[str]:
    """Return ordered mirror URLs for a FineWeb-Edu parquet shard (ModelScope CN CDN first by default)."""
    ms_url = f"https://modelscope.cn/datasets/HuggingFaceFW/fineweb-edu/resolve/master/{subset_path}/{fname}"
    hfm_url = f"https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-edu/resolve/main/{subset_path}/{fname}"
    hf_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/{subset_path}/{fname}"
    if source == "modelscope":
        return [ms_url, hfm_url, hf_url]
    if source == "hf_mirror":
        return [hfm_url, ms_url, hf_url]
    if source == "hf":
        return [hf_url, hfm_url, ms_url]
    # Auto: prefer ModelScope when domestic HF_ENDPOINT is set
    hf_ep = os.environ.get("HF_ENDPOINT", "")
    if "hf-mirror" in hf_ep:
        return [ms_url, hfm_url, hf_url]
    return [hf_url, ms_url, hfm_url]


def prepare_fineweb_edu(
    out_dir: Path,
    subset: str = "sample-10BT",
    max_tokens: int = 2_500_000_000,
    val_tokens: int = 2_000_000,
    parquet_dir: Optional[Path] = None,
    num_conns: int = 16,
    keep_parquets: bool = False,
    source: str = "modelscope",
) -> Dict[str, object]:
    """
    Fast parallel parquet downloader + multi-core Rust tokenizer for FineWeb-Edu.
    Downloads only the exact parquet shards needed (4 shards = ~8.6 GB for 2.5B tokens)
    using 16 parallel connections from ModelScope China CDN (with hf-mirror/HF fallback),
    then tokenizes locally with pyarrow + Rust BPE.
    """
    import pyarrow.parquet as pq

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = _load_gpt2_tokenizer()
    eos_id = int(tok.eos_token_id)

    t0 = time.time()
    subset_path = "sample/10BT" if subset == "sample-10BT" else subset.replace("-", "/")

    # Each sample-10BT shard holds ~700M tokens; pick minimal shard count + 1 safety margin
    est_shards = min(14, max(1, math.ceil((max_tokens + val_tokens) / 650_000_000)))
    pq_dir = parquet_dir if parquet_dir is not None else (out_dir / "_parquets")
    pq_dir.mkdir(parents=True, exist_ok=True)

    if parquet_dir is not None and list(pq_dir.glob("*.parquet")):
        shard_paths = sorted(pq_dir.glob("*.parquet"))
        print(f"[fineweb_edu] using {len(shard_paths)} local parquet shards in {pq_dir}", flush=True)
    else:
        shard_paths = []
        for idx in range(est_shards):
            fname = f"{idx:03d}_00000.parquet"
            dst = pq_dir / fname
            last_err: Optional[Exception] = None
            for cand_url in _fineweb_shard_urls(subset_path, fname, source=source):
                try:
                    print(f"[fineweb_edu] source={cand_url.split('/')[2]} -> {fname}", flush=True)
                    _fast_download_file(cand_url, dst, num_conns=num_conns)
                    last_err = None
                    break
                except Exception as exc:
                    print(f"[fineweb_edu] mirror failed ({exc}), trying next mirror...", flush=True)
                    last_err = exc
            if last_err is not None:
                raise last_err
            shard_paths.append(dst)

    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"
    val_written = 0
    train_written = 0
    docs_seen = 0

    buf: List[int] = []
    flush_thresh = 4_000_000

    with open(val_path, "wb") as f_val, open(train_path, "wb") as f_train:
        for sp in shard_paths:
            if train_written >= max_tokens:
                break
            print(f"[fineweb_edu] tokenizing {sp.name}...", flush=True)
            pf = pq.ParquetFile(sp)
            for rb in pf.iter_batches(batch_size=1024, columns=["text"]):
                texts = [t for t in rb.column(0).to_pylist() if t]
                if not texts:
                    continue
                docs_seen += len(texts)
                enc = tok(texts, add_special_tokens=False)["input_ids"]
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

            if not keep_parquets and parquet_dir is None:
                try:
                    sp.unlink()
                except OSError:
                    pass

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
    print(f"[fineweb_edu] DONE! train={train_written:,} tokens, val={val_written:,} tokens.", flush=True)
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
    p.add_argument("--parquet-dir", type=Path, default=None, help="Optional pre-downloaded parquet dir for fineweb_edu")
    p.add_argument("--source", choices=["modelscope", "hf_mirror", "hf", "auto"], default="modelscope", help="Download mirror for fineweb_edu (default: modelscope Alibaba CN CDN)")
    p.add_argument("--num-conns", type=int, default=16, help="Concurrent HTTP connections for fast parquet download")
    p.add_argument("--keep-parquets", action="store_true", help="Keep downloaded parquet files after tokenizing")
    p.add_argument("--max-books", type=int, default=50, help="Max books for pg19")
    p.add_argument("--split", default="test", help="Split for pg19 (test or validation)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.dataset == "wikitext103":
        prepare_wikitext103(args.out_dir)
    elif args.dataset == "fineweb_edu":
        prepare_fineweb_edu(
            args.out_dir,
            subset=args.subset,
            max_tokens=args.max_tokens,
            val_tokens=args.val_tokens,
            parquet_dir=args.parquet_dir,
            num_conns=args.num_conns,
            keep_parquets=args.keep_parquets,
            source=args.source,
        )
    elif args.dataset == "pg19":
        prepare_pg19(args.out_dir, split=args.split, max_books=args.max_books)
    elif args.dataset == "synthetic":
        prepare_synthetic_smoke(args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
