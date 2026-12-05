#!/usr/bin/env bash
# ==============================================================================
# SwarmLM v6.2 — Route C Pre-Flight Launch Script (1x RTX 4090 24GB, ~1.5-2 hrs)
#
# Corpus : WikiText-103 (~103M train tokens, GPT-2 BPE 50,257 vocab)
# Scale  : SwarmLM v6.2 (35.56M init / 35.31M post-prune) vs MonoGPT (35.56M, 10L)
# Cost   : ~¥4–¥8 on AutoDL / ~$1 on RunPod
# ==============================================================================
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"
export TOKENIZERS_PARALLELISM=false
# Domestic China mirror acceleration (FunHPC / AutoDL); override with HF_ENDPOINT=https://huggingface.co if abroad
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

DATA_DIR="${DATA_DIR:-data/wikitext103}"
PG19_DIR="${PG19_DIR:-data/pg19_eval}"
OUT_DIR="${OUT_DIR:-runs/route_c_35m_wt103}"
RES_OUT="${RES_OUT:-results/v62_route_c_35m_eval.json}"
SEED="${SEED:-42}"

echo "[Route C] Step 1/3: Preparing WikiText-103 + PG-19 eval shards..."
if [[ ! -f "${DATA_DIR}/train.bin" ]]; then
  python3 scripts/prepare_cloud_datasets.py --dataset wikitext103 --out-dir "${DATA_DIR}"
fi
if [[ ! -f "${PG19_DIR}/pg19_test.bin" ]]; then
  python3 scripts/prepare_cloud_datasets.py --dataset pg19 --max-books 30 --out-dir "${PG19_DIR}"
fi

echo "[Route C] Step 2/3: Training SwarmLM v6.2 (35M) & matched MonoGPT (35M) on 1x GPU..."
# micro_bs=16 * seq_len=512 * grad_accum=4 = 32,768 tok/step
# 6,500 steps ≈ 213M tokens (~2.0 epochs over WikiText-103)
python3 scripts/train_swarmlm_v62_cloud.py \
  --arch both \
  --preset route_c_35m \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --micro-batch-size 16 \
  --eval-batch-size 16 \
  --grad-accum 4 \
  --max-steps 6500 \
  --warmup-steps 300 \
  --lr 6e-4 \
  --amp bf16 \
  --compile \
  --log-every 50 \
  --eval-every 500 \
  --save-every 500 \
  --max-eval-steps 60 \
  --seed "${SEED}"

echo "[Route C] Step 3/3: Evaluating PG-19 Long-Book Streaming (4K/16K/64K) + LAMBADA..."
python3 scripts/eval_swarmlm_v62_benchmarks.py \
  --swarm-ckpt "${OUT_DIR}/swarm/best.pt" \
  --mono-ckpt "${OUT_DIR}/mono/best.pt" \
  --pg19-dir "${PG19_DIR}" \
  --pg19-seq-len 512 \
  --pg19-max-books 20 \
  --pg19-max-tokens-per-book 65536 \
  --downstream lambada \
  --downstream-limit 1000 \
  --amp bf16 \
  --out "${RES_OUT}"

echo "[Route C] COMPLETE! Report saved to ${RES_OUT}"
