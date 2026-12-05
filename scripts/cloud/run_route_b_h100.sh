#!/usr/bin/env bash
# ==============================================================================
# SwarmLM v6.2 — Route B Main-Track GPT-2 Small Launch Script (1x H100 / N-GPU DDP)
#
# Corpus : FineWeb-Edu 2.5B tokens (Chinchilla-optimal for 125M parameters!)
# Scale  : SwarmLM v6.2 (126.1M init / 125.1M post-prune, 6+6=12L, 4KB O(1) board)
#          vs MonoGPT (126.1M, 12L d_ff=2136, exact 0.033% parity)
# Eval   : PG-19 4K/16K/64K Streaming (Carry/AlwaysOn/Cold/Shuffled) +
#          LAMBADA + HellaSwag + PIQA + ARC-Easy (Zero-Shot)
#
# Usage:
#   Single H100 80GB:  bash scripts/cloud/run_route_b_h100.sh
#   4x A100/4090 DDP:  N_GPUS=4 MICRO_BS=16 GRAD_ACCUM=4 GRAD_CKPT=--grad-checkpoint bash scripts/cloud/run_route_b_h100.sh
# ==============================================================================
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-src}"
export TOKENIZERS_PARALLELISM=false
# Domestic China mirror acceleration (FunHPC / AutoDL); override with HF_ENDPOINT=https://huggingface.co if abroad
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

N_GPUS="${N_GPUS:-1}"
MICRO_BS="${MICRO_BS:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
GRAD_CKPT="${GRAD_CKPT:-}"
MAX_TOKENS="${MAX_TOKENS:-2500000000}"
DATA_DIR="${DATA_DIR:-data/fineweb_edu_2.5b}"
PG19_DIR="${PG19_DIR:-data/pg19_eval}"
OUT_DIR="${OUT_DIR:-runs/route_b_125m_fineweb}"
RES_OUT="${RES_OUT:-results/v62_route_b_125m_eval.json}"
SEED="${SEED:-42}"

# Global batch = N_GPUS * MICRO_BS * GRAD_ACCUM * 512 tokens
# Default 1x H100: 1 * 32 * 8 * 512 = 131,072 tok/step -> 19,100 steps = 2.50B tokens!
MAX_STEPS="${MAX_STEPS:-19100}"

echo "[Route B] Step 1/3: Preparing FineWeb-Edu (${MAX_TOKENS} tokens) + PG-19 eval shards..."
if [[ ! -f "${DATA_DIR}/train.bin" ]]; then
  python3 scripts/prepare_cloud_datasets.py \
    --dataset fineweb_edu \
    --source "${FINEWEB_SOURCE:-modelscope}" \
    --max-tokens "${MAX_TOKENS}" \
    --out-dir "${DATA_DIR}"
fi
if [[ ! -f "${PG19_DIR}/pg19_test.bin" ]]; then
  python3 scripts/prepare_cloud_datasets.py --dataset pg19 --max-books 50 --out-dir "${PG19_DIR}"
fi

LAUNCH_CMD=(python3)
if (( N_GPUS > 1 )); then
  LAUNCH_CMD=(torchrun --standalone --nproc_per_node="${N_GPUS}")
fi

echo "[Route B] Step 2/3: Training SwarmLM v6.2 (125M) & matched MonoGPT (125M) on ${N_GPUS}x GPU..."
"${LAUNCH_CMD[@]}" scripts/train_swarmlm_v62_cloud.py \
  --arch both \
  --preset route_b_125m \
  --data-dir "${DATA_DIR}" \
  --out-dir "${OUT_DIR}" \
  --micro-batch-size "${MICRO_BS}" \
  --eval-batch-size 16 \
  --grad-accum "${GRAD_ACCUM}" \
  --max-steps "${MAX_STEPS}" \
  --warmup-steps 800 \
  --lr 6e-4 \
  --amp bf16 \
  --compile \
  ${GRAD_CKPT} \
  --log-every 50 \
  --eval-every 1000 \
  --save-every 1000 \
  --max-eval-steps 100 \
  --seed "${SEED}"

echo "[Route B] Step 3/3: Running Full Benchmark Suite (PG-19 64K + LAMBADA + HellaSwag + PIQA + ARC-Easy)..."
python3 scripts/eval_swarmlm_v62_benchmarks.py \
  --swarm-ckpt "${OUT_DIR}/swarm/best.pt" \
  --mono-ckpt "${OUT_DIR}/mono/best.pt" \
  --pg19-dir "${PG19_DIR}" \
  --pg19-seq-len 512 \
  --pg19-max-books 40 \
  --pg19-max-tokens-per-book 65536 \
  --downstream lambada,hellaswag,piqa,arc_easy \
  --amp bf16 \
  --out "${RES_OUT}"

echo "[Route B] COMPLETE! Full NeurIPS/ICLR main-track report saved to ${RES_OUT}"
