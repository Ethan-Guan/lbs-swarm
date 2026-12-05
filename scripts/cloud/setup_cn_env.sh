#!/usr/bin/env bash
# ==============================================================================
# SwarmLM v6.2 — Domestic Cloud (FunHPC / AutoDL) 1-Click Environment Setup
# Uses Tsinghua PyPI mirror + hf-mirror.com for fast mainland China downloads.
# ==============================================================================
set -euo pipefail

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false

echo "[CN Setup] Checking Python, PyTorch, and CUDA GPU..."
python3 - <<'EOF'
import sys, torch
print(f"  Python  : {sys.version.split()[0]}")
print(f"  PyTorch : {torch.__version__}")
print(f"  CUDA    : {torch.version.cuda} (available={torch.cuda.is_available()})")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}   : {p.name} ({p.total_memory / 1024**3:.1f} GB)")
major, minor = map(int, torch.__version__.split("+")[0].split(".")[:2])
assert (major, minor) >= (2, 3), f"PyTorch >= 2.3 required, got {torch.__version__}"
EOF

echo "[CN Setup] Installing project dependencies via Tsinghua PyPI mirror..."
pip install -U -i "${PIP_INDEX_URL}" numpy pyyaml pytest fastapi uvicorn transformers datasets huggingface_hub

echo "[CN Setup] Running 26-test verification suite..."
PYTHONPATH=src pytest -q tests

echo "[CN Setup] DONE! HF_ENDPOINT=${HF_ENDPOINT}"
echo "Next:"
echo "  Route C (4090) : tmux new -s route_c 'bash scripts/cloud/run_route_c_4090.sh'"
echo "  Route B (H100) : tmux new -s route_b 'bash scripts/cloud/run_route_b_h100.sh'"
