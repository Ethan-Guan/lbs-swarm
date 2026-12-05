#!/usr/bin/env bash
# ==============================================================================
# SwarmLM v6.2 — Domestic Cloud (FunHPC / AutoDL) 1-Click Environment Setup
# Auto-uses platform default mirror -> Aliyun -> Tsinghua fallback, and sets hf-mirror.com.
# Does NOT require fastapi/uvicorn (cloud nodes only run training & benchmark eval).
# ==============================================================================
set -euo pipefail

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

echo "[CN Setup] Checking required training/eval packages..."
MISSING=$(python3 - <<'EOF'
import importlib
pkgs = {
    "numpy": "numpy",
    "yaml": "pyyaml",
    "pytest": "pytest",
    "transformers": "transformers",
    "datasets": "datasets",
    "huggingface_hub": "huggingface_hub",
}
miss = []
for mod, pip_name in pkgs.items():
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(pip_name)
print(" ".join(miss))
EOF
)

if [[ -n "${MISSING}" ]]; then
  echo "[CN Setup] Installing missing packages: ${MISSING}"
  if ! pip install ${MISSING}; then
    echo "[CN Setup] Default pip index failed, trying Aliyun mirror..."
    if ! pip install -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com ${MISSING}; then
      echo "[CN Setup] Aliyun failed, trying Tsinghua mirror..."
      pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn ${MISSING}
    fi
  fi
else
  echo "[CN Setup] All required packages already installed!"
fi

echo "[CN Setup] Running core & v6.2 verification test suite..."
PYTHONPATH=src pytest -q tests

echo "[CN Setup] DONE! HF_ENDPOINT=${HF_ENDPOINT}"
echo "Next:"
echo "  Route C (4090) : tmux new -s route_c 'bash scripts/cloud/run_route_c_4090.sh'"
echo "  Route B (H100) : tmux new -s route_b 'bash scripts/cloud/run_route_b_h100.sh'"
