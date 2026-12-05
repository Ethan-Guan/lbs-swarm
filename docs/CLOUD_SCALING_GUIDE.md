# SwarmLM v6.2 Cloud Scaling Playbook (Route C → Route B)

This guide covers end-to-end cloud GPU execution of **SwarmLM v6.2** (Grand-Unified Multi-Timescale Convex Streaming Blackboard + Developmental Surprise Clock + Strict Retirement-Gated Pruning) against a strictly depth- and parameter-matched RoPE + SwiGLU **MonoGPT** baseline.

## 1. Scale Presets & Exact Parameter Parity

| Preset | Target Hardware | Corpus | SwarmLM v6.2 (Init → Post-Prune) | MonoGPT Baseline | Parity Error | $O(1)$ Board State (`bf16`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `smoke_2m` | Local CPU / MPS | Synthetic | `1.211M` → `1.148M` (`2+2L`) | `1.211M` (`4L`) | `0.026%` | `768 B` |
| **`route_c_35m`** | **1× RTX 4090 24GB** | **WikiText-103 (103M tok)** | **`35.56M` → `35.31M` (`4+4L`)** | **`35.56M` (`10L`)** | **`0.010%`** | **`2.0 KB`** |
| **`route_b_125m`** | **1× H100 80GB / 4× A100** | **FineWeb-Edu (2.5B tok)** | **`126.11M` → `125.12M` (`6+6L`)** | **`126.06M` (`12L`)** | **`0.033%`** | **`4.0 KB`** |

## 2. Cloud Machine One-Time Environment Setup (FunHPC / AutoDL / RunPod)

Recommended cloud image: **`PyTorch 2.5.1` + `Python 3.11` + `CUDA 12.4`** (fallback: PyTorch `2.4–2.8` + Python `3.10/3.11` + CUDA `12.1/12.4`).

### Domestic China Platforms (FunHPC / AutoDL — Pre-configured Tsinghua PyPI + `hf-mirror.com`)
```bash
git clone https://github.com/Ethan-Guan/lbs-swarm.git
cd lbs-swarm
bash scripts/cloud/setup_cn_env.sh
```
Both `run_route_c_4090.sh` and `run_route_b_h100.sh` default to `HF_ENDPOINT=https://hf-mirror.com` automatically.

### International Platforms (RunPod / Lambda)
```bash
git clone https://github.com/Ethan-Guan/lbs-swarm.git
cd lbs-swarm
pip install -U numpy pyyaml pytest fastapi uvicorn transformers datasets
export HF_ENDPOINT=https://huggingface.co
PYTHONPATH=src pytest -v tests
```

## 3. Phase 1 — Route C Pre-Flight (`1× RTX 4090`, ~1.5–2 hrs, ~¥4–¥8)

Validates CUDA `bf16`, `torch.compile`, streaming memory gains, and throughput on **WikiText-103** before launching the 125M run:

```bash
bash scripts/cloud/run_route_c_4090.sh
```

Outputs:
- Checkpoints: `runs/route_c_35m_wt103/{swarm,mono}/{latest,best}.pt`
- Training curves: `runs/route_c_35m_wt103/{swarm,mono}/train_report.json`
- Evaluation (PG-19 64K streaming + LAMBADA): `results/v62_route_c_35m_eval.json`

## 4. Phase 2 — Route B Main-Track (`125M` GPT-2 Small on `FineWeb-Edu 2.5B`)

### Option A: 1× H100 80GB (~6–9 hrs total for both SwarmLM + MonoGPT)
```bash
bash scripts/cloud/run_route_b_h100.sh
```

### Option B: 4× RTX 4090 (24GB) or 4× A100 via PyTorch DDP
```bash
N_GPUS=4 MICRO_BS=16 GRAD_ACCUM=4 GRAD_CKPT=--grad-checkpoint \
  bash scripts/cloud/run_route_b_h100.sh
```

### Option C: Spot / Preemptible Instance Auto-Resume
All checkpoints are written atomically (`latest.pt` + `best.pt`). If a cloud instance preempts, resume seamlessly (even across post-prune Triad checkpoints!):
```bash
PYTHONPATH=src python3 scripts/train_swarmlm_v62_cloud.py \
  --arch swarm --preset route_b_125m \
  --data-dir data/fineweb_edu_2.5b --out-dir runs/route_b_125m_fineweb \
  --micro-batch-size 32 --grad-accum 8 --max-steps 19100 --amp bf16 --compile \
  --resume runs/route_b_125m_fineweb/swarm/latest.pt
```

## 5. Key v6.2 Engineering Upgrades Over v6.1
- **Full `bf16` AMP Precision Hygiene**: `WriteArbiter` novelty/softmax/slow-slot sigmoid, `SurpriseClockGate` EMA/cosine Z-scores, JEPA cosine, orthogonality, budget entropy, and cross-entropy all execute in `fp32` inside `autocast("cuda", dtype=torch.bfloat16)`.
- **Zero-Deadlock DDP**: Disabled Tier-2 burst parameters use `requires_grad=False`, and the `no_grad` counterfactual LOO pass runs on the unwrapped `raw_model` (`cf_model=raw_model`).
- **Strict Retirement-Gated Pruning**: `RetirementPruningTracker` never force-prunes an active specialist; `Explorer` is pruned only after `< 5%` bid for 2 consecutive evaluations, preserving all surviving AdamW momentum/variance buffers (`prune_agent_with_optimizer`).
- **Zero-RAM-Blowup Streaming**: `MemmapStreamBatcher` reads `uint16` `.bin` shards (`5.0 GB` for `2.5B` tokens) with disjoint DDP rank streams and exact step-level resume.
