# LBS-Swarm: Native Multi-Agent Neural Reasoning via Differentiable Latent Blackboards

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)]()
[![PyTorch 2.8+](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c.svg)]()
[![Apple Silicon MPS](https://img.shields.io/badge/Accelerated-Apple%20MPS%20%2F%20CUDA-blueviolet.svg)]()

**LBS-Swarm** (*Latent-Blackboard Heterogeneous Swarm*) is an open-source research framework and deployable observatory exploring a **native multi-agent neural paradigm** as an alternative to monolithic Transformers and prompt-chained LLM wrappers.

Rather than wrapping a single pretrained LLM in natural-language role-play prompts, LBS-Swarm trains a collective of **architecturally heterogeneous micro-agents** communicating iteratively through a **shared differentiable latent blackboard**, governed by a **slot-gated write auction**, **Zero-Centered Counterfactual Leave-One-Out (LOO) credit**, and a **v3.0 task-conditioned Top-$k$ `SwarmTeamRouter`**.

---

## Key Highlights (Apple M6 16GB MPS Reproducible Results)

| Benchmark | Regime | LBS-Swarm (Ours) | Param-Matched Monolithic (1×) | 2× Monolithic | Key Emergent Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Multi-Hop Symbolic Logic** | From Scratch (1.60M) | **84.30%** OOD (5–8 hops) | 82.47% | 82.80% (3.20M) | Beats 2× monolithic on OOD depth |
| **Mini-ARC 6×6 Grid Induction** | From Scratch (1.24M–1.60M) | **29.24%** Exact Match | 15.40% | 16.52% (3.20M) | Nearly 2× exact match; **+10.6%** Critic LOO drop |
| **Real Python Bug Localization** | From Scratch v3.0 (1.77M) | **51.20%** OOD Top-1 (`T=6`) | 49.55% | 45.87% (3.53M) | Spontaneously routes loop bugs → `Memory (82%) + Formalizer (84%)` |
| **AI2 ARC-Easy / Challenge** | Mainstream LLM (`SmolLM2-135M` + 2.74M) | **67.09%** Easy / **36.52%** Chal (`T=8`) | 65.36% / 36.86% | 31.82% / 29.10% | Strictly monotonic `T=1→8` scaling; **+5.8%** `Formalizer` on Challenge |
| **WikiText-2 Causal LM (`SwarmLM v4.1`)** | From Scratch (4.96M vs 5.00M RoPE+SwiGLU GPT) | **87.19 PPL** (`1.8475` BPB) | 91.15 PPL (`1.8659` BPB) | 96.27 PPL (`8.42M`) | **-3.96 Test PPL** vs matched GPT; `Memory+Formalizer+Critic` triad emerges |

---

## Architecture Overview

1. **6-Agent Heterogeneous Cognitive Gene Pool (`src/lbs_swarm/core/agents.py`)**:
   - `Explorer_A / Explorer_B`: Global multi-head self-attention + SwiGLU hypothesis proposers
   - `Formalizer`: Gated bilinear relational message passing for multi-hop symbolic binding
   - `Axial-2D Spatialist`: Local 3×3 Conv2D + Row-wise & Column-wise Axial Self-Attention (1D multi-scale conv for sequences)
   - `Memory`: GRU-gated sequential state accumulator for variable/loop tracing
   - `Peer-Aware Critic`: Two-phase contrastive discrepancy detector auditing tentative peer consensus against context constraints
2. **v3.0 Dynamic Team Router (`src/lbs_swarm/core/router.py`)**: Straight-Through Top-$k$ specialist selection + Switch-style load balancing.
3. **Slot-Gated Write Arbiter (`src/lbs_swarm/core/arbiter.py`)**: Novelty+energy write auction, per-slot equilibrium gate, adaptive early exit, and exact counterfactual agent silencing (`mask_agent_id`).
4. **Zero-Centered Counterfactual LOO Credit (`src/lbs_swarm/training/losses.py`)**: Centers marginal-utility credit targets at $1/K$ with a survival floor ($0.08$), curing early starvation and dead-agent mode collapse.

---

## Quick Start

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
.venv/bin/pip install torch numpy pyyaml pytest fastapi uvicorn transformers datasets safetensors

# 2. Run unit test suite (13 tests: gradient flow, parameter parity, STE routing, Python exec verification)
.venv/bin/pytest -v

# 3. Launch the interactive Swarm Observatory console
.venv/bin/uvicorn lbs_swarm.server.app:app --host 127.0.0.1 --port 8765
# Open http://127.0.0.1:8765 in your browser
```

### Reproducing All Four Paper Benchmarks (Apple MPS / CUDA / CPU)

```bash
# Benchmark 1: Multi-Hop Symbolic Logic (4,000 samples, M1-M5)
.venv/bin/python scripts/run_ablation.py --config configs/logic_v22_full_mps.yaml --out results/logic_v22_full_mps_ablation.json --save-ckpt checkpoints/logic_m5_v22_full.pt

# Benchmark 2: Mini-ARC 6x6 Grid Induction (4,000 samples, M1-M5)
.venv/bin/python scripts/run_ablation.py --config configs/mini_arc_v22_full_mps.yaml --out results/mini_arc_v22_full_mps_ablation.json --save-ckpt checkpoints/mini_arc_m5_v22_full.pt

# Benchmark 3: v3.0 Dynamic Swarm Real Executable Python Bug Localization
.venv/bin/python scripts/run_v3_code_benchmark.py --device mps --train-samples 4000 --epochs 22 --d-model 112

# Benchmark 4: Mainstream LLM Benchmark (Official HuggingFace AI2 ARC-Easy & ARC-Challenge)
.venv/bin/python scripts/run_ai2_arc_benchmark.py --model-id HuggingFaceTB/SmolLM2-135M --device mps --epochs 18 --d-model 144
```

---

## Paper & Documentation

- **Camera-ready LaTeX Manuscript**: [`paper/lbs_swarm_paper.tex`](paper/lbs_swarm_paper.tex) & [`paper/references.bib`](paper/references.bib)
- **Markdown Paper Twin**: [`paper/lbs_swarm_paper.md`](paper/lbs_swarm_paper.md)
- **Engineering Architecture Spec**: [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md)

## License

Released under the [MIT License](LICENSE).
