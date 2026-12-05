<div align="center">

# LBS-Swarm & SwarmLM
### Native Multi-Agent Neural Reasoning, Surprise-Driven Asynchronous Clocks, and Infinite-Horizon Streaming Blackboards

**English** | [简体中文](README_ZH.md) | [Paper (EN)](paper/lbs_swarm_paper.md) | [中文论文](paper/lbs_swarm_paper_zh.md) | [Overleaf / arXiv Bundle](paper/lbs_swarm_arxiv_overleaf.zip)

[![CI](https://github.com/Ethan-Guan/lbs-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ethan-Guan/lbs-swarm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)]()
[![PyTorch 2.8+](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c.svg)]()
[![Apple Silicon MPS](https://img.shields.io/badge/Hardware-Apple%20MPS%20%2F%20CUDA-blueviolet.svg)]()

</div>

**LBS-Swarm** (*Latent-Blackboard Heterogeneous Swarm*) and **SwarmLM** explore a **first-principles native multi-agent neural paradigm**—training architecturally heterogeneous micro-agents end-to-end over a shared differentiable latent blackboard rather than chaining prompt-wrapped monolithic LLMs.

From v2.2 through **v6.1**, the project integrates four synergistic architectural breakthroughs into a single cohesive system:
1. **Heterogeneous Neural Collectives + Zero-Centered Counterfactual LOO Credit (v2.2–v3.0)** — eliminating dead-agent collapse and enabling emergent task-conditioned routing.
2. **Dual-Clock Generative `SwarmLM` + Chunk-JEPA + Developmental Scaffold Pruning + Zero-Overhead Logit Lens (v4.0–v4.3)** — pruning retired `Explorer` post-bootstrap with `Δ ≈ 0.00–0.11` PPL zero-shot loss.
3. **Free-Energy Surprise-Triggered Asynchronous Slow Clock (v5.0–v5.1)** — ~390-parameter predictive interrupt controller that sleeps on smooth prose and wakes on semantic shifts (**+56.0%** measured `B=1` streaming speedup on Apple M6 MPS).
4. **Infinite-Horizon Multi-Timescale Streaming Blackboard (v6.0–v6.1)** — +6-parameter log-spaced slot inertia + provably norm-bounded **Selective Convex Memory Update** carrying **1.9 KB** $O(1)$ persistent state across **1,444 consecutive windows (370K tokens)** with `< 0.07%` norm drift.

<p align="center">
  <img src="paper/figures/fig1_architecture.png" alt="Grand-Unified SwarmLM v6.1 Architecture" width="96%"/>
</p>

---

## Six Verifiable Benchmarks (Apple M6 16GB MPS, Strict 0.00%–0.06% Param Parity)

| Benchmark | Regime | LBS-Swarm / SwarmLM (Ours) | Param-Matched Monolithic ($1\times$) | Larger Monolithic ($2\times$) | Key Emergent Finding |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Multi-Hop Symbolic Logic** | From Scratch (`1.60M`) | **84.30%** OOD (5–8 hops) | 82.47% | 82.80% (`3.20M`) | Beats $2\times$ monolithic on unseen depths |
| **2. Mini-ARC 6×6 Grid Induction** | From Scratch (`1.24M–1.60M`) | **29.24%** Exact Match | 15.40% | 16.52% (`3.20M`) | Nearly $2\times$ EM; **+10.60%** Critic LOO |
| **3. Real Python Bug Localization** | From Scratch v3.0 (`1.77M`) | **51.20%** OOD Top-1 (`T=6`) | 49.55% | 45.87% (`3.53M`) | Loop bugs → `Memory (82%) + Formalizer (84%)` |
| **4. Official AI2 ARC (`SmolLM2-135M`)** | Mainstream LLM (`+2.74M`) | **67.09%** Easy / **36.52%** Chal | 65.36% / 36.86% | 31.82% / 29.10% | Strictly monotonic `T=1→8`; `+5.8%` `Formalizer` |
| **5. Beyond-Window Dual Memory (`W=32`)** | 3-Seed OOD (`1.55M`, up to `18×W`) | **100% ID / 96.7–98.4%** @ `18×W` | 5.8%–6.1% (chance) | UniformSlots: 5.7% | **Exact orthogonal Double Dissociation** (+6 params) |
| **6. Official WikiText-2 (`SwarmLM v4.1–v6.1`)** | 3-Seed × 8ep (`4.73M` post-prune) | **81.26±1.64** C0 (`64.74` / **`62.12`**) | 84.80±0.20 C0 (`4.83M` 9L) | 91.15 (`7L`, v4.1 `87.19`) | **3/3 seed `-3.54` C0 win** (`-100K` smaller); `<0.07%` 370K drift |

---

## Visual Highlights (Generated Directly from Raw M6 MPS JSONs)

### 1. Official WikiText-2 Progression (`-40.9 PPL`) & 3-Seed Cross-Window Boundary Victory
`SwarmLM v6.1` (`4.73M` post-prune, **100K fewer parameters** than LLaMA-ratio 9L `MonoGPT` `4.83M`) wins cross-window boundary Chunk-0 PPL on **3/3 seeds** (`-3.54` PPL at `W=256`, `-3.46` PPL at `W=128`), sweeps every metric on Seed 42 (`64.74` vs `65.55`), and reaches **`62.12 PPL`** at `43.5%` wake in Grand-Unified Stage B.

<p align="center">
  <img src="paper/figures/fig2_wikitext2_main.png" alt="WikiText-2 Progression and 3-Seed Boundary Victory" width="96%"/>
</p>

### 2. Free-Energy Surprise Clock: Predictive Processing on Real Prose & `+56.0%` Hardware Speedup
On WikiText-2's Du Fu biography, System-2 sleeps across smooth prose (`0` Swarm FLOPs) and triggers a **94.3%** interrupt (`2.7×` JEPA spike) directly on `"= = = Early years = = ="` and **78.6%** on `"Du Shenyan"`. Combined with v4.3 zero-shot `Explorer` pruning (`Δ = +0.00 PPL`), zero-sync `B=1` streaming achieves up to **`+56.0%`** real Apple M6 MPS throughput gain (`6,010 → 9,376 tok/s`).

<p align="center">
  <img src="paper/figures/fig3_surprise_clock.png" alt="Surprise-Triggered Clock and B=1 Speedup" width="96%"/>
</p>

### 3. Breaking the Attention-Window Barrier (`18×W`) & Exact Orthogonal Double Dissociation
Adding just **+6 parameters** (log-spaced slot inertia + Selective Convex Update) enables **96.7%–98.4%** zero-shot episodic recall at **`18×` beyond the attention window** (`576` tokens), while symmetric slots (`5.7%`) and `MonoGPT` (`6.1%`) collapse to chance. Ablating slots `0..2` drops Episodic `-95.2%` / Local `-0.4%`; ablating slots `3..5` drops Episodic `0.0%` / Local `-36.2%`.

<p align="center">
  <img src="paper/figures/fig4_beyond_window_dissociation.png" alt="Beyond-Window Recall and Double Dissociation" width="96%"/>
</p>

### 4. 1,444-Window (370K-Token) Infinite-Horizon Stability & Specialist LOO Essentiality Surge
Across 1,444 consecutive zero-reset test windows (370K tokens), blackboard norms stay strictly bounded (`8.5238 / 8.5248 / 8.5296`, **`< 0.07%` drift**), while specialist counterfactual LOO reliance surges **`5.8× → 22×`** from v4.1 (`+1.32` PPL) to v6.1 (`+10.97` to `+29.43` PPL).

<p align="center">
  <img src="paper/figures/fig5_stability_and_loo.png" alt="1444-Window Stability and Specialist LOO Surge" width="96%"/>
</p>

---

## Overleaf & arXiv Ready Paper Package

Everything required to compile the publication-ready PDF with embedded vector figures and 32 BibTeX references is packaged in `paper/`:

- **Overleaf All-in-One ZIP (English `pdfLaTeX` + Chinese `XeLaTeX`)**: [`paper/lbs_swarm_arxiv_overleaf.zip`](paper/lbs_swarm_arxiv_overleaf.zip)
  - Upload directly via **Overleaf → New Project → Upload Project** (`main.tex` with `pdfLaTeX` for English; `main_zh.tex` with `XeLaTeX` for Chinese).
- **Direct arXiv Upload Archive (Single Top-Level `main.tex`)**: [`paper/lbs_swarm_arxiv_overleaf.tar.gz`](paper/lbs_swarm_arxiv_overleaf.tar.gz)
- **Standalone Manuscripts**: [`paper/lbs_swarm_paper.tex`](paper/lbs_swarm_paper.tex) | [`paper/lbs_swarm_paper_zh.tex`](paper/lbs_swarm_paper_zh.tex) | [`paper/lbs_swarm_paper.md`](paper/lbs_swarm_paper.md) | [`paper/lbs_swarm_paper_zh.md`](paper/lbs_swarm_paper_zh.md) | [`paper/references.bib`](paper/references.bib)

---

## Quick Start & Reproducing All Benchmarks

```bash
# 1. Setup virtual environment
python3 -m venv .venv
.venv/bin/pip install torch numpy pyyaml pytest fastapi uvicorn transformers datasets tokenizers matplotlib

# 2. Run full 22-test suite (strict causality, STE<->sparse equivalence, 100-win stability, pruning, Logit Lens)
PYTHONPATH=src .venv/bin/pytest -v tests

# 3. Launch the interactive 4-tab Swarm Observatory web console
PYTHONPATH=src .venv/bin/uvicorn lbs_swarm.server.app:app --host 127.0.0.1 --port 8765

# 4. Regenerate all 5 vector PDF/PNG paper figures & repackage Overleaf/arXiv bundles
PYTHONPATH=src .venv/bin/python scripts/generate_paper_figures.py
PYTHONPATH=src .venv/bin/python scripts/package_arxiv_overleaf.py
```

### Reproducing Key v4.1–v6.1 Experiments (Apple MPS / CUDA / CPU)

```bash
# v4.3 Developmental Scaffold Pruning + Zero-Overhead Blackboard Logit Lens Probe
PYTHONPATH=src .venv/bin/python scripts/run_swarmlm_v43_scaffold_pruning.py --device mps

# v5.1 Developmental-Warmup Surprise Clock + Real B=1 Zero-Sync Streaming Speedup
PYTHONPATH=src .venv/bin/python scripts/run_swarmlm_v51_dev_warmup_clock.py --device mps

# v6.0/v6.1 3-Seed Beyond-Window Dual-Timescale Memory & Double Dissociation
PYTHONPATH=src .venv/bin/python scripts/run_v61_multiseed_beyond_window.py --device mps --seeds 42 137 2026

# v6.1 Main-Track 3-Seed x 8-Epoch Official WikiText-2 Showdown + Stage B Grand-Unified Audit
PYTHONPATH=src .venv/bin/python scripts/run_v61_multiseed_wikitext2.py --device mps --seeds 42 137 2026 --epochs 8
```

---

## Citation

```bibtex
@misc{ethan2026lbsswarm,
  title  = {LBS-Swarm \& SwarmLM: Native Multi-Agent Neural Reasoning, Surprise-Driven Asynchronous Clocks, and Infinite-Horizon Streaming Blackboards},
  author = {Ethan-Guan and LBS-Swarm Contributors},
  year   = {2026},
  url    = {https://github.com/Ethan-Guan/lbs-swarm}
}
```

## License

Released under the [MIT License](LICENSE).
