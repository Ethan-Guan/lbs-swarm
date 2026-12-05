# LBS-Swarm & SwarmLM: Native Multi-Agent Neural Reasoning, Surprise-Driven Asynchronous Clocks, and Infinite-Horizon Streaming Blackboards

**Authors**: Ethan-Guan & LBS-Swarm Open Research Project  
**Repository & Observatory**: https://github.com/Ethan-Guan/lbs-swarm  
**Versions**: **English** | [简体中文](lbs_swarm_paper_zh.md) | [LaTeX (EN)](lbs_swarm_paper.tex) | [LaTeX (ZH / XeLaTeX)](lbs_swarm_paper_zh.tex)  
**Date**: December 2026

---

![Grand-Unified SwarmLM v6.1 Architecture](figures/fig1_architecture.png)

---

## Abstract

Mainstream multi-agent AI systems are predominantly constructed as post-hoc prompt-orchestration pipelines over monolithic LLMs pretrained solely for single-stream next-token prediction. We present a **native multi-agent neural paradigm** from first principles—spanning **LBS-Swarm (v2.2–v3.0)** for structured reasoning and **SwarmLM (v4.0–v6.1)** for autoregressive language modeling—in which architecturally heterogeneous micro-agents (`Explorer`, `Formalizer`, `Axial-2D Spatialist`, `Memory`, and `Peer-Aware Critic`) deliberate over a shared differentiable latent blackboard governed by a slot-gated write auction and **Zero-Centered Counterfactual Leave-One-Out (LOO) Credit Alignment**.

To scale native multi-agent collectives to generative language modeling, we introduce four synergistic mechanisms:
1. **Dual-Clock Chunked Bottleneck + Crisp Chunk-JEPA Lookahead (v4.0–v4.2)**;
2. **Developmental Scaffold Pruning + Zero-Overhead Blackboard Logit Lens (v4.3)**;
3. **Free-Energy Surprise-Triggered Asynchronous Slow Clock (v5.0–v5.1)** (~390 parameters, delivering up to **+56.0%** measured `B=1` streaming speedup on Apple M6 MPS when paired with v4.3 pruning);
4. **Infinite-Horizon Multi-Timescale Streaming Blackboard (v6.0–v6.1)** (+6 parameters via log-spaced slot inertia and a provably norm-bounded **Selective Convex Memory Update** carrying 1.9–3.0 KB $O(1)$ persistent state across arbitrarily long streams without KV-cache growth).

Evaluated across **six verifiable benchmarks** on Apple Silicon (M6 MPS) against strictly parameter-matched (`0.00%–0.06%`) monolithic Transformers:
- **Multi-Hop Symbolic Logic (OOD 5–8 hops)**: `84.30%` (`1.60M`) vs `82.47%` (`1×`) and `82.80%` (`2×`);
- **Mini-ARC 6×6 Grid Induction**: `29.24%` exact grid match (`1.24M`, ~2× both `1×` and `2×` baselines) and `+10.60%` Critic LOO specialization;
- **Real Executable Python Bug Localization (v3.0)**: `+5.33% Top-1 / +7.92% Top-2` over `2×` monolithic with emergent bug-type routing;
- **Official AI2 ARC (`SmolLM2-135M`)**: `67.09%` ARC-Easy Test (`+7.62%` over zero-shot) and strictly monotonic `T=1→8` scaling on ARC-Challenge;
- **Dual-Timescale Beyond-Window Memory (3 seeds, `W=32`)**: up to `100.0%` ID and `96.7%–98.4%` zero-shot recall at **`18×` beyond the attention window** (`576` tokens) with exact orthogonal **Double Dissociation** (`-95.18% / -0.39%` vs `0.00% / -36.20%`), where symmetric slots (`5.7%`) and `MonoGPT` (`6.1%`) collapse to chance;
- **Official WikiText-2 From-Scratch LM (v4.0–v6.1)**: `SwarmLM v4.1` beats matched 7L `MonoGPT` by **`-3.96` PPL** (`87.19` vs `91.15`); 3-seed × 8-epoch **`SwarmLM v6.1`** (`4.73M` post-prune, **100K smaller** than 9L `MonoGPT` `4.83M`) wins cross-window boundary Chunk-0 PPL unanimously on **3/3 seeds** (**`81.26 ± 1.64`** vs `84.80 ± 0.20`, **`-3.54` PPL**; Seed-42 full sweep **`64.74`** vs `65.55` overall; Grand-Unified Stage-B **`62.12` PPL** at `43.5%` wake) with **`< 0.07%` state-norm drift across 1,444 consecutive windows (370K tokens)**.

---

## 1. Core Architectural Evolution (v2.2 → v6.1)

| Version | Core Architectural Mechanism | Primary Verified Breakthrough |
|---|---|---|
| **v2.2** | Differentiable Latent Blackboard + Axial-2D Spatialist + Peer-Aware Critic + Zero-Centered LOO Credit | Eliminates early starvation; Logic OOD `84.30%`, Mini-ARC `29.24%` EM (~2× Mono), `+10.60%` Critic LOO |
| **v3.0** | Straight-Through Top-$k$ `SwarmTeamRouter` (6-agent gene pool + `Memory` GRU) | Python Bug OOD `+5.33%` vs `2×` Mono; AI2 ARC-Easy `67.09%` & monotonic `T=1→8` on Challenge |
| **v4.0–v4.2** | Dual-Clock `SwarmLM` + Bottleneck `d_swarm < d_model` + Crisp `+16` Chunk-JEPA | WikiText-2 **`87.19` PPL** (`-3.96` vs matched 7L `MonoGPT`); discovers *Scaffolding Specialist Effect* |
| **v4.3** | Developmental Scaffold Pruning (`prune_agent("Explorer")`) + Zero-Overhead `BlackboardLogitLens` | Zero-shot `Δ = +0.11` PPL, `+5.2%` tok/s, `-2.80` vs init-pruned Triad; emergent lexical roles (`max_norm_ratio 1.41–1.59`) |
| **v5.0–v5.1** | Free-Energy `SurpriseClockGate` (~390 params) + EMA Z-Score + Dev Warmup + `B=1` Zero-Sync Fast Path | 3/3 causal controls; Du Fu `= = = Early years = = =` `94.3%` interrupt; **+56.0%** `B=1` speedup with v4.3 pruning (`Δ=+0.00`) |
| **v6.0–v6.1** | +6-param Multi-Timescale Slot Inertia + Selective Convex Memory Update + `1.9 KB` $O(1)$ Streaming | `98.4%` at `18× W` with Double Dissociation; WikiText-2 3/3 Chunk-0 win (`-3.54` PPL), **`64.74`/`62.12` PPL**, `<0.07%` 370K-tok drift |

---

## 2. Structured Reasoning & Mainstream LLM Results (Benchmarks 1–4)

| Benchmark | Best Swarm Model | Params | Monolithic $1\times$ | Monolithic $2\times$ | Swarm Result |
|---|---|---:|---:|---:|---|
| 1. Multi-Hop Logic (OOD 5–8 hops) | `M4 / M5` LBS-Swarm v2.2 | 1.60M | 82.47% | 82.80% | **84.30% / 83.00%** |
| 2. Mini-ARC 6×6 (ID Exact Match) | `M3 / M4` Swarm | 1.24M / 1.60M | 15.40% | 16.52% | **29.24% / 21.21%** |
| 3. Executable Python Bug (OOD Top-1) | `V3_DynamicSwarm` | 1.77M | 49.55% | 45.87% | **50.56% → 51.20%** (`T=6`) |
| 4. Official AI2 ARC (`SmolLM2-135M`) | `V3 + LBS-Swarm v3.0` | +2.74M | 65.36% E | 31.82% E | **67.09% E**, monotonic `T=1→8` on C |

---

## 3. SwarmLM v4.0–v5.1: Generative LM, Developmental Pruning, Logit Lens & Surprise Clock

### 3.1 Official WikiText-2 (v4.0–v4.3, 5 epochs, Apple M6 MPS)
- **`SwarmLM v4.1 (Single-JEPA +16, 4.96M)`**: **87.19 Test PPL (1.8475 BPB)** vs matched 7L `MonoGPT` (`5.00M`): **91.15 PPL** (**`-3.96` PPL**).
- **Developmental Scaffold Pruning (v4.3)**: Physically removing retired `Explorer` (`3.86%` bid) frees `248,960` params (`4.96M → 4.71M`) at `Δ = +0.11` zero-shot PPL (`+5.2%` throughput), recovering to `93.86` PPL (`-2.80` PPL over init-pruned `v4.2 Triad`).
- **Zero-Overhead `BlackboardLogitLens`**: `Critic` decodes connectives (`, / and / of / in`), `Formalizer` structural markers (`= / -@ / '' / &`), `Memory` boundaries & entity anchors (`. / were / are / Street`).

### 3.2 Free-Energy Surprise-Triggered Asynchronous Slow Clock (v5.0–v5.1)

![Emergent Predictive Processing & B=1 Speedup](figures/fig3_surprise_clock.png)
- **3/3 Matched-Budget Causal Controls**:
  - `v5.0_SparseWake` (52.1% wake): Always-On `91.72` ≈ **Surprise `91.74`** < Random `91.77` < Inverted `91.94` (55.2% wake) ≪ Always-Off `93.92`.
  - `v5.0_AsyncBurst` (78.9% wake): Always-On `98.09` ≈ **Surprise `98.10`** < Random `98.16` < Inverted `98.28` (82.5% wake) ≪ Always-Off `100.72`.
  - `v5.1_DevWarmup` (51.8% wake): Always-On `96.31` ≈ **Surprise `96.35`** < Random `96.39` < Inverted `96.62` (56.2% wake) ≪ Always-Off `99.03`.
- **Real `B=1` Zero-Sync Streaming Speedup (M6 MPS)**: Sync v4.1 `6,010 tok/s` → v5.1 Default (`52%` wake) `7,044` (**+17.2%**) → v5.1 Sparse (`34%` wake) `8,270` (**+37.6%**) → **v5.1 + v4.3 Pruned (`4.71M`, `Δ = +0.00 PPL`)**: `7,686` (**+27.9%**) / **`9,376 tok/s` (+56.0%)**!
- **Emergent Predictive Processing**: On WikiText-2's Du Fu biography, `SwarmLM v5.1` sleeps across smooth prose (`p_wake ≈ 0.24–0.27`) and triggers a **94.3% interrupt** (`s_jepa = 0.5075`) on `"= = = Early years = = ="`.

---

## 4. SwarmLM v6.0–v6.1: Infinite-Horizon Multi-Timescale Streaming Blackboard (Main-Track 3-Seed Results)

### 4.1 Selective Convex Memory Update & Norm-Boundedness Guarantee
$$z^{(t)} = \sigma\!\big(W_z[B^{(t-1)}; \bar{\Delta}^{(t)}] + b_{\text{slot}}\big), \qquad B^{(t)} = (1 - z^{(t)}) \odot B^{(t-1)} + z^{(t)} \odot \text{LN}\!\big(B^{(t-1)} + (0.65 + g_{\text{res}})\bar{\Delta}^{(t)}\big)$$
By the triangle inequality, $\|B^{(t)}_s\|_2 \le \max(\|B^{(0)}_s\|_2, C_{\text{LN}})$ uniformly for all $t \to \infty$, while $b_{\text{slot}} \in \mathbb{R}^6$ (`+0.80 → -2.40`) breaks slot symmetry at a cost of **6 parameters**.

### 4.2 Benchmark 6: 3-Seed Dual-Timescale Beyond-Window Memory (`W=32`, 1.55M params)

![Breaking the Attention-Window Barrier & Double Dissociation](figures/fig4_beyond_window_dissociation.png)

| Model (`1.55M` params, seeds `42, 137, 2026`) | `D=1` (`3×W`) | `D=4` (`6×W` OOD) | `D=8` (`10×W` OOD) | `D=16` (`18×W` OOD) |
|---|---:|---:|---:|---:|
| `MonoGPT_W32` (chance `6.25%`) | 5.8 ± 0.9% Ep | 6.5 ± 0.9% Ep | 5.8 ± 0.2% Ep | 6.1 ± 0.4% Ep |
| `SwarmLM v6.0 UniformSlots` | 6.2 ± 0.4% Ep | 7.5 ± 1.2% Ep | 5.2 ± 0.8% Ep | 5.7 ± 0.8% Ep |
| **`SwarmLM v6.0 MultiTimescale` (+6 params)** | **70.7 ± 41.5% Ep** | **70.2 ± 42.0% Ep** | **63.8 ± 40.4% Ep** | **59.1 ± 38.1% Ep** |
| *Converged Seeds 42 / 2026* | **100.0% / 100.0%** | **100.0% / 99.9%** | **99.7% / 84.2%** | **96.7% / 73.6%** |

Single-seed diagnostic reached **98.4%** at `D=16` (`18×W`) with exact orthogonal **Double Dissociation**: zeroing slots `0..2` dropped Episodic `-95.18%` / Local `-0.39%`; zeroing slots `3..5` dropped Episodic `0.00%` / Local `-36.20%`.

### 4.3 Main-Track 3-Seed × 8-Epoch Official WikiText-2 Showdown (`SwarmLM v6.1` vs `MonoGPT_9L`)

![WikiText-2 Progression & 3-Seed Cross-Window Boundary Victory](figures/fig2_wikitext2_main.png)

![1,444-Window Stability & Specialist LOO Essentiality Surge](figures/fig5_stability_and_loo.png)

| System / Evaluation Mode | Final Params | `W=256` Overall | **`W=256` Chunk-0 ↓** | `W=128` Overall | **`W=128` Chunk-0 ↓** |
|---|---:|---:|---:|---:|---:|
| `MonoGPT_9L` (LLaMA-ratio, 3-seed) | 4,827,600 | **65.48 ± 1.03** | 84.80 ± 0.20 | **67.54 ± 0.88** | 86.86 ± 0.24 |
| **`SwarmLM v6.1 Carry` (`1.9 KB`, 3-seed)** | **4,727,832** | 67.37 ± 1.93 | **81.26 ± 1.64** | 68.79 ± 1.83 | **83.40 ± 1.51** |
| *Causal Control: Cold Reset* | 4,727,832 | 68.20 ± 2.02 | 88.16 ± 1.71 | 70.34 ± 1.96 | --- |
| *Causal Control: Shuffled Board* | 4,727,832 | 69.46 ± 2.19 | 90.54 ± 1.52 | --- | --- |
| Seed 42: `MonoGPT_9L` | 4,827,600 | 65.55 | 84.88 (`Q1: 70.51`) | 67.52 | 86.54 |
| **Seed 42: `SwarmLM v6.1`** | **4,727,832** | **64.74 (`-0.81`)** | **79.14 (`-5.74`)** | **66.32 (`-1.20`)** | **81.45 (`-5.09`)** |
| **Stage B: `v4.3+v5.1+v6.1` (`43.5%` wake)** | **4,727,924** | **62.12** (Inv: 65.15) | **77.59** | --- | --- |

- **1,444-Window (370K-Token) Single-Stream Stability**: On Seed 42, `SwarmLM v6.1` maintains **64.74 PPL** across 1,444 consecutive windows with zero resets and board norms **`8.5238 / 8.5248 / 8.5296`** (`max 8.7844`, **`< 0.07%` drift**).
- **Double-Digit Specialist Reliance**: Surviving Triad LOO sums reach `+10.97` (Seed 42), `+29.43` (Seed 137), and `+14.35` (Seed 2026) PPL.
- **Honest Takeaways**: Forcing Ep-6 pruning while compact `d_swarm=80` `Explorer` was still active (`30–38%` bid on Seeds 42/137) raised inter-seed variance (`±1.93` vs `±1.03`), whereas Seed 2026 retired cleanly (`0.15%`, `Δ = -0.01`). Gating pruning strictly on `bid < 0.05` and implementing Triton/Metal fused masked-block sparse kernels are the immediate next steps for `100M–1B` scaling.

---

## 5. Reproducibility & Open-Source Release

All source code, 22 automated unit tests, GitHub Actions CI, raw Apple M6 MPS benchmark JSONs, and the interactive 4-tab *Swarm Observatory* console are available under the MIT License at https://github.com/Ethan-Guan/lbs-swarm.
