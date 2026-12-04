# SwarmLM v6.0 Benchmark Summary (Infinite-Horizon Multi-Timescale Streaming Blackboard)

- **Architecture (+6 params in `WriteArbiter`)**: Log-spaced Multi-Timescale Slot Inertia (`[+0.80 .. -2.40]`) + Selective Convex Memory Update `B(t) = (1-z)*B(t-1) + z*LN(B + g*Δ)` + Stateful Cross-Window Streaming (`O(1)` 768-float / 3 KB state, 10% stochastic cold reset, Boundary Chunk-0 JEPA).
- **Benchmark A — Dual-Timescale Beyond-Window Memory & Double Dissociation (`W=32`, 1.55M params, train `D in {1,2}`, zero-shot OOD up to `D=16` = 576 tok = 18x W)**:
  - `SwarmLM_v6.0_MultiTimescale` (`1,554,760`): `D=1` `100%/100%`, `D=2` `100%/100%`, `D=4` `100%/42.4%`, `D=8` `100%/26.6%`, `D=16 (18x W)` **`98.4%` Episodic**!
  - `SwarmLM_v6.0_UniformSlots` (`1,554,754`): collapsed to `10.9%–6.4%` due to write interference.
  - `MonoGPT_W32_SameParam` (`1,554,240`): `6.2%–5.5%` (chance `6.25%`).
  - **100% Orthogonal Double Dissociation (`D=4`)**: Zeroing slots `0..2` drops Episodic `-95.18%` / Local `-0.39%`; zeroing slots `3..5` drops Episodic `0.00%` / Local `-36.20%`.
- **Benchmark B — Official WikiText-2 Streaming Showdown (`W=256`, 6 epochs, `4.96M` params, `err=0.02%`)**:
  - `SwarmLM_v6.0_MultiTimescale`: Test PPL **`83.02`** (`BPB 1.8272`), **Boundary Chunk-0 = `94.70`** (beats 11L `MonoGPT` `100.81` by **`-6.11` PPL**!), **Q1 (`0..63`) = `85.83`** (beats `MonoGPT` `86.55` by **`-0.72` PPL**!).
  - Cross-Window Causal Controls: `Carry 83.02 (C0 94.70)` < `ColdReset 84.02 (C0 102.56)` < `ShuffledBoard 85.70 (C0 104.80)`.
  - 1-Stream 1,444-Window (370K-token) Stability: norms `10.86 / 10.91 / 10.90` (`max 11.62`, `<0.4%` drift), PPL `83.15`.
  - Specialist LOO Sum: **`+7.72` PPL** (`Formalizer +3.41, Critic +2.34, Memory +1.97, Explorer +0.01`, **5.8x** v4.1); Zero-shot `prune_agent("Explorer")` frees `248,960` params (`4.71M`) at `Δ = +0.01` PPL (`+5.3%` throughput).
- Raw JSONs: `results/swarmlm_v60_beyond_window_recall_mps.json`, `results/swarmlm_v60_wikitext2_streaming_mps.json`.
