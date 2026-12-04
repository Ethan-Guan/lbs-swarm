# SwarmLM v5.0 / v5.1 Benchmark Summary (Official WikiText-2, Apple M6 MPS)

- **Architecture**: Strictly causal `SurpriseClockGate` (~390 params) combining Top-Down Chunk-JEPA prediction error, Bottom-Up semantic drift, and online EMA Z-score self-calibration, with STE training and zero-sync `B=1` / Gather-Scatter sparse inference.
- **Matched-Budget Causal Controls (3/3 models consistent)**:
  - `v5.0_SparseWake` (52.1% wake): AlwaysOn `91.72` | **Surprise `91.74`** | Random `91.77` | Inverted `91.94` (55.2% wake) | AlwaysOff `93.92`
  - `v5.0_AsyncBurst` (78.9% wake): AlwaysOn `98.09` | **Surprise `98.10`** | Random `98.16` | Inverted `98.28` (82.5% wake) | AlwaysOff `100.72`
  - `v5.1_DevWarmup` (51.8% wake): AlwaysOn `96.31` | **Surprise `96.35`** | Random `96.39` | Inverted `96.62` (56.2% wake) | AlwaysOff `99.03`
- **Real `B=1` Zero-Sync Streaming Speedup (Apple M6 MPS, vs Sync v4.1 `6,010 tok/s`)**:
  - `v5.1` Default (`52.1%` wake): `7,044 tok/s` (**+17.2%**)
  - `v5.1` Sparse (`34.2%` wake, `thr=0.70`): `8,270 tok/s` (**+37.6%**)
  - **`v5.1 + v4.3` Zero-Shot Prune Explorer (`4.71M` params, `Δ = +0.00 PPL`)**: `7,686 tok/s` (**+27.9%**) at `thr=0.50`, **`9,376 tok/s` (+56.0%)** at `thr=0.70`.
- **Emergent Predictive Processing**: On WikiText-2's Du Fu biography, System-2 slept across consecutive smooth chunks (`p_wake ≈ 0.24–0.27`) and fired a `94.3%` interrupt (`jepa_surprise 0.1885 -> 0.5075`) right on `= = = Early years = = =`.
- Raw JSONs: `results/swarmlm_v50_surprise_clock_mps.json`, `results/swarmlm_v51_dev_warmup_mps.json`.
