# LBS-Swarm v2.2 Dual-Testbed Ablation Summary

Raw JSON data: `results/logic_v22_ablation.json`, `results/mini_arc_v22_ablation.json`.

## Multi-Hop Symbolic Logic (1500 train / 360 ID / 360 OOD, 12 epochs, 12% Warmup)

| Model | Params | ID Acc (Loss) | OOD Acc (Loss) | OOD `T=1/2/4/6/8` |
| :--- | ---: | :---: | :---: | :---: |
| **M4: Hetero-Swarm v2.2 (NoCredit)** | 903,270 | **83.39%** (0.363) | **80.52%** (0.462) | 80.5 / 80.5 / 80.5 / 80.5 / **80.8%** |
| M5: Hetero-Swarm v2.2 (+Credit) | 903,270 | 83.23% (0.372) | 73.33% (0.859) | 72.6 / 73.1 / 73.3 / 73.3 / 72.7% |
| M3: Homogeneous-Swarm | 782,022 | 81.04% (0.417) | 79.79% (0.453) | 79.5 / 79.5 / 79.8 / 79.8 / **80.3%** |
| M1: Monolithic-SameParam | 903,460 | 81.72% (0.332) | 79.79% (0.400) | — |
| M2: Monolithic-2xParam | 1,807,372 | 83.85% (0.322) | 82.66% (0.323) | — |

## Mini-ARC 6×6 (1500 train / 240 ID / 240 OOD, 12 epochs, 12% Warmup)

| Model | Params | ID Cell Acc (Loss) | OOD Cell Acc (Loss) | OOD Exact Match |
| :--- | ---: | :---: | :---: | :---: |
| **M4: Hetero-Swarm v2.2 (Axial-2D)** | 905,960 | **81.94%** (**0.416**) | 73.76% (0.923) | 0.00% |
| **M5: Hetero-Swarm v2.2 (+Credit)** | 905,960 | 80.37% (0.458) | **74.69%** (0.742) | **0.39%** |
| M3: Homogeneous-Swarm | 700,616 | 80.27% (0.474) | 74.12% (0.723) | 0.00% |
| M1: Monolithic-SameParam | 905,358 | 78.08% (0.567) | 72.70% (0.781) | 0.00% |
| M2: Monolithic-2xParam | 1,811,958 | 73.39% (0.855) | 72.82% (0.784) | 0.00% |
