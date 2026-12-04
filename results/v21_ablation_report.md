# LBS-Swarm v2.1 Dual-Testbed 5-Group Ablation Report

See raw JSON outputs in `results/logic_v21_ablation.json` and `results/mini_arc_v21_ablation.json`.

## Summary Table — Multi-Hop Symbolic Logic (1500 train / 360 ID / 360 OOD, 12 epochs)

| Model | Params | Time | ID Acc (Loss) | OOD 5–8 Hops Acc (Loss) | OOD `T=2/4/6/8` |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **M5: LBS-Swarm v2.1 (Ours)** | 903,270 | 130.3s | **82.50%** (0.342) | 73.23% (0.829) | 72.8 / 73.2 / 72.7 / 71.9% |
| M4: Ablation-NoCredit/NoStab | 903,270 | 145.9s | 82.24% (0.342) | 74.90% (0.667) | 75.2 / 74.9 / 74.6 / 74.0% |
| M3: Homogeneous-Swarm | 782,022 | 56.3s | 75.21% (0.562) | **75.83%** (0.532) | 75.8 / 75.8 / 75.8 / 75.8% |
| M1: Monolithic-SameParam | 903,460 | 34.5s | 50.57% (0.953) | 49.32% (0.961) | — |
| M2: Monolithic-2xParam | 1,807,372 | 53.6s | 33.28% (1.097) | 33.28% (1.098) | — |

## Summary Table — Mini-ARC 6×6 (1200 train / 240 ID / 240 OOD, 10 epochs)

| Model | Params | Time | ID Cell Acc (Loss) | OOD Cell Acc (Loss) | OOD `T=2/4/6/8` |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **M5: LBS-Swarm v2.1 (Ours)** | 824,264 | 182.1s | 80.05% (**0.498**) | 74.42% (0.688) | 74.9 / 74.4 / 74.2 / 74.3% |
| M4: Ablation-NoCredit/NoStab | 824,264 | 184.6s | 79.67% (0.516) | **74.75%** (0.683) | 74.9 / 74.8 / 74.6 / 74.5% |
| M3: Homogeneous-Swarm | 700,520 | 112.2s | **80.56%** (0.505) | 74.09% (0.701) | 74.5 / 74.1 / 74.0 / 74.1% |
| M1: Monolithic-SameParam | 823,702 | 173.8s | 72.72% (0.885) | 73.04% (0.813) | — |
| M2: Monolithic-2xParam | 1,648,742 | 362.9s | 72.74% (0.928) | 72.57% (0.886) | — |
