# LBS-Swarm v2.2 Apple M6 MPS Full-Scale Dual-Testbed Report

Raw JSON files: `results/logic_v22_full_mps_ablation.json`, `results/mini_arc_v22_full_mps_ablation.json`.

## Multi-Hop Symbolic Logic (4000 train / 600 ID / 600 OOD, 22 epochs, d=128, M6 MPS)

| Model | Params | MPS Time | ID Acc (Loss) | OOD 5–8 Hops Acc (Loss) |
| :--- | ---: | ---: | :---: | :---: |
| **M4: Hetero-Swarm (NoCredit)** | 1,597,574 | 113.2s | 82.20% (0.337) | **84.30%** (0.371) |
| **M5: LBS-Swarm v2.2 (+Fixed LOO)** | 1,597,574 | 138.3s | 82.05% (**0.335**) | **83.00%** (0.378) |
| M3: Homogeneous-Swarm | 1,382,662 | 126.4s | 82.13% (0.364) | 82.68% (0.419) |
| M1: Monolithic-SameParam | 1,597,828 | 58.2s | 83.92% (0.342) | 82.47% (0.364) |
| M2: Monolithic-2xParam | 3,195,076 | 82.7s | **84.08%** (0.336) | 82.80% (0.356) |

## Mini-ARC 6×6 (4000 train / 400 ID / 400 OOD, 25 epochs, d=128, M6 MPS)

| Model | Params | MPS Time | ID Cell Acc (Loss) | ID Exact Match | OOD Cell Acc / EM |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **M3: Homogeneous-Swarm (+Fixed LOO)** | 1,237,256 | 421.1s | **89.25%** (0.233) | **29.24%** | 70.90% / 0.22% |
| **M4: Hetero-Swarm (Axial-2D)** | 1,601,160 | 451.6s | 86.63% (0.270) | **21.21%** | 70.36% / 0.22% |
| **M5: LBS-Swarm v2.2 (+Fixed LOO)** | 1,601,160 | 525.1s | 82.73% (0.340) | 2.68% | 72.41% / 0.45% |
| M1: Monolithic-SameParam | 1,600,454 | 460.6s | 85.59% (0.260) | 15.40% | 71.08% / 0.00% |
| M2: Monolithic-2xParam | 3,204,134 | 606.5s | 88.23% (**0.225**) | 16.52% | **74.21% / 2.01%** |
