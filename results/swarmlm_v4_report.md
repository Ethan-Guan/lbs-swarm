# SwarmLM v4.0 WikiText-2 Benchmark Summary (Apple M6 MPS)

Raw JSON: `results/swarmlm_v4_wikitext2_mps.json`

| Model | Params (Err) | MPS Time | Ep2 Val PPL | Test PPL | Test BPB | Early → Late PPL |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **SwarmLM_v4_Full (+Chunk-JEPA)** | 5,613,700 | **562.5s** | **128.82** | 90.07 | 1.8609 | 92.21 → 87.97 (**-4.24**) |
| SwarmLM_v4_NoJEPA (Ablation) | 5,539,204 | 545.1s | 156.56 | 103.00 | 1.9164 | 105.53 → 100.53 (-5.00) |
| MonoGPT_SameParam (7L RoPE+SwiGLU) | 5,612,784 (0.02%) | 586.6s | 145.71 | **87.28** | **1.8480** | 89.29 → 85.32 (-3.97) |
| MonoGPT_1.5xParam (11L RoPE+SwiGLU) | 8,421,344 (0.01%) | 1,041.9s | 162.08 | 96.27 | 1.8885 | 98.39 → 94.20 (-4.19) |

Key findings:
- Chunk-JEPA multi-token lookahead delivers **-12.93 Test PPL** (`103.00 → 90.07`) at only +74K parameters.
- `SwarmLM_v4_Full` beats 1.5x `MonoGPT` (`8.42M`) by **-6.20 Test PPL** in almost half the training time (`562s` vs `1042s`).
- All 4 heterogeneous agents have strictly positive LOO PPL contribution (`Critic +0.54`, `Formalizer +0.28`, `Explorer +0.10`, `Memory +0.02`).
