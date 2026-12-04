# SwarmLM v4.1 Breakthrough Summary on Official WikiText-2 (Apple M6 MPS)

Raw JSON: `results/swarmlm_v41_wikitext2_mps.json`

| Model | Params | Ep2 Val PPL | Test PPL | Test BPB | Early → Late PPL |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **SwarmLM v4.1 (Single-JEPA +16, Bottleneck)** | **4,963,650** | **135.10** | **87.19** | **1.8475** | **89.21 → 85.23** |
| MonoGPT_SameParam_v41 (7L RoPE+SwiGLU) | 4,997,792 | 147.18 | 91.15 | 1.8659 | 93.34 → 89.01 |
| MonoGPT_5.61M (7L RoPE+SwiGLU, +650K larger) | 5,612,784 | 145.71 | 87.28 | 1.8480 | 89.29 → 85.32 |
| SwarmLM v4.1 (Multi-JEPA +16/+64 blur ablation) | 4,996,930 | 152.33 | 99.46 | 1.9019 | 101.78 → 97.19 |

Key breakthroughs:
- **-3.96 Test PPL (-0.0184 BPB)** over strictly parameter-matched 7L RoPE+SwiGLU `MonoGPT` (`87.19` vs `91.15`), and beats even a +650K larger `5.61M` `MonoGPT` (`87.28`).
- `WriteArbiter` autonomously benched redundant `Explorer` (0.08%) and dedicated 99.9% of slow-clock bandwidth to the three complementary non-attention primitives GPT lacks: `Memory` (41.9%, LOO +0.30 PPL), `Formalizer` (38.2%, LOO +0.85 PPL), and `Peer-Aware Critic` (19.8%, LOO +0.17 PPL).
