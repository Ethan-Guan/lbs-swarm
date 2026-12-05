<div align="center">

# LBS-Swarm & SwarmLM
### 基于可微潜黑板的原生多智能体神经推理、惊奇度驱动异步时钟与无限视界流式记忆

[English](README.md) | **简体中文** | [中文论文](paper/lbs_swarm_paper_zh.md) | [Paper (EN)](paper/lbs_swarm_paper.md) | [Overleaf / arXiv 终稿包](paper/lbs_swarm_arxiv_overleaf.zip)

[![CI](https://github.com/Ethan-Guan/lbs-swarm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ethan-Guan/lbs-swarm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)]()
[![PyTorch 2.8+](https://img.shields.io/badge/PyTorch-2.8%2B-ee4c2c.svg)]()
[![Apple Silicon MPS](https://img.shields.io/badge/Hardware-Apple%20MPS%20%2F%20CUDA-blueviolet.svg)]()

</div>

**LBS-Swarm**（*Latent-Blackboard Heterogeneous Swarm*）与 **SwarmLM** 致力于从第一性原理突破单体 Transformer 与后验多智能体提示词管线的结构性天花板——让**架构异构的微智能体集群**直接在**共享可微潜黑板**上端到端原生协作训练。

从 v2.2 到 **v6.1**，项目沉淀出四大环环相扣的底层架构突破：
1. **异构神经集群 + 零点居中反事实 LOO 信用（v2.2–v3.0）**：彻底根治多智能体联合训练中的早期饥饿与死代理塌缩，并自发涌现任务条件动态组队路由；
2. **双时钟原生语言模型 `SwarmLM` + Chunk-JEPA + 发育期脚手架剪枝 + 零开销 Logit Lens（v4.0–v4.3）**：在发育收敛后物理剪除退役的 `Explorer` 脚手架（零样本损耗仅 `Δ ≈ 0.00–0.11 PPL`）；
3. **自由能惊奇度驱动异步慢时钟（v5.0–v5.1）**：仅约 390 参数的严格因果预测中断控制器，平滑语段自动休眠（0 FLOPs）、语义跳变处瞬时唤醒，叠加剪枝在 Apple M6 MPS 上实测获得 **`+56.0%`** 单流吞吐加速；
4. **无限视界多时间尺度流式潜黑板（v6.0–v6.1）**：仅新增 **+6 个参数**的对数梯度槽位惯性 + 范数严格有界的**选择性凸记忆更新**，以仅 **1.9 KB** 的 $O(1)$ 恒定状态跨 **1,444 个连续窗口（37 万 tokens）** 零重置稳定传递上下文，漂移率 **`< 0.07%`**。

<p align="center">
  <img src="paper/figures/fig1_architecture.png" alt="大一统 SwarmLM v6.1 架构图" width="96%"/>
</p>

---

## 六大可验证基准全景（Apple M6 16GB MPS，严格 0.00%–0.06% 参数对齐）

| 基准任务 | 评测设定 | LBS-Swarm / SwarmLM（本文） | 同参数单体 ($1\times$) | 更大单体 ($2\times$) | 核心涌现与机制发现 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. 多跳符号逻辑** | 从零训练（`1.60M`） | **84.30%** OOD（5–8 跳） | 82.47% | 82.80%（`3.20M`） | 跨越未见深度超越 $2\times$ 单体 |
| **2. Mini-ARC 6×6 网格归纳** | 从零训练（`1.24M–1.60M`） | **29.24%** 精确匹配 | 15.40% | 16.52%（`3.20M`） | 近 $2\times$ 精确匹配；**`+10.60%`** Critic LOO |
| **3. 真实 Python Bug 定位** | 从零训练 v3.0（`1.77M`） | **51.20%** OOD Top-1（`T=6`） | 49.55% | 45.87%（`3.53M`） | 循环 Bug 自发路由 → `Memory (82%) + Formalizer (84%)` |
| **4. 官方 AI2 ARC (`SmolLM2-135M`)** | 主流 LLM 底座（`+2.74M`） | **67.09%** Easy / **36.52%** Chal | 65.36% / 36.86% | 31.82% / 29.10% | Challenge 严格单调 `T=1→8`；`Formalizer +5.8%` |
| **5. 双时间尺度超窗记忆 (`W=32`)** | 3 种子 OOD（`1.55M`，最高 `18×W`） | **100% ID / 96.7–98.4%** @ `18×W` | 5.8%–6.1%（随机） | 对称槽位：5.7% | 仅 +6 参数涌现 **100% 正交双重分离** |
| **6. 官方 WikiText-2 (`SwarmLM v4.1–v6.1`)** | 3 种子 × 8ep（剪枝后 `4.73M`） | **81.26±1.64** C0（`64.74` / **`62.12`**） | 84.80±0.20 C0（`4.83M` 9L） | 91.15（`7L`，v4.1 `87.19`） | **3/3 种子边界胜 `-3.54`**（少 100K 参数）；370K 漂移 `<0.07%` |

---

## 核心实验可视化（均由原始 M6 MPS JSON 直接生成）

### 1. 官方 WikiText-2 从 v4.0 到 v6.1 的 `-40.9 PPL` 跃迁与 3 种子跨窗边界全胜
`SwarmLM v6.1`（剪枝后仅 `4.73M`，比标准 LLaMA 比例 9 层 `MonoGPT` `4.83M` **还少 10 万参数**）在 `W=256`（`-3.54 PPL`）与 `W=128`（`-3.46 PPL`）边界 Chunk-0 上 **3/3 种子全胜**，Seed 42 全维度横扫（`64.74` vs `65.55`），大一统 Stage B 在仅 43.5% 唤醒率下进一步突破至 **`62.12 PPL`**。

<p align="center">
  <img src="paper/figures/fig2_wikitext2_main.png" alt="WikiText-2 演进与 3 种子跨窗口边界胜利" width="96%"/>
</p>

### 2. 自由能惊奇度异步慢时钟：杜甫传记真实预测加工与 `+56.0%` 硬件加速
在 WikiText-2 杜甫传记测试段中，系统二在平滑论述语段自动休眠（0 FLOPs），在章节标题 `"= = = Early years = = ="` 处 JEPA 惊奇度跃升 `2.7×`、触发 **`94.3%`** 高置信度中断，并在新实体 `"Du Shenyan"` 处再次唤醒（`78.6%`）；叠加 v4.3 零样本剪枝（`Δ = +0.00 PPL`）与 `B=1` 零同步快路径，实测吞吐提升最高达 **`+56.0%`**（`6,010 → 9,376 tok/s`）。

<p align="center">
  <img src="paper/figures/fig3_surprise_clock.png" alt="惊奇度异步唤醒与 B=1 真实加速" width="96%"/>
</p>

### 3. 打破注意力窗口墙（`18×W`）与精确正交双重分离
仅增加 **+6 参数**（对数时间尺度槽位惯性 + 选择性凸更新），模型即可在 **`18×` 注意力窗口外（576 tokens）** 保持 **`96.7%–98.4%`** 零样本情景召回，而对称槽位（`5.7%`）与 `MonoGPT`（`6.1%`）全部失效。因果槽位消融证实：置零槽位 `0..2` 令情景回忆骤降 `-95.2%` 而局部仅变 `-0.4%`；置零槽位 `3..5` 情景零掉点（`0.0%`）而局部暴跌 `-36.2%`。

<p align="center">
  <img src="paper/figures/fig4_beyond_window_dissociation.png" alt="超窗回忆与精确正交双重分离" width="96%"/>
</p>

### 4. 1,444 窗口（37 万 Tokens）零重置无限流稳定与专才 LOO 贡献爆发
连续 1,444 个 256-token 窗口（370K tokens）零重置运行，黑板 Frobenius 范数稳定在 **`8.5238 / 8.5248 / 8.5296`**（漂移 **`< 0.07%`**）；三联体专才的反事实 LOO 总贡献从 v4.1 的 `+1.32 PPL` 飙升 **`5.8× → 22×`** 至 v6.1 的 **`+10.97` / `+14.35` / `+29.43` PPL**。

<p align="center">
  <img src="paper/figures/fig5_stability_and_loo.png" alt="1444 窗口稳定性与专才 LOO 跃升" width="96%"/>
</p>

---

## Overleaf / arXiv 一键编译终稿包

仓库内已打包好可直接上传编译的完整矢量图终稿（含 32 篇规范 BibTeX 文献与 5 张 Type-42 内嵌字体矢量 PDF）：

- **Overleaf 全功能上传包（含英文 `pdfLaTeX` + 中文 `XeLaTeX`）**：[`paper/lbs_swarm_arxiv_overleaf.zip`](paper/lbs_swarm_arxiv_overleaf.zip)
  - 在 Overleaf 选择 **New Project → Upload Project** 上传即可：`main.tex` 用 `pdfLaTeX` 编译英文终稿；菜单切换编译器为 `XeLaTeX` 并指定 `main_zh.tex` 即可一键编译中文 PDF！
- **arXiv 直投归档包（严格单顶层 `main.tex` + `00README.XXX`）**：[`paper/lbs_swarm_arxiv_overleaf.tar.gz`](paper/lbs_swarm_arxiv_overleaf.tar.gz)
- **独立文稿入口**：[英文 LaTeX](paper/lbs_swarm_paper.tex) | [中文 LaTeX](paper/lbs_swarm_paper_zh.tex) | [英文 Markdown](paper/lbs_swarm_paper.md) | [中文 Markdown](paper/lbs_swarm_paper_zh.md) | [参考文献 BibTeX](paper/references.bib)

---

## 快速上手与全量复现

```bash
# 1. 创建虚拟环境并安装依赖
python3 -m venv .venv
.venv/bin/pip install torch numpy pyyaml pytest fastapi uvicorn transformers datasets tokenizers matplotlib

# 2. 运行全部 22 项自动化单元测试（严格因果、STE↔物理稀疏等价、100 窗口稳定性、剪枝、Logit Lens）
PYTHONPATH=src .venv/bin/pytest -v tests

# 3. 启动交互式 4 面板 Swarm Observatory 观测台
PYTHONPATH=src .venv/bin/uvicorn lbs_swarm.server.app:app --host 127.0.0.1 --port 8765

# 4. 一键重绘全部 5 张矢量图并重新打包 Overleaf / arXiv 终稿包
PYTHONPATH=src .venv/bin/python scripts/generate_paper_figures.py
PYTHONPATH=src .venv/bin/python scripts/package_arxiv_overleaf.py
```

### 复现核心 v4.3–v6.1 实证实验（Apple MPS / CUDA / CPU）

```bash
# v4.3 发育期脚手架剪枝 + 零开销黑板 Logit Lens 语义探针
PYTHONPATH=src .venv/bin/python scripts/run_swarmlm_v43_scaffold_pruning.py --device mps

# v5.1 发育期预热异步惊奇时钟 + B=1 零同步流式实测加速
PYTHONPATH=src .venv/bin/python scripts/run_swarmlm_v51_dev_warmup_clock.py --device mps

# v6.0/v6.1 3 种子双时间尺度超窗回忆与精确正交双重分离
PYTHONPATH=src .venv/bin/python scripts/run_v61_multiseed_beyond_window.py --device mps --seeds 42 137 2026

# v6.1 主会级 3 种子 × 8 Epochs Official WikiText-2 主对决 + Stage B 大一统实测
PYTHONPATH=src .venv/bin/python scripts/run_v61_multiseed_wikitext2.py --device mps --seeds 42 137 2026 --epochs 8
```

---

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
