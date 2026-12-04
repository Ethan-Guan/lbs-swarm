# LBS-Swarm v2.0：零基座纯原生异构隐空间微集群工程架构设计文档

> **项目代号**：`LBS-Swarm v2.0`（Pure Native Latent-Blackboard Heterogeneous Swarm）  
> **范式定位**：**100% From Scratch（零预训练基座模型）**，探索真正脱离“单体大语言模型”的原生多 Agent 神经集群范式  
> **运行目标**：本机 Apple M6（16 GB 统一内存，PyTorch MPS 加速）全流程可训练、可消融、可部署可视化

---

## 1. 架构范式升级：为什么彻底抛弃预训练基座？

v1.0 方案在冻结的 LLM 底座上挂载多组 LoRA，虽能快速对接自然语言任务，但在学术本质上仍属于“单体预训练大脑 + 多人格滤镜”的混合态。**v2.0 彻底移除任何外部预训练模型依赖**，实现三个层面的纯粹原生化：

1. **零先验污染（100% From Scratch）**：集群中 $K$ 个微型智能体全部随机初始化、权重完全独立。分工角色、隐空间通信协议、竞拍写入秩序与共识收敛机制，全部从随机噪声中经梯度与反事实博弈自发涌现。
2. **真·结构级异构（Architectural Heterogeneity）**：不止是权重不同，不同 Agent 拥有**截然不同的神经归纳偏置（Inductive Bias）**，呼应 Minsky 的 *Society of Mind*——单个单体架构难以兼顾全局注意、关系多跳、局部空间与差异证伪，而集群通过异构组合天然具备多模态认知原语。
3. **本机极速迭代与最硬核对照**：整个集群总参数量仅 **2M–12M**（可在 Apple M6 16GB 上几分钟跑完单次完整实验），并与**参数量严格对齐（甚至 2× 参数量）的随机初始化单体 Transformer** 同台从零竞技。

> **核心科学命题（Core Research Hypothesis）**  
> 在**零预训练先验、可训练总参数量严格相等**的前提下，由多个轻量级异构微 Agent 经“可微隐空间黑板 + 竞拍门控 + 反事实留一信用分配”构成的原生集群，在需要**多步迭代推演、OOD 深度外推（Depth Extrapolation）与反例纠错**的双靶场任务上，显著优于固定深度的同参数单体 Transformer。

---

## 2. 纯原生异构集群核心架构

### 2.1 整体前向与反向计算图

```mermaid
flowchart TD
    In["任务输入\n(多跳逻辑规则序列 / Mini-ARC 示范+查询网格)"] --> Stem["轻量任务编码器 (Task Encoder Stem)"]
    Stem --> Ctx["上下文表征 H_ctx ∈ R^(L×d)"]
    Ctx --> InitB["可学习槽位池化 → 初始黑板 B^(0) ∈ R^(S×d)"]

    subgraph Deliberation["原生集群隐空间协商循环 (t = 1 ... T，支持推理期外推 T_test > T_train)"]
        direction TB
        InitB --> Read["各 Agent 异步/并行读取 (B^(t-1), H_ctx)"]
        Read --> A1["Agent 1: Explorer\n(全局自注意力 — 发散假说生成)"]
        Read --> A2["Agent 2: Formalizer\n(双线性关系消息传递 — 多跳规则推演)"]
        Read --> A3["Agent 3: Spatialist\n(多尺度深度可分离卷积 — 局部/空间规律)"]
        Read --> A4["Agent 4: Critic\n(显式差异对比网络 — 矛盾检测与定向纠偏)"]

        A1 --> Arb["WriteArbiter (新颖度 + 置信度竞拍门控)"]
        A2 --> Arb
        A3 --> Arb
        A4 --> Arb

        Arb --> Upd["黑板更新: B^(t) = LN(B^(t-1) + γ · Σ α_i^(t) ΔB_i^(t))"]
        Upd --> Stop{"动态早停: ||B^(t) - B^(t-1)||_F / ||B^(t-1)||_F < ε ?"}
        Stop -- "继续协商 (t < T)" --> Read
    end

    Stop -- "收敛或达到 T" --> Head["任务解码头 (逻辑分类/多步结论头 或 网格像素重建头)"]
    Head --> Out["最终预测输出"]

    Upd -. "实时快照 (竞拍权重 / 槽位演化 / 隐式中间预测)" .-> Obs["Swarm Observatory 实时监控面板"]
```

### 2.2 四类结构异构微智能体设计（各自独立权重）

设黑板张量 $B^{(t)} \in \mathbb{R}^{S \times d}$（如 $S = 16, d = 192$），每个 Agent 接收 $(B^{(t-1)}, H_{\text{ctx}})$ 并输出同维度候选增量 $\Delta B_i^{(t)} \in \mathbb{R}^{S \times d}$：

| Agent 代号 | 神经归纳偏置（架构差异） | 擅长认知原语 |
| :--- | :--- | :--- |
| **`Explorer`** | Multi-Head Self-Attention + Cross-Attention + SwiGLU | 全局视角扫视示范样例与规则库，提出宏观假说与候选路径 |
| **`Formalizer`** | 关系双线性交互层（Slot-to-Slot Gated Relational Message Passing） | 精准执行 `A → B, B → C` 多跳链接、实体绑定与传递闭包 |
| **`Spatialist`** | 多尺度局部卷积（Kernel 3 / 5 Depthwise-Separable Conv + 局部邻域门控） | 捕捉 Mini-ARC 网格的局部邻接、对称、平移、边界、填充规律，以及逻辑链局部模式 |
| **`Critic`** | 显式差分比较器（拼接 $[B^{(t-1)},\, \bar{H}_{\text{ctx}},\, B^{(t-1)} - \text{Proj}(H_{\text{ctx}}),\, B^{(t-1)} \odot \text{Proj}(H_{\text{ctx}})]$ + Gated Residual MLP） | 专门检测黑板当前假说与输入约束之间的冲突、违例与残差误差，发出定向纠偏增量 |

### 2.3 核心数学机制（防坍缩 + 防搭便车）

1. **竞拍写入门控（Budgeted Write Auction）**
   $$\alpha^{(t)} = \text{Softmax}\!\left(\frac{s^{(t)}}{\tau}\right), \quad B^{(t)} = \text{LayerNorm}\!\left(B^{(t-1)} + \gamma \sum_{i=1}^{K} \alpha_i^{(t)} \cdot \Delta B_i^{(t)}\right)$$
2. **多步深度监督 + 写入正交正则（$\mathcal{L}_{\text{orth}}$）**
3. **反事实留一信用分配（Counterfactual LOO Credit，$\mathcal{L}_{\text{cf}}$）**
   $$u_j = \mathcal{L}_{\text{task}}(B^{(-j)}) - \mathcal{L}_{\text{task}}(B_{\text{full}}), \quad \mathcal{L}_{\text{cf}} = \text{ReLU}(\delta - u_j) + \lambda_{\text{align}} \cdot \text{MSE}\!\left(\bar{\alpha}_j,\; \sigma(\kappa \cdot u_j)\right)$$

---

## 3. 双靶场实验设计（Dual Verifiable Testbeds）

### 靶场 1：多跳符号逻辑与矛盾证伪（`MultiHopLogic`）
- **任务形式**：给定一组符号逻辑规则与事实（含干扰分支与可选矛盾边），判断查询 `(src, dst)` 的三值状态：**`TRUE` / `FALSE` / `CONTRADICTION`**。
- **OOD 深度外推**：训练集跳数 $h \in [2, 4]$，OOD 测试集跳数 $h \in [5, 8]$；测试时允许黑板协商步数从 $T_{\text{train}}=4$ 外推到 $T_{\text{test}}=8\text{–}10$。

### 靶场 2：微型空间规则推理（`MiniARC`）
- **任务形式**：给定 $2\text{–}3$ 组 $6 \times 6$ 离散颜色网格示范对 + 1 个 `Query Input` 网格，归纳规则并生成 $6 \times 6$ 的 `Query Output` 网格。
- **内置规则家族与 OOD 复合评测**：镜像对称、重力下落、条件换色、封闭填充、锚点射线，以及未见过的**双规则组合（Compositional OOD）**。

---

## 4. 严格对照与消融实验矩阵

| 组别 | 模型配置 | 参数对齐策略 | 核心验证问题 |
| :--- | :--- | :--- | :--- |
| **M1: Monolithic-SameParam** | 标准 Pre-LN Transformer Encoder | **严格匹配总参数量**（误差 < 2%） | 同参数下，原生集群是否优于单体？ |
| **M2: Monolithic-2xParam** | 2 倍参数量/更深层单体 Transformer | 2× 参数上限对照 | 原生集群能否越级打赢更大单体？ |
| **M3: Homogeneous-Swarm** | 4 个结构相同的 `Explorer` Agent | 等参数 | 验证“真·结构异构”的独立收益 |
| **M4: Ablation-NoCredit** | 关闭 $\mathcal{L}_{\text{orth}}$ 与 $\mathcal{L}_{\text{cf}}$ | 等参数 | 验证反事实 LOO 与正交正则的价值 |
| **M5: LBS-Swarm (Ours)** | 完整 4 异构 Agent + 黑板 + 竞拍 + LOO + 正交 | 基准参数（~2M–5M） | 核心方案 |

---

## 5. 目录蓝图

```text
lbs-swarm/
├── docs/ENGINEERING_DESIGN.md
├── configs/
├── src/lbs_swarm/
│   ├── core/        # blackboard.py, agents.py, arbiter.py, swarm_model.py, baselines.py
│   ├── tasks/       # multihop_logic.py, mini_arc.py
│   ├── training/    # losses.py, trainer.py
│   └── server/      # app.py, static/
├── tests/
└── pyproject.toml
```
