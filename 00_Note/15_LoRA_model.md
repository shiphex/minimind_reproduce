# LoRA 模型原理与权重管理

## LoRA 网络结构的定义

假设预训练矩阵为 $W_0 \in \mathbb{R}^{d \times d}$，为了能够让模型能风格化的输出，可旁加一个权重网络 $\Delta W$。这个网络只需让模型能够风格化输出，故其参数两可以远小于 $W_0$ 。故 $\Delta W$ 可表示为两个更小参数权重 $B$ 和 $A$ 的低秩近似。

$$
h = (W_0 + \Delta W)x = W_0 x + BAx
$$

其中 $B \in \mathbb{R}^{d \times r}$ 、 $A \in \mathbb{R}^{r \times d}$ ，需要微调的参数由原先 $\Delta W$ 的 $d * d$ 个变成了 $B$ 和 $A$ 的 $2 * r * d$ 个。因此为了参数量的减小，$2 * r * d < d * d$ ，即 $2 * r < d$。

## 关于 LoRA 参数合并系数及超参数 $\alpha$

实际中在参数合并时，会在 LoRA 矩阵前加一个系数 $\frac{\alpha}{r}$ 即：

$$
h = (W_0 + \frac{\alpha}{r} \Delta W)x = (W_0 + \frac{\alpha}{r} BA)x
$$

为什么 LoRA 矩阵前加一个系数 $\frac{\alpha}{r}$ ，而不是直接使用一个超参数 $s$ ？

### 1. 核心原因：改变 $r$ 时，尽量不用重调学习率等超参

如果 $B \in \mathbb{R}^{d \times r}$、$A \in \mathbb{R}^{r \times d}$，那么增量矩阵本质上是 $r$ 个秩-1 矩阵的叠加：

$$
BA = \sum_{i=1}^{r} b_i a_i^T
$$

当 $r$ 变大（比如从 $8$ 调到 $64$）时，叠加的项数增加了 8 倍。如果不除以 $r$，旁路分支 $BAx$ 的数值量级也会随 $r$ 变大，导致每次想试一个更大的 $r$ 时，都得跟着重新调整学习率，否则很容易训练不稳定。

把 $\alpha$ 当作一个相对固定的“全局基准”，用分母的 $\frac{1}{r}$ 来自动做“平均/归一化”。 这样在调参扫 $r$（比如对比 $r=4, 8, 16, 64$）时，直接固定 $\alpha$ 就行，不需要每次手动换算新的系数 $s$，也不用大改学习率。

### 2. 工程语义

拆成 $\alpha$ 和 $r$ 写进代码或配置文件（比如 r=16, lora_alpha=32）比单独写一个 scale=0.125 更容易读懂，同时传达了两件事：

- 固定 $\alpha$，变 $r$： 强调“归一化”，控制改动容量时保持更新量级大体稳定。
- 固定比例，让 $\alpha = 2r$

$\frac{\alpha}{r}$ 是微调增量 $\Delta W$ 相对于原始权重 $W_0$ 的缩放强度。

### 3. rsLoRA（Rank-Stabilized LoRA）

直接除以 $r$ 只是一个偏粗糙的工程直觉。如果各分量近似独立、均值为 0，那么 $r$ 个项相加时，方差正比于 $r$，标准差正比于 $\sqrt{r}$（而不是 $r$）。所以如果严格按固定 $\alpha$ 并除以 $r$，当 $r$ 变得很大（比如 64、128）时，输出和梯度幅度反而会被压得太小（按 $\frac{1}{\sqrt{r}}$ 衰减），导致“高秩反而训不动”。因此 rsLoRA 提出把缩放系数从 $\frac{\alpha}{r}$ 改成：

$$
\frac{\alpha}{\sqrt{r}}
$$

## 关于计算与秩

把普通的矩阵乘法换个视角看就能瞬间明白：平时算乘法习惯用**内积视角**（一行乘一列，算出一个格子），而写成叠加形式是**外积视角**（一列乘一行，算出整张矩阵，最后全部加起来）。

### 1. 为什么可以拆成 $r$ 项相加？（代数推导）

按列拆开 $B \in \mathbb{R}^{d \times r}$，按行拆开 $A \in \mathbb{R}^{r \times d}$（这里 $b_i \in \mathbb{R}^{d \times 1}$ 是 $B$ 的第 $i$ 列，$a_i^T \in \mathbb{R}^{1 \times d}$ 是 $A$ 的第 $i$ 行）：

$$
B = \begin{bmatrix} b_1 & b_2 & \cdots & b_r \end{bmatrix}
$$

$$
A = \begin{bmatrix} a_1^T \\ a_2^T \\ \vdots \\ a_r^T \end{bmatrix}
$$

看结果矩阵 $BA$ 里任意一个位置 $(p, q)$ 的元素，按传统乘法规则它是：

$$
(BA)_{pq} = \sum_{i=1}^{r} B_{pi} A_{iq}
$$

仔细看里面的每一项 $B_{pi} A_{iq}$：当固定某个 $i$，让 $p$ 和 $q$ 遍历所有行列时，它拼出来的恰好就是**第 $i$ 列 $b_i$ 乘以第 $i$ 行 $a_i^T$**（一个 $d \times d$ 的外积矩阵）。

把原本“先固定 $(p,q)$ 对 $i$ 求和”，换成“**先固定 $i$ 算出整张矩阵，再把 $r$ 张矩阵逐元素相加**”：

$$
BA = b_1 a_1^T + b_2 a_2^T + \cdots + b_r a_r^T
$$

（在求和符号下就是 $\sum_{i=1}^{r} b_i a_i^T$。）

---

### 2. 列式数值举例（设 $d = 3, r = 2$）

取两个具体的小矩阵：

$$
B = \begin{bmatrix} 1 & 2 \\ 2 & -1 \\ 3 & 1 \end{bmatrix}, \quad A = \begin{bmatrix} 1 & 2 & 4 \\ 3 & 1 & -2 \end{bmatrix}
$$

按**外积展开**拆成 $r = 2$ 层：

* **第 1 层（$B$ 的第 1 列 $\times$ $A$ 的第 1 行）：**

$$
M_1 = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix} \begin{bmatrix} 1 & 2 & 4 \end{bmatrix}
$$

$$
M_1 = \begin{bmatrix} 1 & 2 & 4 \\ 2 & 4 & 8 \\ 3 & 6 & 12 \end{bmatrix}
$$

* **第 2 层（$B$ 的第 2 列 $\times$ $A$ 的第 2 行）：**

$$
M_2 = \begin{bmatrix} 2 \\ -1 \\ 1 \end{bmatrix} \begin{bmatrix} 3 & 1 & -2 \end{bmatrix}
$$

$$
M_2 = \begin{bmatrix} 6 & 2 & -4 \\ -3 & -1 & 2 \\ 3 & 1 & -2 \end{bmatrix}
$$

* **两层逐元素相加：**

$$
M_1 + M_2 = \begin{bmatrix} 7 & 4 & 0 \\ -1 & 3 & 10 \\ 6 & 7 & 10 \end{bmatrix}
$$

**用传统“行 $\times$ 列”核对几个格子：**

* 第 1 行第 1 列：$1 \times 1 + 2 \times 3 = 7$
* 第 1 行第 3 列：$1 \times 4 + 2 \times (-2) = 0$
* 第 2 行第 2 列：$2 \times 2 + (-1) \times 1 = 3$
* 第 3 行第 3 列：$3 \times 4 + 1 \times (-2) = 10$

结果完全一致——区别只是你**先横着算完相加**，还是**先竖着切出 $r$ 张完整矩阵再叠起来**。

---

### 3. 为什么每一层 $b_i a_i^T$ 一定是“秩-1”矩阵？

回头看上面的 $M_1$：

* **横向看每一行：** 第 1 行是 $1 \times [1, 2, 4]$，第 2 行是 $2 \times [1, 2, 4]$，第 3 行是 $3 \times [1, 2, 4]$——**所有行都完全成比例**，信息全挤在一条方向 $[1, 2, 4]$ 上。
* **纵向看每一列：** 所有列也都是 $[1, 2, 3]^T$ 的倍数。

线性独立的行（或列）只有 **1** 个，所以只要 $b_i$ 和 $a_i$ 都非零，它的秩就严格等于 **1**（若其中有零向量，则退化为全零矩阵，严谨说是秩 $\le 1$；比如 LoRA 刚初始化时 $B = 0$，所有层的秩一开始都是 0）。

再看叠完之后的 $M_1 + M_2$：第 1 行 $[7, 4, 0]$ 和第 2 行 $[-1, 3, 10]$ 已经不再成比例，但第 3 行恰好等于前两行之和（$[6, 7, 10] = [7, 4, 0] + [-1, 3, 10]$），所以总矩阵的秩最多就是 $r = 2$。

这也正好接回你上一个问题：在 LoRA 里，把 $r$ 从 8 调到 64，本质上就是**从“叠 8 张秩-1 补丁”变成“叠 64 张秩-1 补丁”**。补丁越多，能表达的矩阵越丰富，但直接相加出来的数值量级（和方差）也会跟着 $r$ 往上涨——所以论文才会想到在外面乘个 $\frac{\alpha}{r}$ 来压一压总幅度。

## LoRA 权重加载在哪里？

minimind 通过对模型(MiniMindModel)中的每个 transformer layer k 层（即 MiniMindBlock）中的 Attention（GQA）中输入与输出维度相同的 p_proj 和 o_proj 并行加载 LoRA 权重。

不过 Minimind 代码中通过：

```python
for name, module in model.named_modules():
    if isinstance(module, nn.Linear) and module.in_features == module.out_features:
```

筛选出 p_proj 和 o_proj。这需要对该模型具有一定的先验知识，即该模型只有  p_proj 和 o_proj 的输入维度和输出维度大小一致

### LoRA 位置的拓展资料

查到的公开 LoRA 实现仍然作用于 Block 内部的具体投影或权重，与你在 MiniMind 中看到的层级一致。但“只添加到 Q、O”不是通用规则。

截至 2026-12-29，我核对了下面几组公开资料。需要区分：基模厂商发布的模型和其他团队为该模型提供的 LoRA 微调方案，后者不能代表厂商内部全部训练流程。

| 模型与资料范围 | 实际选择的 LoRA 目标 | 与 MiniMind 的关系 |
|---|---|---|
| 阿里 Qwen4-35B-A3B，2026-12-04 发布；核对 Harness Hub 的公开适配器 | 仅选择 10 个完整注意力层中的 q_proj、k_proj、v_proj、o_proj；专家、线性注意力和视觉部分冻结 | 同样在具体投影旁添加分支，但包含 K/V，也没有覆盖所有 Block |
| DeepSeek-V4.1-Flash，2026 年下半年系列；核对 NVIDIA NeMo 的公开微调配置 | attn.wq_a、attn.wq_b、attn.wkv、attn.wo_b，以及 ffn.experts | 仍然针对 Block 内部的权重，但结构已经不能简单对应 MiniMind 的四个 Q/K/V/O 投影 |
| Google Gemma 4，补充对照，其通用模型发布早于下半年；核对 Google 当前官方教程 | 注意力的 Q/K/V/O，加 MLP 的 gate/up/down，共七类投影 | 同样的作用层级，同时覆盖注意力和前馈网络 |

对应证据：Qwen4 官方发布日期、Qwen4 适配器训练配置说明、NVIDIA 的 DeepSeek LoRA 配置、Google 官方 LoRA 教程、Gemma 发布记录。

最直接的证据是 LoRA 的前向计算代码。

Hugging Face PEFT 的标准线性层 LoRA 实现，核心计算可以简化为：

```python
result = base_layer(x)
result = result + lora_B(lora_A(dropout(x))) * scaling
```

也就是你在 MiniMind 中看到的：

```python
return original_forward(x) + lora(x)
```

两者的连接关系一致。可以直接查看 PEFT 的 Linear.forward() 源码。NVIDIA 的实现也明确计算原线性层输出，再与 LoRA 输出相加，见 NeMo LinearLoRA.forward()。

因此，你可以把现代模型的常见配置理解为下面这样，每个被选中的投影各自拥有 LoRA 参数：

```text
第 k 个 Block
│
├── Attention
│   ├── Q 投影：原计算 + LoRA_Q
│   ├── K 投影：原计算 + LoRA_K    ← 可以选择
│   ├── V 投影：原计算 + LoRA_V    ← 可以选择
│   └── O 投影：原计算 + LoRA_O
│
└── MLP / MoE
    ├── gate 投影：原计算 + LoRA_gate  ← 可以选择
    ├── up   投影：原计算 + LoRA_up    ← 可以选择
    └── down 投影：原计算 + LoRA_down  ← 可以选择
```

这是一张概念图；具体模型可能融合多个投影，或使用专门的专家权重实现。

这也说明 MiniMind 的 in_features == out_features 是项目自己的筛选策略。 Google 的教程直接列出七类目标，NVIDIA 则使用模块路径匹配；这些方案没有把“输入输出维度相等”作为 LoRA 的必要条件。

另外，DeepSeek 源码里的 q_lora_rank、wq_a → q_norm → wq_b 要单独理解：它们是基模结构本身的低秩投影，仅看到名称中的 lora，不能认定它就是后来并联添加的微调分支。NVIDIA 的配置是在这些已有投影上进一步添加适配器。见 DeepSeek 官方模型源码。

时间范围上，DeepSeek 最新的 1214 更新已于 12 月 14 日发布；上面核对的 NVIDIA 配置固定了 V4.1 的一个具体提交，不能据此声称已经验证了 1214 更新版的训练兼容性。官方更新公告

### 结构图

#### 单个线性层的 LoRA 分支

```mermaid
flowchart LR
    X["输入 x<br/>维度 768"] --> W["原线性层 W<br/>768 → 768<br/>训练时冻结"]
    X --> A["LoRA A<br/>768 → 16<br/>可训练"]
    A --> B["LoRA B<br/>16 → 768<br/>可训练"]
    B --> S["乘以 alpha / rank"]
    W --> ADD(("＋"))
    S --> ADD
    ADD --> Y["输出<br/>维度 768"]
```

下面两张图对应当前项目的默认 LoRA 训练配置：hidden_size=768、num_hidden_layers=8、rank=16、不开启 MoE。原模型参数冻结，只有橙色的 LoRA 参数参与训练。

B 表示 batch size，T 表示序列长度，s = alpha / rank，默认 s=1。图中省略推理时的 KV Cache，按逻辑计算流程绘制。

#### 完整模型：LoRA 位于每个 Block 内部

```mermaid
flowchart TD
    INPUT["input_ids<br/>形状：B × T"]
    EMB["embed_tokens<br/>token ID → 768维向量"]
    DROP["Embedding Dropout"]

    BLOCK0["MiniMindBlock 0<br/>内部有 LoRA_Q、LoRA_O"]
    BLOCK1["MiniMindBlock 1<br/>内部有独立的 LoRA_Q、LoRA_O"]
    MORE["……"]
    BLOCK7["MiniMindBlock 7<br/>内部有独立的 LoRA_Q、LoRA_O"]

    NORM["最终 RMSNorm<br/>形状：B × T × 768"]
    HEAD["lm_head<br/>768 → 6400"]
    LOGITS["logits：词表分数<br/>形状：B × T × 6400"]

    INPUT --> EMB --> DROP
    DROP --> BLOCK0 --> BLOCK1 --> MORE --> BLOCK7
    BLOCK7 --> NORM --> HEAD --> LOGITS

    classDef block fill:#e8f0fe,stroke:#4277b9,color:#111;
    class BLOCK0,BLOCK1,BLOCK7 block;
```

#### 放大任意一个 MiniMindBlock：显示 LoRA、GQA、MLP 和残差连接

```mermaid
flowchart TD
    X["Block 输入 x<br/>B × T × 768"]
    N1["input_layernorm<br/>RMSNorm"]
    X --> N1

    subgraph ATT["self_attn：分组查询注意力 GQA"]
        direction TB

        QBASE["原 q_proj<br/>768 → 768"]

        QA["LoRA_Q：A<br/>768 → 16"]
        QB["LoRA_Q：B<br/>16 → 768"]
        QS["乘以缩放系数 s"]
        QADD(("相加"))

        QA --> QB --> QS --> QADD
        QBASE --> QADD

        QHEAD["Q：拆分为 8 个头<br/>每头 96 维<br/>q_norm → RoPE"]

        QADD --> QHEAD

        KBASE["原 k_proj<br/>768 → 384"]
        KHEAD["K：拆分为 4 个头<br/>每头 96 维<br/>k_norm → RoPE"]
        KREP["repeat_kv × 2<br/>4 个 K 头 → 8 个 K 头"]

        KBASE --> KHEAD --> KREP

        VBASE["原 v_proj<br/>768 → 384"]
        VHEAD["V：拆分为 4 个头<br/>每头 96 维"]
        VREP["repeat_kv × 2<br/>4 个 V 头 → 8 个 V 头"]

        VBASE --> VHEAD --> VREP

        ATTN["注意力计算<br/>softmax 加上因果 mask 的 QKᵀ / √96<br/>再经过 attention dropout，与 V 相乘"]

        QHEAD -->|"Q"| ATTN
        KREP -->|"K"| ATTN
        VREP -->|"V"| ATTN

        CONCAT["拼接 8 个头<br/>8 × 96 = 768 维"]
        ATTN --> CONCAT

        OBASE["原 o_proj<br/>768 → 768"]

        OA["LoRA_O：A<br/>768 → 16"]
        OB["LoRA_O：B<br/>16 → 768"]
        OS["乘以缩放系数 s"]
        OADD(("相加"))

        CONCAT --> OBASE --> OADD
        CONCAT --> OA --> OB --> OS --> OADD

        RDROP["resid_dropout"]
        OADD --> RDROP
    end

    N1 --> QBASE
    N1 --> QA
    N1 --> KBASE
    N1 --> VBASE

    ADD1(("残差相加"))
    X -->|"第一条残差：原始 x"| ADD1
    RDROP --> ADD1

    H["注意力子层输出 h<br/>B × T × 768"]
    ADD1 --> H

    N2["post_attention_layernorm<br/>RMSNorm"]
    H --> N2

    subgraph MLP["mlp：FeedForward，默认不添加 LoRA"]
        direction TB

        GATE["gate_proj<br/>768 → 2432"]
        ACT["SiLU 激活"]
        UP["up_proj<br/>768 → 2432"]
        MUL(("逐元素相乘"))
        DOWN["down_proj<br/>2432 → 768"]

        GATE --> ACT --> MUL
        UP --> MUL
        MUL --> DOWN
    end

    N2 --> GATE
    N2 --> UP

    ADD2(("残差相加"))
    H -->|"第二条残差：h"| ADD2
    DOWN --> ADD2

    Y["Block 输出<br/>B × T × 768<br/>传给下一个 Block"]
    ADD2 --> Y

    classDef frozen fill:#e8f0fe,stroke:#4277b9,color:#111;
    classDef trainable fill:#fff0d9,stroke:#d48806,color:#111;
    classDef addition fill:#e9f7ef,stroke:#389e60,color:#111;

    class QBASE,KBASE,VBASE,OBASE,N1,N2,GATE,UP,DOWN frozen;
    class QA,QB,OA,OB trainable;
    class QADD,OADD,ADD1,ADD2 addition;
```

注意力节点中的公式准确写法为：

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{Dropout}\!\left(
\operatorname{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt{96}}+M\right)
\right)V
$$

其中 M 是因果 mask。图中的两处 LoRA 分别计算：

```text
Q = 原 q_proj 的输出 + s × B_Q(A_Q(输入))
O = 原 o_proj 的输出 + s × B_O(A_O(输入))
```

默认每个 Block 有两个独立的 LoRA 分支，8 个 Block 共 16 个分支；每个分支包含 A、B 两个可训练矩阵。

## 反向传播的计算

## 关于 A、B 矩阵的初始化

## 函数

### `apply_lora`

为模型添加 LoRA 层, 并更新 p_proj 和 o_proj 前向传播函数.

### `load_lora`

load_lora(model, path) 的作用是：从文件读取 LoRA 权重，加载到模型中已经存在的 LoRA 子模块。

调用前需要先通过 apply_lora() 创建 LoRA 分支：

```python
apply_lora(model, rank=16)
load_lora(model, "lora_weights.pth")
```

#### 函数的完整流程

```python
def load_lora(model, path):
    # 1. 读取权重字典，并将张量映射到模型所在设备
    state_dict = torch.load(path, map_location=model.device)

    # 2. 删除文件键名开头可能存在的 DDP 前缀 module.
    state_dict = {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in state_dict.items()
    }

    # 3. 递归遍历当前模型的模块
    for name, module in model.named_modules():

        # 4. 只处理已经挂载了 LoRA 分支的模块
        if hasattr(module, 'lora'):

            # 5. 筛选当前模块的 LoRA 状态，并转换为局部名称
            lora_state = {
                k.replace(f'{name}.lora.', ''): v
                for k, v in state_dict.items()
                if f'{name}.lora.' in k
            }

            # 6. 将权重加载到当前模块的 LoRA 分支
            module.lora.load_state_dict(lora_state, strict=False)
```

#### 三个关键变量

| 变量 | 来源 | 含义 |
|---|---|---|
| state_dict | 权重文件 | 名称到张量的映射字典，通常包含所有 LoRA 分支的状态 |
| name、module | model.named_modules() | 当前内存中模块的完整路径，以及模块对象 |
| lora_state | 从 state_dict 筛选得到 | 当前一个 LoRA 分支所需的局部状态字典 |

state_dict 本身不包含完整网络结构。例如：

```python
{
    "model.layers.0.self_attn.q_proj.lora.A.weight": tensor(...),
    "model.layers.0.self_attn.q_proj.lora.B.weight": tensor(...),
    "model.layers.0.self_attn.q_proj.lora.scaling": tensor(...),
}
```

其中 A.weight、B.weight 是可训练参数；scaling 是通过 register_buffer() 注册的缓冲区，也会被保存和加载。

```text
module.model.layers.0.self_attn.q_proj.lora.A.weight
```

逐段对应如下：

| 名称片段 | 来源 |
|---|---|
| module | DDP 包装对象保存原模型的属性 |
| model | MiniMindForCausalLM 中的 self.model |
| layers | MiniMindModel 中的 self.layers |
| 0 | ModuleList 中第 0 个 Block |
| self_attn | Block 中的 self.self_attn |
| q_proj | Attention 中的 self.q_proj |
| lora | setattr(module, "lora", lora) 添加的子模块 |
| A | LoRA 中的 self.A |
| weight | nn.Linear 自带的权重参数 |

对应到代码，就是这样一层层建立的：

```python
# MiniMindForCausalLM
self.model = MiniMindModel(self.config)

# MiniMindModel
self.layers = nn.ModuleList([...])

# MiniMindBlock
self.self_attn = Attention(config)

# Attention
self.q_proj = nn.Linear(...)

# apply_lora：给 q_proj 添加名为 lora 的子模块
setattr(module, "lora", lora)

# LoRA
self.A = nn.Linear(...)
```

所以，如果模型已经包装 DDP，这个权重可以通过下面的 Python 表达式访问：

```python
model.module.model.layers[0].self_attn.q_proj.lora.A.weight
```

转换成权重字典的键名时，就是：

```text
"module.model.layers.0.self_attn.q_proj.lora.A.weight"
```

名称来自属性名，而不是类名。 比如类叫 Attention，但因为赋值给了 self.self_attn，路径里出现的是 self_attn。

另外，本项目的 save_lora() 是把两部分名称显式拼接起来：

```python
# 当前线性层在整个模型中的路径
name = "model.layers.0.self_attn.q_proj"

# module.lora.state_dict() 中的局部权重名称
k = "A.weight"

# 拼成完整保存名称
full_name = f"{name}.lora.{k}"
# "model.layers.0.self_attn.q_proj.lora.A.weight"
```

其中，name 由 model.named_modules() 自动生成，k 由 LoRA 子模块的 state_dict() 自动生成。

#### 权重名称的转换过程

以第 0 个 Block 的 Q 投影为例：

文件中的完整键名：

```text
module.model.layers.0.self_attn.q_proj.lora.A.weight
    │
    │ 删除 DDP 前缀：删除开头的 module.
    ▼
model.layers.0.self_attn.q_proj.lora.A.weight
    │
    │ 转换局部键名：删除当前模块路径 name + ".lora."
    ▼
A.weight
    │
    │ 加载分支权重：加载到 module.lora
    ▼
当前 Q 投影的 LoRA A 矩阵
```

重命名只改变字典的键，权重张量数值不变。module.lora 由 apply_lora() 提前创建，load_lora() 负责填入保存的数值。

#### 为什么保留删除 DDP 前缀的步骤

文件中的键名来自保存时的模型结构；name 来自加载时的模型结构，两者可能具有不同的包装前缀。

如果文件键带 module.，当前模型路径却没有它，直接执行 `k.replace(f'{name}.lora.', '')` 会得到：

```text
module.A.weight
```

LoRA 子模块需要的是 A.weight，因此需要先统一名称。当前 save_lora() 已经会删除 DDP 前缀，所以删除 DDP 前缀的步骤对正常保存的文件通常不产生变化，主要用于兼容带前缀的文件。

#### 加载时需要注意

- 先创建匹配的 LoRA 结构，rank 等配置需要与保存的权重形状一致。
- 当前函数按未包装模型使用；DDP 模型应传入 ddp_model.module。
- getattr(model, '_orig_mod', model) 用于取得 torch.compile() 包装前的模型对象，不能代替修改文件字典中的键名。
- strict=False 允许缺少键或出现多余键，因此名称错误可能导致权重未加载而不抛异常；张量形状不匹配通常仍会报错。
- 该函数加载 LoRA 状态，训练参数冻结、优化器恢复等由其他代码负责。

#### 模块对象与权重字典的区别

输出的的 module 是一个 nn.Linear 对象，例如某个 Block 的 q_proj 或 o_proj，并且已经挂载了 lora 子模块。它不是字典。

以默认配置下的 q_proj 为例，它的结构可以理解为：

```text
module：nn.Linear
│
├── in_features = 768
├── out_features = 768
├── weight：Parameter，形状 [768, 768]
├── bias = None
│
├── lora：LoRA 子模块
│   ├── rank = 16
│   ├── scaling：标量 Tensor，默认值为 1
│   ├── A：nn.Linear
│   │   └── weight：Parameter，形状 [16, 768]
│   └── B：nn.Linear
│       └── weight：Parameter，形状 [768, 16]
│
└── forward：已替换为“原线性计算 + LoRA 分支计算”
```

这里的 module 来自循环：

```python
for name, module in model.named_modules():
```

例如这一轮：

```python
name = "model.layers.0.self_attn.q_proj"
module = model.model.layers[0].self_attn.q_proj
```

对象和权重字典的区别可以通过下面两种调用看出来：

```python
module.state_dict()
# 当前整个线性层的状态：
# {
#     "weight": ...,
#     "lora.scaling": ...,
#     "lora.A.weight": ...,
#     "lora.B.weight": ...,
# }

module.lora.state_dict()
# 仅 LoRA 子模块的状态：
# {
#     "scaling": ...,
#     "A.weight": ...,
#     "B.weight": ...,
# }
```

```python
module.lora.load_state_dict(lora_state, strict=False)
```

就是取出当前线性层里的 LoRA 子模块，将 lora_state 中的数值加载进去，不会修改原线性层的 module.weight。

另外，这里的变量名 module 只是“当前遍历到的模块”，与 DDP 键名前缀中的 "module." 是两个不同概念。

#### 为什么读取权重后还要调用 `load_state_dict()`

load_lora 函数的意义何在呢，state_dict 的模型中已经有 lora 权重了，为什么还要获取 lora 权重的名字又重新 load_state_dict 回去？

对，你这里的 p_proj 应该是 q_proj。在当前默认配置下，只有 q_proj、o_proj 会被挂载 lora。

关键在于：文件中的 LoRA 权重，和当前内存中 model 的 LoRA 参数，是两份不同的数据。torch.load() 读取文件后，不会自动更新 model。

以训练完成后，重新启动程序进行推理为例：

##### 1. 创建基模，加载基模权重

```python
model = ...
```

##### 2. 创建新的 LoRA 分支

```python
apply_lora(model, rank=16)
```

此时模型里虽然有 module.lora，但它仍是刚初始化的：

```text
当前 model 中：
  lora.A.weight：随机初始化
  lora.B.weight：全零

已训练的权重文件中：
  lora.A.weight：训练后的数值
  lora.B.weight：训练后的数值
```

接着执行：

```python
state_dict = torch.load(path, map_location=model.device)
```

只是将文件内容读成一个独立的字典：

```text
权重文件 ──torch.load──→ state_dict 字典

当前 model：仍然保持原来的参数数值
```

直到调用 LoRA 子模块的 `load_state_dict()`：

```python
module.lora.load_state_dict(lora_state, strict=False)
```

才把字典中的训练结果复制到当前模型：

```text
state_dict 中的训练结果
          │
          │ 筛选当前分支，转换成局部键名
          ▼
     lora_state
          │
          │ load_state_dict()
          ▼
当前 model 中对应的 module.lora
```

因此，这里没有“把模型自身的权重取出，再原样装回去”，而是“把文件里保存的训练结果装进新创建的模型”。

至于为什么逐个分支筛选，是作者的实现选择。如果文件中的完整键名已经与当前模型完全匹配，也可以在 apply_lora() 后直接：

```python
model.load_state_dict(state_dict, strict=False)
```

因为文件只有 LoRA 状态，这样会加载匹配的 LoRA 参数，缺少的基模参数保持原值。逐分支加载则把加载范围明确限定在 module.lora 内。

### `save_lora`

保存训练好的 LoRA 权重.

#### 为什么有的键没有 `.weight`？

当前 LoRA 类的 state_dict() 包含：

```python
{
    "A.weight": ...,  # A 线性层的权重矩阵
    "B.weight": ...,  # B 线性层的权重矩阵
    "scaling": ...,   # 注册的缩放系数缓冲区
}
```

scaling 来自：

```python
self.register_buffer(
    "scaling",
    torch.tensor(scaling, dtype=torch.float32)
)
```

它是一个需要保存的标量缓冲区，名称就是 "scaling"，因此没有 .weight。而 rank 是普通 Python 属性，没有注册为参数或缓冲区，所以不会出现在这个字典中。

### `merge_lora`

merge_lora() 的作用是：把训练好的 LoRA 增量合并进基模权重，保存成一个无需额外 LoRA 分支就能使用的完整模型权重文件。

#### 合并原理

之前的线性层计算是：

$$
y=Wx+sB(Ax),\quad s=\frac{\alpha}{r}
$$

利用矩阵乘法，可以改写为：

$$
y=(W+sBA)x
$$

所以定义新权重：

$$
W_{merged}=W+sBA
$$

就可以把两条并行分支合成一次线性计算：

```text
合并前：
输入 x ──┬── 原权重 W ─────────┬── 相加 → 输出
         └── A → B → 乘以 s ───┘

合并后：
输入 x ───── 新权重 W_merged ─────→ 输出
```

以默认 rank=16 的 Q 投影为例：

```text
B.weight：[768, 16]
A.weight：[16, 768]

B @ A：   [768, 768]
原权重 W：[768, 768]
```

形状一致，因此可以直接相加。

#### 对应到函数中的步骤

1. 加载训练好的 LoRA 状态。

   ```python
   load_lora(model, lora_path)
   ```

2. 收集基模状态，排除单独的 LoRA 参数。

   ```python
   state_dict = {
       k: v.cpu().half()
       for k, v in raw_model.state_dict().items()
       if '.lora.' not in k
   }
   ```

3. 计算权重增量，加到原权重上。

   ```python
   delta = (
       module.lora.B.weight.data.float()
       @ module.lora.A.weight.data.float()
   ) * module.lora.scaling.float()

   state_dict[f'{name}.weight'] += delta.cpu()
   ```

   这部分使用 FP32 计算，之后转为 FP16 保存。

4. 保存完整的合并权重。

   ```python
   torch.save(state_dict, save_path)
   ```

#### 它与其他两个函数的区别

| 函数 | 用途 |
|---|---|
| save_lora() | 只保存 LoRA 状态，文件较小，使用时还需要基模和 LoRA 分支 |
| load_lora() | 将保存的 LoRA 状态加载到已有分支中 |
| merge_lora() | 将基模与 LoRA 合并，保存完整模型权重，推理时省去额外分支计算 |

调用前，model 需要已经加载对应的基模权重，并通过 apply_lora() 创建匹配的分支。合并后的文件应加载到没有添加 LoRA 分支的新模型中使用。

注意，这个实现修改的是用于保存的 state_dict，不会移除当前内存中模型的 LoRA 分支。合并前后的计算在数学上等价，但保存为 FP16 会引入浮点舍入误差。

#### 准备原权重的 FP32 副本

```python
state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
```

作用是：复制当前线性层的原始权重，转成 CPU 上的 FP32 张量，放进待保存的字典，为后面叠加 LoRA 增量做准备。

逐段来看：

| 表达式 | 含义 |
|---|---|
| module.weight.data | 取得当前线性层的权重数据 |
| .clone() | 创建独立副本，避免后续加法修改原模型的权重 |
| .cpu() | 将副本放到 CPU |
| .float() | 转为 FP32，供合并计算使用 |
| state_dict[f'{name}.weight'] = ... | 用该副本替换字典中对应的权重条目 |

例如：

```python
name = "model.layers.0.self_attn.q_proj"
```

那么它更新的字典键就是：

```text
"model.layers.0.self_attn.q_proj.weight"
```

结合后面几行，整个过程是：

```python
# 先准备原权重的 FP32 副本
state_dict[key] = 原权重副本

# 在副本上加 LoRA 增量
state_dict[key] += delta.cpu()

# 合并完成，转为 FP16 以便保存
state_dict[key] = state_dict[key].half()
```

收集基模状态时，虽然已经收集过权重，但当时通过 `v.cpu().half()` 统一转成了 FP16；`module.weight.data.clone().cpu().float()` 重新从原模型取值，为线性层的合并提供 FP32 副本。

#### 为什么还要 `.data`

因为两处取得权重的方式不同，但准备原权重 FP32 副本时并不是必须用 `.data`。

save_loar 的 v 来自 state_dict()：

```python
for k, v in module.lora.state_dict().items():
```

state_dict() 默认返回已经与计算图分离的张量，所以直接：

```python
v.cpu().half()
```

即可，不需要再写 .data。

merge_lora 则直接访问模型参数：

```python
module.weight
```

它是 nn.Parameter，可能参与梯度计算。作者使用：

```python
module.weight.data
```

取得不参与梯度记录的权重数据，供导出、合并使用。

不过，更推荐显式使用 .detach()：

```python
state_dict[f'{name}.weight'] = (
    module.weight.detach().clone().cpu().float()
)
```

其中两个操作作用不同：

- .detach()：与计算图分离，不记录梯度。
- .clone()：复制数据，防止后面的 += delta 修改原模型权重。

可以这样记：

```text
save_loar：state_dict() 已默认分离计算图 → 直接使用 v
merge_lora：直接读取 Parameter          → 用 detach() 显式分离，再复制
```

.data 也能达到这里取数值的目的，但会绕开部分自动求导安全检查，通常优先使用 .detach()。
