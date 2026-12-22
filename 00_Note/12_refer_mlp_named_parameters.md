# `parameters()` 与 `named_parameters()`

## 1. `parameters()` 和 `named_parameters()` 从哪里来？

项目中的继承关系如下：

```text
nn.Module
    ↑
PreTrainedModel
    ↑
MiniMindForCausalLM
```

`parameters()` 和 `named_parameters()` 都由 `nn.Module` 提供，因此模型类不需要重新定义它们。

两者的区别：

```python
for p in model.parameters():
    ...  # 只拿到参数张量

for n, p in model.named_parameters():
    ...  # 同时拿到参数名称和参数张量
```

例如：

- `n`：`model.layers.0.mlp.experts.0.gate_proj.weight`
- `p`：对应的权重矩阵

`p.numel()` 返回张量中的元素数量，即这块权重的参数个数。

## 2. `named_parameters()` 为什么能找到内部的专家？

因为 PyTorch 会自动登记模型中的子模块。

当你执行：

```python
self.mlp = MOEFeedForward(config)
```

由于右侧是一个 `nn.Module`，PyTorch 会把它登记为名字叫 `mlp` 的子模块。

而 `MOEFeedForward` 内部又有：

```python
self.experts = nn.ModuleList([
    FeedForward(...)
    for _ in range(config.num_experts)
])
```

于是 PyTorch 又登记了 `experts`；`ModuleList` 则用 `0`、`1` 等名称登记其中的专家。

`named_parameters()` 会递归遍历这些登记关系，并拼接名称：

```text
MiniMindForCausalLM
└── model
    └── layers
        └── 0
            └── mlp
                └── experts
                    └── 0
                        └── gate_proj
                            └── weight
```

最终生成：

```text
model.layers.0.mlp.experts.0.gate_proj.weight
```

这里开头的 `model` 来自外层模型的 `self.model`，与外部变量是否叫 `model` 无关。

## 3. 字符串筛选在做什么？

```python
expert = sum(
    p.numel()
    for n, p in model.named_parameters()
    if 'mlp.experts.0.' in n
) / 1e6
```

执行顺序是：

1. 递归遍历参数。
2. 得到名称和张量。
3. 按名称筛选。
4. 累加元素数量。

`'mlp.experts.0.' in n` 是普通的字符串包含判断。它不负责寻找模块，只负责筛选已经生成的名称。

它会匹配：

```text
model.layers.0.mlp.experts.0.gate_proj.weight
model.layers.0.mlp.experts.0.down_proj.weight
model.layers.1.mlp.experts.0.gate_proj.weight
……
```

因此，`expert` 统计的是所有层中第 0 个专家的参数量之和，单位为百万（M）。

当前项目每层的专家大小相同，所以可以用它推算：

```python
expert * n_routed  # 所有普通专家的总参数量
expert * n_active  # 每个 token 选中的普通专家参数量
```

对于 `if 'mlp.shared_experts.0.' in n`，规则完全相同。但当前模型没有定义 `self.shared_experts`，所以匹配结果为空，`shared_expert` 为 0。

## 4. `mlp` 是什么，里面放了什么？

MLP 是 Multi-Layer Perceptron，即多层感知机。Transformer 代码中，常用 `mlp` 命名前馈网络部分。

在 `MiniMindBlock` 中：

```python
self.mlp = (
    FeedForward(config)
    if not config.use_moe
    else MOEFeedForward(config)
)
```

因此：

| 配置 | `self.mlp` 的内容 |
| --- | --- |
| 关闭 MoE | 一个 `FeedForward` |
| 开启 MoE | 一个包含路由器和多个专家的 `MOEFeedForward` |

在 Transformer 层中：

- 注意力模块让不同 token 之间交换信息。
- 前馈模块对每个 token 的特征分别做变换。

本项目的 `FeedForward` 是带门控的前馈网络：

```text
down_proj(act_fn(gate_proj(x)) * up_proj(x))
```

其中 `*` 是逐元素相乘。`gate_proj`、`up_proj` 将隐藏维度映射到中间维度，`down_proj` 再映射回隐藏维度。

MoE 则准备多个这样的 `FeedForward`，由路由器为每个 token 选择部分专家，并加权合并结果。

注意两个名字的区别：

| 名称 | 作用 |
| --- | --- |
| `MOEFeedForward.gate` | 决定选择哪些专家 |
| `FeedForward.gate_proj` | 专家内部用于特征变换的门控分支 |

## 5. 配置项也能通过 `named_parameters()` 找到吗？

配置项要通过配置对象访问：

```python
model.config.hidden_size
model.config.num_experts
model.config.to_dict()
```

`MiniMindConfig` 是配置对象，其中的整数、布尔值等没有注册为模型参数。

两者的关系是：

```text
配置项决定模型结构和参数形状
                 ↓
模型参数张量存放实际数值
                 ↓
训练通过优化器更新这些数值
```

例如：

```python
nn.Linear(config.hidden_size, config.vocab_size, bias=False)
```

权重形状为 `[vocab_size, hidden_size]`。`named_parameters()` 能遍历这个权重张量；两个维度的配置值则从 `config` 中读取。
