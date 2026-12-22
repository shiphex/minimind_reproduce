在指定的计算精度环境中，完成前向传播、计算总损失，并为梯度累积调整损失大小。

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps
```

我们先逐行理解，再看 autocast_ctx 为什么这样创建。

## 1. `res = model(...)`：前向传播并计算预测损失

```python
res = model(input_ids, labels=labels)
```

这是调用模型的 forward()，内部大致是：

```text
input_ids → Embedding → 多层 Transformer → 每个位置的 token 预测
                                                ↓
                                       与 labels 比较，得到 loss
```

因为传入了 labels，模型除了输出预测结果，还会计算交叉熵损失。

返回的 res 是包含多个字段的结果对象，其中这里用到了：

- res.loss：预测下一个 token 的损失，标签为 -100 的位置被忽略。
- res.aux_loss：MoE 路由的辅助负载均衡损失；普通非 MoE 模型返回 0。

## 2. 两个损失相加：确定训练目标

```python
loss = res.loss + res.aux_loss
```

对于普通模型：

```python
loss = res.loss + 0
```

对于 MoE 模型，除了学习正确预测，还要通过辅助损失约束专家使用的分布，避免路由过度集中到少数专家。

这里的 aux_loss 已经在模型内部乘过相应的系数，因此训练循环直接相加。

## 3. 除以累积步数：控制累积梯度的规模

```python
loss = loss / args.accumulation_steps
```

假设每 4 个 batch 更新一次参数，那么每个 batch 都计算：

```python
(loss / 4).backward()
```

因为梯度会累加，最终大致得到：

$$
g_{累积}=\frac{g₁+g₂+g₃+g₄}{4}
$$

这样得到的是这些 batch 梯度的平均值，避免累积 4 次后，梯度规模直接扩大到原来的约 4 倍。

默认 accumulation_steps=1 时，这一行不改变损失。

注意，第 33～36 行还没有计算梯度，也没有更新权重。下一行的 backward() 才开始反向传播，后面的 scaler.step(optimizer) 才触发参数更新。

## 4. `autocast_ctx` 是什么？

它是一个上下文管理器。ctx 通常是 context 的缩写。

你可以把：

```python
with autocast_ctx:
    ...
```

理解成：

> 在这个缩进块内，临时采用指定的计算规则；退出后，恢复之前的规则。

类似于：

```python
with open("data.txt") as f:
    ...
```

不过这里管理的资源是自动混合精度的状态。

GPU 上的 autocast 会根据运算种类，选择合适的浮点精度。例如，部分矩阵乘法使用较低精度，部分对数值更敏感的运算保留或采用 FP32。

因此它叫混合精度：计算过程中会使用不止一种精度，并不是把所有东西统一变成 16 位。

## 5. 为什么需要混合精度？

常见的浮点类型包括：

| 类型 | 位数 | 主要特点 |
|---|---:|---|
| float32，FP32 | 32 | 精度较高，存储和计算成本较高 |
| float16，FP16 | 16 | 表示范围较窄，容易出现溢出或下溢 |
| bfloat16，BF16 | 16 | 表示范围接近 FP32，但有效数字精度较低 |

在支持相应计算的 GPU 上，使用混合精度通常可以：

- 加快矩阵运算。
- 减少部分中间结果的显存占用。
- 通过让部分运算使用 FP32，兼顾数值稳定性。

这里有两个容易误解的地方：

- input_ids 和 labels 是整数索引，不会因为 autocast 就变成浮点数。
- autocast 主要控制运算时使用的精度，不会把模型保存的所有参数永久改成 FP16/BF16。

## 6. 为什么 `autocast_ctx` 要这样创建？

初始化代码在 第 114～117 行 (/E:/Workplace/Learn_project/minimind-contrib/trainer/train_full_sft.py:114)：

```python
device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
args.dtype = resolve_dtype(args.dtype, args.device)
dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

autocast_ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.cuda.amp.autocast(dtype=dtype)
)
```

它依次做了三件事。

第一，判断使用 CPU 还是 CUDA GPU：

```python
device_type = "cuda" if ... else "cpu"
```

第二，确定计算精度：

```python
args.dtype = resolve_dtype(args.dtype, args.device)
dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
```

默认请求 bfloat16。resolve_dtype() 会检查 CUDA GPU 是否原生支持 BF16；如果不支持，就回退到 FP16。接着，把字符串配置转换为 PyTorch 的类型对象。

第三，根据设备选择上下文。最后一行等价于：

```python
if device_type == "cpu":
    autocast_ctx = nullcontext()
else:
    autocast_ctx = torch.cuda.amp.autocast(dtype=dtype)
```

两种情况的效果是：

| 运行设备 | 创建的上下文 | with 内的行为 |
|---|---|---|
| CPU | nullcontext() | 不额外改变计算精度 |
| CUDA GPU | autocast(dtype=dtype) | 按配置启用自动混合精度 |

nullcontext() 就是一个“进入和退出时都不额外做事”的上下文管理器。

这样设计，训练循环只需要写一份：

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
    ...
```

不必在每个 batch 内重复写一遍 CPU 和 GPU 的分支。CPU 本身也有混合精度机制，但这份代码选择在 CPU 上不启用。

## 7. 为什么反向传播放在 `with` 外面？

代码结构是：

```python
with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps

scaler.scale(loss).backward()
```

前向传播期间，PyTorch 已经记录了计算图及相关运算使用的类型。离开 with 只会恢复自动混合精度的状态，不会删除计算图，因此外面仍然可以反向传播。

这里的 scaler 则解决另一个问题：FP16 表示范围较窄，小梯度可能下溢成零。因此它会先放大损失，让反向计算产生相应放大的梯度，再在更新参数前还原。

所以要区分这两次处理：

```python
loss / accumulation_steps  # 为梯度累积求平均
scaler.scale(loss)         # 为 FP16 的数值稳定性做缩放
```

它们目的不同。这个脚本只在使用 FP16 时启用 GradScaler；BF16 的表示范围较大，代码中不启用它。


---
## 反向传播


backward() 负责把各层参数的梯度算出来，真正修改参数的是后面的 scaler.step(optimizer)。

之所以一行代码就能让梯度传回前面的层，是因为 PyTorch 在前向传播时，已经自动记录了整个计算过程。

我们把它分成三步看。

### 1. 前向传播时，PyTorch 一边计算，一边记录“计算图”

执行：

```python
res = model(input_ids, labels=labels)
```

模型内部会进行很多运算：

```text
输入 → Embedding → Transformer 第 1 层 → 第 2 层 → … → 输出 → loss
           ↑               ↑                ↑
         参数 W₀         参数 W₁          参数 W₂
```

参与训练的参数通常都有：

```python
parameter.requires_grad == True
```

在梯度记录开启的情况下，PyTorch 会记录这些参数参与了什么运算，以及运算之间的依赖关系。这就是 **Autograd（自动求导）**构建的计算图。

所以，虽然训练循环只有一句：

```python
res = model(...)
```

模型内部每一层的计算都已经被记录下来了。混合精度的 autocast 不会关闭这个记录过程。

### 2. `backward()` 从 loss 出发，沿计算图反向计算梯度

先看一个只有两个权重的简化模型：

```python
h = w1 * x
y = w2 * h
loss = 0.5 * (y - target) ** 2
```

它的计算图是：

```text
x ──乘 w1──→ h ──乘 w2──→ y ──计算误差──→ loss
```

执行：

```python
loss.backward()
```

PyTorch 就沿图反向计算：

loss → y → h → w1
            ↘ w2

背后的数学原理是链式法则：如果一个变量通过中间结果影响最终损失，就把沿途的变化率乘起来。

对于后面的权重 w2：

$$
\frac{\partial L}{\partial w_2}=\frac{\partial L}{\partial y}\frac{\partial y}{\partial w_2}=(y-target)h
$$

对于前面的权重 w1，需要再穿过一层：

$$
\frac{\partial L}{\partial w_1}=\frac{\partial L}{\partial y}\frac{\partial y}{\partial h}\frac{\partial h}{\partial w_1}=(y-target)w_2x
$$

因此，前面的层虽然距离 loss 较远，也能通过中间运算得到梯度。Transformer 有更多运算和分支，原理相同，多个路径贡献的梯度会相加。

这些求导规则已经由 PyTorch 的算子实现，所以你不需要为每一层手写求导公式。

### 3. 梯度写入 `.grad`，优化器再修改参数

反向传播完成后，梯度会累加到各参数的 .grad 中：

```python
w1.grad  # loss 对 w1 的梯度
w2.grad  # loss 对 w2 的梯度
```

此时：

w1、w2 的值：还没有被 backward() 修改
w1.grad、w2.grad：已经计算出来

优化器在创建时就拿到了模型参数：

```python
optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
```

它持有这些参数的引用。等到执行：

```python
scaler.step(optimizer)
```

它便能读取每个参数的 .grad，结合学习率、历史梯度等信息，就地修改参数。

所以下一次执行 model(...) 时，用的就是更新后的权重。

### 4. 加上 scaler 以后，这个过程有什么变化？

你的代码是：

```python
scaler.scale(loss).backward()
```

当梯度缩放启用时，可以近似理解为：

```python
scaled_loss = loss * scale_factor
scaled_loss.backward()
```

根据链式法则，损失放大多少倍，算出来的梯度也会放大多少倍：

$$
\frac{\partial(sL)}{\partial w}=s\frac{\partial L}{\partial w}
$$

这样可以降低 FP16 下小梯度下溢的风险。更新参数前，再用 unscale_() 还原梯度。

结合你的完整代码，顺序是：

```python
# ① 前向计算，自动构建计算图
with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = (res.loss + res.aux_loss) / args.accumulation_steps

# ② 沿计算图反向求导，梯度累加到每个参数的 .grad
scaler.scale(loss).backward()

if step % args.accumulation_steps == 0 or step == iters:
    # ③ 还原梯度，并限制梯度整体大小
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

    # ④ 优化器读取 .grad，更新模型参数
    scaler.step(optimizer)
    scaler.update()

    # ⑤ 清空梯度，为下一组 batch 做准备
    optimizer.zero_grad(set_to_none=True)
```

注意第 ② 步是累加梯度，所以才支持多个 batch 反向传播后，再统一更新一次参数。zero_grad() 清掉的是梯度，训练学到的参数值会保留下来。
