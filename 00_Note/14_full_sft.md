
# 1. 什么是 SFT？


# 2. 为什么要 SFT？


# 3. 在哪里需要 SFT？他的边界又是什么？


# 4. 什么时候需要 SFT？


# 5. 使用什么进行 SFT？


# 6. 如何进行 SFT？

## 6.1 设计初始化环境和随机种子
1. 选定用于训练的显卡编号
2. 为用于训练的显卡设置对应显卡编号的随机种子

> 为什么 [train_full_sft.py](trainer/train_full_sft.py) 行使用 dist.get_rank() 配置随机种子而不使用 L04 得到的 local_rank ？
> 因为 **`local_rank` 只在当前机器内唯一，而 `dist.get_rank()` 在整个分布式任务中唯一**。[PyTorch 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)
> 
> 例如两台机器，每台启动两个 GPU 进程，`seed=42`：
> 
> | 进程 | `local_rank` | `dist.get_rank()` | `seed + local_rank` | `seed + rank` |
> |---|---:|---:|---:|---:|
> | 机器 A，GPU 0 | 0 | 0 | 42 | 42 |
> | 机器 A，GPU 1 | 1 | 1 | 43 | 43 |
> | 机器 B，GPU 0 | 0 | 2 | 42 | 44 |
> | 机器 B，GPU 1 | 1 | 3 | 43 | 45 |
> 
> 因此，这两行的目的不同：
> 
> ```python
> # 选择当前机器上的 GPU，所以用本地编号
> args.device = f"cuda:{local_rank}"
> 
> # 给不同进程设置不同的初始随机种子，所以用全局编号
> setup_seed(args.seed + dist.get_rank())
> ```
> 
> 如果只在**单台机器**上运行，常规启动方式下两种编号相同，替换后效果一样；多机时，使用 `local_rank` 会让不同机器上的进程重复使用相同种子。
> 
> 还有一个这份代码里的细节：[第 154 行](/E:/Workplace/Learn_project/minimind-contrib/trainer/train_full_sft.py:154) 每轮又执行了：
> 
> ```python
> setup_seed(args.seed + epoch)
> ```
> 
> 所以第 106 行只是设置**初始化阶段**的随机种子，并不意味着整个训练过程中各进程始终使用不同种子。

> 为什么不能使用相同的随机种子？
> 同一个种子加上相同的随机调用顺序，可能让不同 GPU 对各自的数据生成相同的 Dropout 掩码。这会使随机扰动相关，减少多样性，但不意味着训练就会出错。

## 6.2 配置目录、模型参数、检查 ckp
1. 设置模型保存目录
2. 配置训练参数
3. 加载检查点保存的模型权重（如有）

## 6.3 设置混合精度
1. 获取当前设备类型
2. 检查是否为英伟达显卡且支持 bfloat16
3. 创建一个上下文管理器，决定后续计算是否启用自动混合精度
   - CPU：nullcontext() 什么也不做，按照原本的数据类型计算。
   - CUDA：启用自动混合精度，适合的算子使用前面选定的 bfloat16 或 float16，需要更高精度的算子保留 float32，以兼顾速度、显存和数值稳定性。(控制前向计算的混合精度，autocast 不会把整个模型的参数统一转换成低精度)
> 创建一个控制自动混合精度计算的上下文：
> 
> autocast_ctx = (
>     nullcontext()
>     if device_type == "cpu"
>     else torch.cuda.amp.autocast(dtype=dtype)
> )
> 
> 根据设备选择：
> 
> - CPU：使用 nullcontext()，进入上下文时不做额外操作。
> - GPU：使用 autocast(dtype=dtype)，让 PyTorch 按算子自动选择计算精度。适合的运算使用 FP16/BF16，提高速度、减少显存占用；需要更高精度的运算使用 FP32，以保持数值稳定。
> 
> 创建后，在训练循环中使用：
> 
> with autocast_ctx:
>     res = model(input_ids, labels=labels)
>     loss = res.loss + res.aux_loss
>     loss = loss / args.accumulation_steps

## 6.4 配 wandb
初始化 wandb

## 6.5 定义模型、数据、优化器
1. 定义/加载模型权重，加载分词器
2. 加载训练数据
3. DistributedSampler 创建采样器，确定当前进程如何取索引。这一行主要保存配置。真正生成索引发生在迭代采样器时。
4. 创建一个梯度缩放器(float16 时启用，缓解 FP16 反向传播时的梯度下溢)
> scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
> 
> 创建了一个梯度缩放器，仅当训练精度为 float16 时启用。
> 
> FP16 能表示的数值范围较小，反向传播中的微小梯度可能变成 0（下溢）。梯度缩放器通过以下步骤缓解这个问题：
> 
> 1. 将 loss 放大，再反向传播，使梯度也同比放大：
> 
>    scaler.scale(loss).backward()
> 2. 更新参数前，把梯度还原：
> 
>    scaler.unscale_(optimizer)
> 3. 执行参数更新，并动态调整缩放倍数：
> 
>    scaler.step(optimizer)
> scaler.update()
>    如果发现梯度包含 inf 或 NaN，会跳过这次参数更新。
> 
> 这一行启用的是梯度缩放。 前面的 autocast_ctx 负责混合精度计算，两者配合使用。默认配置是 bfloat16，所以这里的缩放功能默认关闭，因为 BF16 通常不需要梯度缩放。
5. 创建 AdamW 优化器
optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

两个参数分别是：

   - model.parameters()：把模型参数交给优化器管理。
   - lr=args.learning_rate：设置初始学习率，这个脚本默认是 1e-5。

创建优化器时还不会更新参数。 后续训练时：

scaler.scale(loss).backward()  # 计算梯度
scaler.step(optimizer)        # 通过优化器更新参数
optimizer.zero_grad(set_to_none=True)  # 清除梯度

AdamW 会根据梯度和历史统计量调整参数，并应用权重衰减。可以理解为：反向传播计算“该往哪里调整”，优化器负责实际执行调整。


## 6.6 从 ckp 恢复状态

- epoch 是必需字段：断点应该记录训练到了第几轮；缺少它，就报错。
- step 允许缺失：如果断点没记录训练到了这一轮的第几步，就按 0 处理，从这一轮开头开始。


## 6.7 编译和分布式包装
1. 选择是否使用 torch.compile 加速
2. 选择是否启用多卡训练


## 6.8 开始训练
1. 告诉分布式采样器当前训练到了第几轮，让每一轮使用不同的数据打乱顺序
DistributedSampler 默认会打乱样本顺序，打乱使用的随机种子与 epoch 有关。例如：

第 0 轮：打乱为 [3, 0, 5, 2, 1, 4]，再分给各进程
第 1 轮：打乱为 [1, 4, 0, 5, 3, 2]，再分给各进程

如果不调用 set_epoch()，采样器每轮可能一直使用相同的打乱顺序。

它打乱的是训练集中样本的索引，因此每一轮读取训练数据的次序会不同。 训练集文件本身不会被修改。

比如训练集有 6 条样本：

索引： 0  1  2  3  4  5
样本： A  B  C  D  E  F

假设用两张 GPU、两个进程训练，采样过程可以理解为：

第 0 轮
打乱索引：[3, 0, 5, 2, 1, 4]
进程 0：读取 D、F、B
进程 1：读取 A、C、E

第 1 轮
打乱索引：[1, 4, 0, 5, 3, 2]
进程 0：读取 B、A、D
进程 1：读取 E、F、C

所以，每轮整体仍然遍历同一个训练集，但读取次序、每个进程分到的样本，以及组成的 batch 都可能变化。 这样能减少模型对固定样本排列的依赖。

train_sampler.set_epoch(epoch)

就是让采样器根据当前轮数，生成这一轮对应的打乱顺序。

2. 为每一批次设置一个随机种子
3. 生成一个训练集中的数据随机重排的索引列表
4. 设置跳过的起始轮的已经训练过的批次
   例如，断点记录：

start_epoch = 2
start_step = 100

表示第 2 轮已经完成了 100 个批次。恢复后：

| 当前轮数 | skip | 行为 |
|---|---:|---|
| epoch = 2 | 100 | 跳过这一轮前 100 个批次，继续训练 |
| epoch = 3 | 0 | 新的一轮，从第一个批次开始 |
| epoch = 4 | 0 | 同样从头遍历这一轮 |

所以，epoch == start_epoch 这个条件是为了只在恢复训练的第一轮跳过批次，后面的轮次正常完整训练。这里的 100 指的是 100 个 batch，不是 100 条样本。

5. 得到分批次的训练数据 batch_sampler

> 数据分片则恰好需要大家协调一致，需要让各进程使用相同的种子。例如先得到共同的打乱结果：
> 共同顺序：[3, 0, 2, 1]
> rank 0 取：[3, 2]
> rank 1 取：[0, 1]
> 如果各自独立打乱再分片，就可能重复取样并遗漏部分样本。

6. 创建数据加载器

把前面安排好的样本索引，转成一批批实际的训练数据：

loader = DataLoader(
    train_ds,
    batch_sampler=batch_sampler,
    num_workers=args.num_workers,
    pin_memory=True
)

各参数的作用：

| 参数 | 作用 |
|---|---|
| train_ds | 数据来源，负责根据索引返回样本 |
| batch_sampler | 决定每批取哪些索引，以及跳过哪些批次 |
| num_workers | 使用多少个子进程加载数据；0 表示由当前进程加载 |
| pin_memory=True | 使用锁页内存，有助于加快 CPU 数据向 GPU 的传输 |

比如 batch_sampler 给出：

[5, 2, 0]

DataLoader 就会读取：

train_ds[5]
train_ds[2]
train_ds[0]

这个项目的每条样本都会返回 input_ids 和 labels，加载器默认把它们分别堆叠：

3 条样本各自的 input_ids → 一批 input_ids
3 条样本各自的 labels    → 一批 labels

每个张量的形状：[3, max_seq_len]

后面训练循环取到的就是这些数据：

for step, (input_ids, labels) in enumerate(loader, ...):

DataLoader 只是创建加载器，后面遍历 loader 时才实际加载数据。 pin_memory=True 也不会自动将数据搬到 GPU，搬运是在 train_epoch 的 .to(args.device) 中完成的。

GPU 通过 DMA 直接传输数据时，需要 CPU 端的内存保持稳定。 所以：

普通 CPU 内存 → GPU
可能需要先暂存到锁页内存，再传输

锁页 CPU 内存 → GPU
可以直接作为传输来源，减少中间搬运

因此：

DataLoader(..., pin_memory=True)

会让加载器将返回的张量放在锁页的 CPU 内存 中，为传到 GPU 做准备。它不会改变样本的读取单位，也不会改变 batch 的大小。

另外，锁页内存有利于异步传输，通常配合：

input_ids = input_ids.to(args.device, non_blocking=True)

当前代码的 .to(args.device) 没有设置 non_blocking=True，所以并没有显式启用这种异步搬运方式。


### 7. 进入训练循环


## 6.9 清理分布进程
1. 同步所有进程：阻塞以等待进程组中全部训练进程执行完毕
2. 销毁进程组中全部训练进程




