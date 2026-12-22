# 训练循环整体流程
train_epoch() (/E:/Workplace/Learn_project/minimind-contrib/trainer/train_full_sft.py:24) 的职责是：完成一个 epoch 内的全参数监督微调，包括读取批次、计算损失、反向传播、更新参数、记录日志和保存模型。

它的执行流程可以概括为：

取一个 batch → 搬到训练设备 → 设置学习率 → 前向计算损失
                                            ↓
                                         反向传播
                                            ↓
                         达到梯度累积步数？→ 更新参数、清空梯度
                                            ↓
                              按间隔记录日志、保存模型
                                            ↓
                                      处理下一个 batch

函数参数的含义：

| 参数 | 含义 |
|---|---|
| epoch | 当前 epoch 的索引，从 0 开始 |
| loader | 提供 (input_ids, labels) 的数据加载器 |
| iters | 当前 epoch 的完整 batch 数，包含续训时已经完成的部分 |
| start_step | 当前 epoch 已完成的 batch 数，默认 0 |
| wandb | 可选的实验记录对象；这个脚本实际使用的是 SwanLab |

此外，model、optimizer、scaler、args、autocast_ctx 和 lm_config 都来自主程序的全局变量。

1. 读取 batch，移动到训练设备（第 25～28 行）

for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    input_ids = input_ids.to(args.device)
    labels = labels.to(args.device)

两者通常都是 [batch_size, seq_length] 的张量：

- input_ids：完整对话的 token，作为模型输入。
- labels：需要模型学习预测的目标，其余位置用 -100 忽略。

这里的 SFT 标签由 SFTDataset.generate_labels() (/E:/Workplace/Learn_project/minimind-contrib/dataset/lm_dataset.py:91) 生成，主要保留 assistant 回答及结束标记。用户的问题参与上下文计算，但对应位置不直接计算预测损失。

续训时，外部的 SkipBatchSampler 已经跳过完成的批次；这里的 start_step 负责让计数继续接上，enumerate 本身不负责跳过数据。

2. 按训练进度调整学习率（第 29～31 行）

lr = get_lr(epoch * iters + step, args.epochs * iters,
            args.learning_rate, args.warmup_ratio)

先将当前 epoch 内的进度换算为整个训练的进度，再更新优化器各参数组的学习率。

get_lr() (/E:/Workplace/Learn_project/minimind-contrib/trainer/trainer_utils.py:57) 使用“可选的线性 warmup + 余弦衰减”，最终衰减到设定学习率的约 10%。这里的进度按 batch 数计算。

3. 前向传播，计算并缩放损失（第 33～36 行）

with autocast_ctx:
    res = model(input_ids, labels=labels)
    loss = res.loss + res.aux_loss
    loss = loss / args.accumulation_steps

autocast_ctx 在 CUDA 上启用配置好的混合精度，CPU 上则是空上下文。

损失包含两部分：

- res.loss：语言模型的交叉熵损失。
- res.aux_loss：MoE 的辅助负载均衡损失；普通非 MoE 模型返回 0。

模型内部 (/E:/Workplace/Learn_project/minimind-contrib/model/model_minimind.py:250) 会将预测与标签错开一位：

logits[..., :-1, :]  对齐  labels[..., 1:]

也就是“根据当前位置及之前的内容，预测下一个 token”。因此，数据集提供的 labels 不需要提前移位。

最后除以 accumulation_steps，是为了累积多个 batch 的梯度时，让梯度规模近似保持为这些 batch 的平均值。

4. 反向传播，按条件更新参数（第 38～47 行）

每个 batch 都执行：

scaler.scale(loss).backward()

梯度会累加到参数的 .grad 中。只有满足以下条件之一才更新参数：

step % args.accumulation_steps == 0 or step == iters

例如 accumulation_steps=4 时，通常连续做 4 次前向和反向，再更新一次。更新顺序是：

还原梯度缩放 → 裁剪梯度 → optimizer 更新 → 更新缩放系数 → 清空梯度

先 unscale_ 再裁剪，是为了按真实梯度的大小进行裁剪。scaler.step() 在启用梯度缩放且检测到溢出时，可能跳过本次参数更新。脚本只在 float16 配置下启用 GradScaler。

5. 定期记录日志（第 49～57 行）

达到 log_interval 或当前 epoch 最后一个 batch 时，记录总损失、语言模型损失、辅助损失、学习率和预计剩余时间。

两个细节：

- loss.item() * accumulation_steps 是还原当前 batch 的损失，不是整个日志区间的平均损失。
- 日志中的 epoch_time 实际表示当前 epoch 的预计剩余分钟数。

6. 定期保存模型，继续训练（第 59～72 行）

达到 save_interval 或最后一个 batch 时，主进程保存两份文件：

| 文件 | 内容与用途 |
|---|---|
| args.save_dir/...pth | 转成 FP16、放到 CPU 的模型权重，用于后续加载 |
| ../checkpoints/..._resume.pth | 模型、优化器、epoch、step、scaler 等，用于断点续训 |

保存前会拆掉 DDP 和 torch.compile 的包装，取得原始模型。随后恢复 model.train()，删除当前 batch 的临时变量，继续下一轮循环。这里的 model.eval() 只是保存前的模式切换，没有执行验证集评估。

需要留意一个边界：如果 epoch 最后一组不足 accumulation_steps 个 batch，代码仍按完整累积步数除损失，所以最后一次更新的梯度会偏小。整个函数没有返回值，训练结果直接体现在模型参数和保存文件中。


# 具体细节
## 1. 加载数据
- 跳过已经训练过的 step 从下一个开始
- 数据加载到显卡中

## 2. 调整学习率并更新优化器中的学习率
- 参考 00_Note\12_refer_lr.md
- 再更新优化器各参数组的学习率
  
## 3. 反向传播
- 参考：00_Note\14_full_sft_03.md

## 4. 训练数据log

## 5. 模型输出与 checkpoint 模型暂存
> 切换模型的运行模式：
> 
> 第 60 行：保存前切换到评估模式
> model.eval()
> 
> 第 69 行：保存后恢复训练模式
> model.train()
> 
> 两者主要影响那些在训练和评估时行为不同的模块。例如 Dropout：
> 
> | 模式 | Dropout 的行为 |
> |---|---|
> | model.train() | 随机将部分激活值置零，帮助减少过拟合 |
> | model.eval() | 关闭随机丢弃，让推理结果更稳定 |
> 
> 它们会递归切换模型及其子模块的 training 标志：
> 
> model.eval()   # 相当于 model.train(False)
> model.train()  # 默认 model.train(True)
> 
> 有两个细节需要区分：
> 
> - eval() 不会关闭梯度计算，也不会冻结参数。 关闭梯度记录需要用 torch.no_grad() 等机制。
> - train() 不会自动开始训练。 它只是设置模式，仍然需要前向传播、反向传播和优化器更新。
> 
> 不过，在这段保存代码中，第 60 行实际上不是必需的：两行之间只提取和保存 state_dict，没有执行前向计算，而 state_dict 本身也不保存训练/评估模式。
> 
> 这里可以理解为“保存前切到评估模式，保存后切回训练模式”的写法；如果切换过，后面的 model.train() 就保证下一批训练使用正确模式。
> 
> 两行一起删可以，单独删要区分：
> 
> | 删除方式 | 结果 |
> |---|---|
> | 两行都删 | 在当前流程中可以，保存权重不需要切换模式 |
> | 只删第 60 行 model.eval() | 可以，模型保持训练模式，后面的 model.train() 只是重复设置 |
> | 只删第 69 行 model.train() | 有问题，保存后模型会一直处于评估模式，影响后续训练 |
> 
> 最后一种情况不会让反向传播停止，但 Dropout 等模块会使用评估行为。
> 
> 而且分布式训练时，这段保存代码只在主进程执行，可能造成主进程处于评估模式，其他进程仍处于训练模式。所以不能只删第 69 行。

