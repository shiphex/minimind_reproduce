代码和硬件层面，可以沿着这条链看：**启动 Python 进程 → 每个进程选择 GPU → 向 GPU 提交计算 → 各 GPU 同步梯度。**

**1. `torchrun` 通过操作系统创建多个 Python 进程**

比如：

```bash
torchrun --nproc_per_node 2 train_full_sft.py
```

它的核心启动行为可以用下面的 Python 代码简化表示：

```python
import os
import sys
import subprocess

processes = []

for rank in range(2):
    env = os.environ.copy()
    env.update({
        "LOCAL_RANK": str(rank),
        "RANK": str(rank),          # 这里以单机为例
        "WORLD_SIZE": "2",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29500",
    })

    process = subprocess.Popen(
        [sys.executable, "train_full_sft.py"],
        env=env,
    )
    processes.append(process)

for process in processes:
    process.wait()
```

`Popen()` 请求操作系统启动一个新的 Python 解释器，执行指定脚本。真实的 `torchrun` 还负责进程监控、故障处理等；其脚本启动路径确实使用了 `subprocess.Popen`。[启动源码](https://github.com/pytorch/pytorch/blob/main/torch/distributed/elastic/multiprocessing/subprocess_handler/subprocess_handler.py)

两个进程各自拥有独立的 Python 变量、环境变量和内存空间，因此读取同一个名字：

```python
os.environ["LOCAL_RANK"]
```

得到的值可以分别是 `"0"` 和 `"1"`。每个进程执行脚本时，`__name__` 也都是 `"__main__"`，所以都会进入训练入口。

**2. Python 进程由 CPU 执行，通过 CUDA 使用对应的 GPU**

操作系统调度 CPU 核心执行这些进程。进程运行到：

```python
torch.cuda.set_device(local_rank)
```

就将当前线程的 CUDA 当前设备设为对应 GPU。随后，项目通过：

```python
model.to(f"cuda:{local_rank}")
```

把模型参数放到相应 GPU 的显存中。CUDA 通过上下文等状态管理设备资源。[CUDA 多 GPU 编程说明](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html)

硬件上的关系大致是：

```text
CPU 执行 Python 进程 0             CPU 执行 Python 进程 1
  模型对象、训练循环                 模型对象、训练循环
          │ CUDA                          │ CUDA
          ▼                               ▼
        GPU 0                           GPU 1
  显存：模型参数、数据、梯度       显存：模型参数、数据、梯度
  计算单元：执行张量运算           计算单元：执行张量运算
```

在这里的 DDP 模式下，每张卡保存一份完整模型，分别处理分配给自己的数据。

**3. 执行 PyTorch 运算时，底层向 GPU 提交计算任务**

例如：

```python
output = model(input_ids)
loss.backward()
```

Python 和 PyTorch 在 CPU 端组织计算，再通过 CUDA 库或 CUDA kernel，把矩阵乘法、激活、求梯度等任务提交给 GPU。

GPU 会把这些任务分配给大量 GPU 线程并行执行。两张 GPU 有各自的计算资源，因此可以同时处理各自的数据；CPU 与 GPU 的执行也可以异步重叠。[CUDA 执行模型](https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/01-introduction/programming-model.html)

**4. DDP 通过通信把两份训练结果协调起来**

两张卡处理的数据不同，算出的梯度通常也不同。DDP 在反向传播期间，通过 NCCL 对梯度进行归约。以两个进程、默认梯度平均为例：

```text
GPU 0 算出梯度 g0 ──┐
                    ├── 得到平均梯度 (g0 + g1) / 2
GPU 1 算出梯度 g1 ──┘
```

每个进程随后执行自己的 `optimizer.step()`。由于模型初始状态一致、使用同步后的梯度更新，它们的模型参数保持一致。[DDP 原理](https://docs.pytorch.org/docs/stable/notes/ddp.html)

梯度数据实际沿机器具备的互连传输，例如同机的 NVLink、PCIe，或者跨机器的网络；具体路径由硬件拓扑和通信后端决定。[NCCL 说明](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/nccl.html)