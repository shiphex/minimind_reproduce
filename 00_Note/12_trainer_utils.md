# trainer_utils.py 是干嘛的？
这个 py 文件是用来放置训练模型各阶段都共用的函数的。

# trainer_utils.py 中各函数解析

## init_distributed_mode()
一个「按环境变量判断是否走 DDP」的启动引导函数，让同一份训练脚本既能 python train_xxx.py 单卡跑，也能 torchrun --nproc_per_node N
 train_xxx.py 多卡跑，无需改代码。
返回值：当前这个进程该用哪张卡

## setup_seed()
"任意固定种子"：给一个非 0、非 1 的确定值，保证同一份代码在任何机器上重跑都得到完全一致的初始化。  
使用 dist.get_rank() 而不是 local_rank 的原因： 
 如果用 42 + local_rank，2×8 场景下 node0/rank0 和 node1/rank8 都是种子 42 → 两台机器的 dropout mask、MoE router 采样、权重初值完全相同，跨节点出现隐式相关性（这正是 +rank 想消除的东西，多机时又回来了）。

为什么要在那么多地方设置 seed ？  
因为它们是彼此独立的全局状态机，不是同一个种子。Python、NumPy、PyTorch 各有自己的 RNG；PyTorch 内部 CPU 一份、每张 GPU 一份。给其中一个设种子对另一个毫无影响——只要有一条代码路径碰到了没设种子的那个库，它就从操作系统的熵池取值，那一处就随机了。

```python
def setup_seed(seed: int):
    random.seed(seed)                          # Python 标准库随机流的全局状态
    np.random.seed(seed)                       # NumPy legacy 全局随机流
    torch.manual_seed(seed)                    # PyTorch CPU generator（注意：内部还会调 cuda.manual_seed_all）
    torch.cuda.manual_seed(seed)               # 仅当前 GPU 的 generator
    torch.cuda.manual_seed_all(seed)           # 该进程可见的所有 GPU 的 generator
    torch.backends.cudnn.deterministic = True  # 强制 cudnn 选"确定性"算法，而非"最快"算法
    torch.backends.cudnn.benchmark = False     # 关掉 autotune：不让 cudnn 在首次运行时 benchmark 选算法
```

``` text
torch.manual_seed(42)
   └─ DataLoader 的 base_seed（未传 generator 时取默认 CPU generator）
        └─ 每个 worker 的 random.seed(base_seed + worker_id)   # PyTorch _worker_loop 自动做
             └─ SFTDataset 里的 random.random() 决定是否插 system prompt
random.seed(42)
   └─ 主进程里 dataset 若在 __init__ 阶段就抽过样，也钉住
torch.cuda.manual_seed_all(42)
   └─ dropout / MoE 路由噪声跨卡一致（同 rank 内）
```
所以"设这么多次"本质是在堵所有可能泄漏随机性的口子，属于典型的防御性写法。

随机种子配置路径：
```
  setup_seed(42+rank)
    ├─ random.seed ────► 主进程 py 流 ──┐(fork 时快照, worker 内被覆盖)
    ├─ np.random.seed ─► 主进程 np 流 ──┤
    ├─ torch.manual_seed ─► CPU generator ──┬─► ① 权重初始化 (miniMind 在 CPU 上构建)
    │                                        ├─► ② randperm 样本打乱
    │                                        └─► ③ base_seed = random_(int64)  ← 唯一通往数据侧的桥
    │                                                ├─► worker0: py/np/torch_cpu = f(base_seed+0)
    │                                                └─► worker1: py/np/torch_cpu = f(base_seed+1)
    │                                                        └─► SFTDataset 的 random.random()/choice()
    └─ torch.cuda.manual_seed_all ─► CUDA generator ──┬─► dropout mask (本项目为 0，等价于禁用)
                                                      └─► 推理 multinomial 采样
```

### cudnn.deterministic = True

 cuDNN 里有一部分算子的实现是非确定性的——典型是用了原子加（atomicAdd）来累加梯度的算法（比如某些 convolution backward-data 的算法）。同一个输
 入、同一个 kernel，跑两次得到的 bit 可能不同，因为多线程累加顺序不固定。

 deterministic=True 的作用是：把这类算法从候选池里剔除。如果某个算子在当前配置下没有确定性实现，PyTorch 会直接报错（RuntimeError: cudnn
 error: ... no deterministic algorithm）而不是悄悄给你不确定的结果——这种"宁可炸也不静默"的行为对复现实验很有价值。

 ### cudnn.benchmark = False

 benchmark = True 的行为是：cuDNN 在第一次遇到某个特定 shape/layout 时，把若干个候选算法都真机跑一遍计时，选最快的那个缓存起来（per-shape 缓
 存）。

 问题在于：这是运行时测量，本质是一次微型 benchmark。换一台机器、换一个驱动版本、换一个相邻进程的负载，测出来的"最快"就可能不一样 → 同一份代
 码两次运行选中了不同算法 → 浮点累加顺序不同 → loss 小数点后第 6 位开始漂移。

 benchmark = False 则是让 cuDNN 走固定的启发式规则选算法：不看计时、不做缓存，只按 shape 和硬件属性算一个确定的答案。

  ### 为什么必须两个都设

 只设 deterministic=True、不关 benchmark，是不够的：

 - deterministic=True 保证「每个候选算法自身是确定的」；
 - 但 benchmark=True 保证不了「每次挑中的是同一个候选算法」。

 结果就是：每次运行都用确定性的算法，但用的是不同的确定性算法 → 数值依然漂移。反过来只关 benchmark、不设 deterministic，则会稳定地选中同一个
 非确定性算法 → 依然漂移。所以复现配方里这两行是成对出现的。

 ## lm_checkpoint()
 ### 保存检查点处的模型权重
 DistributedDataParallel（简称 DDP）是 PyTorch 官方的单机或跨机的多卡数据并行训练封装器，定义在 torch.nn.parallel 中（对应
 trainer_utils.py:13 的 import）。

 它是 nn.Module 的子类，本质上是一个包装器（wrapper）：它把真正的模型包在自己的 self.module 里，因此可以通过 model.module 取出原始模型。

  DDP 一次训练迭代的流程：

 ```
                 ┌──────── rank0 / GPU0 ────────┐
   数据分片 ──►   │ 模型副本A  → forward → backward │ ─┐
                 └──────────────────────────────┘  │
                 ┌──────── rank1 / GPU1 ────────┐  ├─► all-reduce 梯度求平均
   数据分片 ──►   │ 模型副本B  → forward → backward │ ─┤   g = (1/N)Σgᵢ
                 └──────────────────────────────┘  │
                 ┌──────── rank2 / GPU2 ────────┐  │
   数据分片 ──►   │ 模型副本C  → forward → backward │ ─┘
                 └──────────────────────────────┘
                           ↓
                 各自 optimizer.step()  → 参数依旧完全一致
 ```

  _orig_mod 是 torch.compile() 包装器内部用来保存“原始模型”的属性名（取自 original module，即“原始模块”）。

torch.compile 的作用是：使 forward 在被调用时进入 Dynamo，将 Python 字节码跟踪（trace）为 FX Graph，再交给 Inductor 生成Triton kernel；它不改变模型参数和结构，只是替换前向路径的调用入口。

 因此 PyTorch 采用“外壳模式”：参数仍在原模型上，外壳只负责接管 __call__ 这一层。结构如下：

 ```
   model  ┌─────────────────────────────┐
     ───► │ OptimizedModule             │
          │  ├── _orig_mod ──► MiniMindForCausalLM   ← 真正的权重在这
          │  │                  ├── embed_tokens
          │  │                  ├── layers.0..7
          │  │                  └── ...
          │  └── dynamo_ctx    ──► 编译后的 forward 入口
          └─────────────────────────────┘
 ```

解读代码段：
 ``` python
 state_dict = raw_model.state_dict()
 state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
 ckp_tmp = ckp_path + '.tmp'
 torch.save(state_dict, ckp_tmp)
 os.replace(ckp_tmp, ckp_path)
 ```
流程图：
``` text
[GPU 显存 (VRAM)]  --(1) state_dict()-->  [GPU 显存中的权重引用]
                                                 │
                                    (2) .cpu() (走 PCIe 总线)
                                                 ▼
                                          [CPU 内存 (RAM)]
                                                 │
                                    (3) torch.save(..., .tmp) 与 .half()
                                                 ▼
                                       [硬盘 (SSD/NVMe) 临时文件]
                                                 │
                                    (4) os.replace() (修改文件系统元数据)
                                                 ▼
                                       [硬盘 (SSD/NVMe) 正式文件]
```
(1) state_dict() 只把模型里真正需要训练的权重矩阵（Tensor）和参数名提取出来，打包成一个纯粹的 Python 字典（{层名: 张量}），剥离掉所有代码逻辑。执行完这一步时，字典里的张量依然躺在 GPU 显存（VRAM）里。

(2) 跨总线搬运
- .cpu()（PCIe 总线搬运与设备解耦）：
	- 硬件路径：GPU 无法直接读写硬盘。数据必须通过主板上的 PCIe 总线，从 GPU 显存（VRAM）拷贝到 CPU 主内存（RAM）中。
	- 设备解耦：如果直接对 GPU 张量执行 torch.save()，PyTorch 会把“该张量位于 cuda:0”的设备标签一起写进文件。以后你在一台没有显卡的纯 CPU 电脑上加载这个模型时就会直接报错崩溃。.cpu() 抹除了 GPU 设备绑定，保证权重文件在任何机器上都能通用加载。

(3) 磁盘 I/O
- 硬件视角：数据从 CPU 内存（RAM）经由主板南桥/NVMe 控制器写入硬盘（SSD/机械硬盘）。在所有硬件层级里，硬盘写入是最慢的（耗时从几百毫秒到几十秒不等），也是最脆弱的环节。
- 为什么要写进 .tmp 临时文件？  
训练大模型通常要跑几小时甚至几天，中间随时可能遇到服务器断电、GPU 掉卡、租用的算力实例被抢占、或者磁盘空间突然写满。如果你直接往正式的 ckp_path 里写数据，写到一半程序崩了，硬盘上就会留下一份残缺的、彻底损坏的 .pth 文件，之前的存档也被覆盖毁掉了。
> （以下表述存在问题，需改正）
- .half()（数据瘦身，FP32 → FP16）：
训练时为了保证梯度更新的精度，模型权重通常以单精度浮点数（FP32，每个数字占 4 字节）保存在显存中。保存纯推理权重时，.half() 把它转成半精度（FP16，每个数字占 2 字节），文件体积和传输带宽直接减半。而且先在 GPU 上做 .half() 再传给 CPU，比传完再压缩快得多。

(4) 操作系统的“原子操作”
硬件与文件系统原理：硬盘上的文件由两部分组成——实际数据块（Data Blocks）和目录索引指针（Inode / 文件名映射）。当 torch.save 写完 .tmp 后，数据已经写入硬盘。
os.replace() 并不需要重新搬运这些数据，它只是在文件系统目录表里修改文件名指针，把 ckp_path 指向写好的数据块。

#### wandb 
云端实时“训练仪表盘”，方便在线查看训练状况（实时绘制 Loss（损失值）、Accuracy（准确率）、学习率等曲线），不一定需要。
- 离线模式（WANDB_MODE=offline）：在运行代码前加上这个环境变量，wandb 就不会要求你登录，而是把训练指标默默保存在你电脑本地的 wandb/ 文件夹里。等你以后想看了，再注册账号用 wandb sync 命令传上去。
- 彻底禁用（WANDB_MODE=disabled）：在学习 MiniMind 时，如果不开启 --use_wandb，代码会直接跳过它，只在你的黑框终端（Terminal）里打印出当前的 loss 数字。对于初期跑通代码来说，看终端数字其实已经够用了。
- 开源替代品（纯本地仪表盘）：如果你既想要漂亮的网页图表，又绝对不想连外网，业界常用的本地替代方案是 TensorBoard 或 SwanLab（国内开源，支持离线本地网页看板）。

#### 保存

 ### 加载模式
 这里先加载到 CPU，主要是为了控制显存占用，并让检查点适用于不同的 GPU 配置。续训文件还包含优化器状态，可能很大；直接加载到 GPU 会在模型和优化器恢复前额外占用显存。分布式训练时，各进程使用的 GPU 也可能不同。

 - 将检查点读到 CPU，得到字典 ckp_data
 - 读取保存时使用的 GPU 数量（world_size）；旧检查点没有这个字段时按 1 处理
 - 获取当前使用的 GPU 数量；未启用分布式训练时按 1 处理
 - 如果 GPU 数量变了，就按 旧 step × 旧 GPU 数 ÷ 当前 GPU 数 调整 step，并打印提示



 ## is_main_process()
是“当前进程是否为主进程”的判断函数：
 - not dist.is_initialized()：如果 init_process_group 还没调用（单卡、CPU、或不用 torchrun 直接 python train_xxx.py），就为 True → 这个进程本
   身就是“主进程”。
 - dist.get_rank() == 0：DDP 已经初始化时，只有全局 rank 0 的那一个进程为 True，其余 rank 为 False。

## Logger(content)
主进程输出函数


## resolve_dtype()
这段代码主要针对 CUDA 显卡做 bf16 原生支持检查，通常对应英伟达显卡；其他设备会直接返回传入的 dtype。
具体逻辑是：
1. 没有请求 bfloat16：直接返回。
2. CUDA 不可用，或目标设备不是 cuda：直接返回，不检查该设备是否支持 bf16。
3. 进入 CUDA 检查：
   - 原生支持 bf16：保留 "bfloat16"。
   - 不原生支持：回退为 "float16"，并打印日志。

因此，CPU、MPS 等设备在这里没有做 bf16 兼容性检测或回退。直接返回并不代表它们支持 16，只代表这个函数没有处理它们。  

另外，它也没有遍历所有显卡，torch.cuda.is_bf16_supported(...) 检查的是当前 CUDA 设备。


## init_model()
以 device="cuda:0"、独立显卡为例，这里实际会经历“磁盘 → 内存 → 显存 → 内存 → 显存”。原因是模型先在 CPU 上创建，而文件中的权重先被加载到了 GPU。

结合前后代码分四步看：

① 在内存中创建模型

model = MiniMindForCausalLM(lm_config)

此时模型参数默认在 CPU 内存里，已经分配了空间并完成初始化，还没有加载训练好的权重。

② 从磁盘读取权重，放到显存

weights = torch.load(weight_path, map_location=device)

数据流大致是：

磁盘中的 .pth 文件
    ↓ 读取、反序列化
CPU 内存中的张量存储
    ↓ CPU → GPU 传输（独立显卡通常经过 PCIe）
GPU 显存中的权重张量

map_location="cuda:0" 指定的是权重张量的最终存放位置，并不意味着绕过 CPU 内存直接从磁盘读入显存。PyTorch 文档

此时存在两份不同的数据：

| 数据 | 所在位置 | 内容 |
|---|---|---|
| model 的参数 | CPU 内存 | 初始化的参数 |
| weights 的张量 | GPU 显存 | 文件中加载的参数 |

weights 是“参数名 → 张量”的字典，还没有写入模型。

③ 把权重复制到模型已有的参数空间

model.load_state_dict(weights, strict=False)

默认行为是按参数名匹配，把源张量的数值复制进模型已有的参数，而模型参数保留原来的设备和数据类型。因此这里是：

weights：GPU 显存
    ↓ GPU → CPU 复制
model 参数：CPU 内存

加载权重不会顺带把 CPU 模型搬到 GPU。 如果文件权重是 FP16、模型参数是 FP32，复制时还会转换成 FP32。PyTorch 加载机制说明

strict=False 只是允许存在缺失或多余的参数名，不负责设备迁移。

④ 把加载完成的模型搬到显存

return model.to(device), tokenizer

这才把模型参数和缓冲区从 CPU 搬到 GPU，供后续训练使用。

所以，这份实现有一次多余的 GPU 往返。按它目前“先创建 CPU 模型、最后统一搬到 GPU”的结构，第 148 行改成：

weights = torch.load(weight_path, map_location="cpu")

流程就能简化为：

磁盘 → CPU 内存中的 weights
             ↓ 在 CPU 上复制进 model
         CPU 模型参数
             ↓ model.to(device)
         GPU 显存中的模型参数

## get_model_params()
计算模型权重大小

1. 总参数大小获取 model.parameters()
   parameters() 这个方法是从父类继承来的，相关的继承关系是：
``` text
torch.nn.Module       ← 定义了 parameters()
    ↑
PreTrainedModel       ← Transformers 提供的模型基类
    ↑
MiniMindForCausalLM   ← 本项目的模型
```
Python 会沿着继承关系查找方法，最终使用 nn.Module.parameters()
统计的是参数个数，不是占用的内存大小。同样数量的参数，使用 FP32 存储时每个元素通常占 4 字节，使用 FP16/BF16 时占 2 字节。

| 表达式 | 作用 |
|---|---|
| model.parameters() | 遍历模型的参数张量，比如权重矩阵、偏置 |
| p.requires_grad | 判断该参数是否开启梯度计算，冻结的参数通常为 False |
| p.numel() | 返回张量的元素数量，例如形状为 [768, 768] 的矩阵有 589824 个参数 |
| sum(...) | 累加所有开启梯度计算的参数的元素数量 |
| / 1e6 | 换算为百万，即 M |
| :.2f | 格式化为保留2位小数 |
| Logger(...) | 输出日志；分布式训练时只由主进程打印 |


2. 获取 MOE 专家权重的个数等信息
个数信息：
  - 路由专家数
  - 激活专家数
  - 共享专家数

权重大小信息：
  - 单个路由专家的权重
  - 共享专家的权重

3. 计算激活参数
4. logger 输出显示


## SkipBatchSampler(Sampler)
用于得到跳过了已经训练批次的批次样本