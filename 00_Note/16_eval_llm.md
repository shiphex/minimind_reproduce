if os.path.basename(os.path.normpath(args.load_from)) == 'model':

它在判断：args.load_from 指定的路径，最后一级名称是不是 model，以此选择模型加载方式。

从里往外拆开看：

1. args.load_from：命令行参数 --load_from 的值，默认是 'model'。
2. os.path.normpath(...)：规范化路径，例如把 ./model/ 整理成 model，避免末尾的 / 干扰后续判断。
3. os.path.basename(...)：取路径最后一级名称，例如 some/path/model 得到 model。
4. == 'model'：比较名称，得到 True 或 False。

例如：

| args.load_from | 规范化后取出的名称 | 判断结果 |
|---|---|---|
| model | model | True |
| ./model/ | model | True |
| ./checkpoints/model | model | True |
| ./checkpoints/minimind | minimind | False |

结合后面的代码：

- 为 True：用项目自己实现的 MiniMindForCausalLM 创建模型，再从 args.save_dir 中加载 .pth 权重。
- 为 False：调用 AutoModelForCausalLM.from_pretrained(args.load_from, ...)，按 Transformers 格式加载。

注意：这里仅根据路径名称选择加载方式，并没有检查目录是否存在，也没有检查里面的文件格式。 即使是 ./checkpoints/model，实际 .pth 权重仍从 args.save_dir 加载。

### 为什么用目录名 model 来判断？

这是作者约定的一个开关：--load_from model 表示“走项目自己的加载流程”。这里的 model 同时也是 tokenizer 所在的目录，所以这个参数兼任了两个用途，读起来确实不直观。

所以现在的顺序是：先选加载流程，再在这个流程里确定 .pth 文件。

如果改成让用户直接传入权重文件，例如：

--checkpoint out/full_sft_768.pth

就可以检查它的后缀。不过，.pth 只是文件扩展名，不能保证里面一定是当前 MiniMind 结构能用的权重，仍然需要提供匹配的模型配置。

因此，这行代码采用的是作者的命名约定，并不是必需的技术做法。更清楚的设计是显式提供 --load_format pth 或 --load_format transformers 来选择加载方式。


## 为什么 if torch.device(args.device).type == 'cuda': model = model.half() ？
保存的权重确实已经是 FP16，但加载进新模型后，模型参数通常会变回 FP32，所以这里还要调用 .half()。

关键在于：权重文件的精度和模型参数的精度，是两回事。

按这份代码的执行过程看：
``` python
① 训练结束，保存为 FP16

train_full_sft.py 第 82 行：

torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)

这会把用于保存的权重转成 FP16。

② 推理时，先创建新模型，参数默认是 FP32

model = MiniMindForCausalLM(MiniMindConfig(...))

③ 加载权重，把数值复制到模型已有的参数里

model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)

load_state_dict() 默认保留目标模型参数的 dtype。因此，文件里的 FP16 数值被复制进 FP32 参数，模型依然是 FP32。map_location 只控制设备位置，不控制精度。

④ 第 31 行再把模型转成 FP16，用于 GPU 推理

if torch.device(args.device).type == 'cuda':
    model = model.half()
```
这样能减少参数占用的显存，并通常有助于 GPU 推理速度。

这条加载路径可以概括为：
```
文件中的 FP16 权重
        ↓ 加载到新建的 FP32 模型
模型参数为 FP32
        ↓ model.half()
模型参数为 FP16
```
如果模型参数本来就已经是 FP16，再调用 .half() 也会保持 FP16，不会变成更低精度。


## streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

它创建了一个流式输出工具，让模型生成回答时，文字能陆续显示在终端里，不用等整段回答生成完再显示。

三个参数分别是：

- tokenizer：把模型生成的 token ID 解码成可读文字。
- skip_prompt=True：不打印输入给模型的提示词，只打印新生成的回答。
- skip_special_tokens=True：不显示开始、结束等特殊标记，例如 <|im_end|>。

这一行只是创建工具，还没有开始输出。 后面第 87 行把它传给生成函数，才真正使用：
``` python
generated_ids = model.generate(
    ...
    streamer=streamer,
    ...
)
```
此时，generate() 一边生成 token，streamer 一边解码并打印文字。注意，显示不一定是严格逐字的，TextStreamer 会根据解码和分词边界分批输出。

所以后面的：

response = tokenizer.decode(...)

是把完整回答保存到变量中，用于维护对话历史；你在终端看到的回答，已经由 streamer 在生成过程中打印出来了


## 把对话列表转换成模型训练时使用的聊天格式，并在末尾添加“轮到助手回答”的标记
``` python
inputs = tokenizer.apply_chat_template(
    conversation,
    tokenize=False,
    add_generation_prompt=True,
    open_thinking=bool(args.open_thinking)
)
```
模型实际接收的是 token 序列，不能直接使用 Python 的对话字典，因此要先整理格式。

1. conversation：要整理的对话

例如第 75 行加入用户问题后：
``` json
conversation = [
    {"role": "user", "content": "你好"}
]
```
apply_chat_template() 使用 tokenizer 配置里的聊天模板，把角色和内容拼成字符串。这个项目的模板定义在 tokenizer_config.json。

2. tokenize=False：先返回字符串

这一行只完成格式整理，不转换成 token ID。转换留给第 81 行：

inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

3. add_generation_prompt=True：添加助手回答的开头

在用户消息后面加上：

<|im_start|>assistant

这样模型继续生成时，就会接着助手这个角色回答。这里没有添加助手消息的结束标记，因为回答还没生成。

4. open_thinking=bool(args.open_thinking)：控制回答开头的思考标签

bool() 把命令行参数 0、1 转成 False、True。按照本项目的模板，最终字符串分别是：

当 --open_thinking 0 时：
``` text
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
<think>

</think>
```

模板提前放入了一个空的 <think>...</think>，引导模型直接生成回答。

当 --open_thinking 1 时：
``` text
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
<think>
```
模板只放入 <think> 开头，给支持这种格式的模型留下继续生成该部分内容的位置。实际效果取决于模型的训练情况。

因此，这行代码主要是在准备输入格式，真正生成回答是在后面的 model.generate()。


## 把生成的聊天字符串，转换成模型能处理的 token ID 张量，并放到指定设备上
inputs = tokenizer(
    inputs,
    return_tensors="pt",
    truncation=True
).to(args.device)

它把第 79 行生成的聊天字符串，转换成模型能处理的 token ID 张量，并放到指定设备上。

可以拆成三步理解。

① tokenizer(inputs)：把文本编码成数字

此时传入的 inputs 还是字符串，例如：

<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
...

tokenizer 按词表把它拆成 token，再转换成对应的 ID。一个 token 可能对应一个字、多个字或特殊标记，不能简单理解为“一字一个数字”。

返回结果主要包含：

{
    "input_ids": ...,       # 文本对应的 token ID
    "attention_mask": ...  # 标记哪些位置是有效输入
}

② return_tensors="pt"：把结果组织成 PyTorch 张量

假设编码后有 N 个 token：
``` python
inputs["input_ids"].shape
# torch.Size([1, N])

inputs["attention_mask"].shape
# torch.Size([1, N])
```
1 表示这一批只有一条输入，N 是它的 token 数量。这里没有进行 padding，attention_mask 通常全是 1。

truncation=True 表示：当输入超过 tokenizer 配置的长度限制时，允许截断。 这里没有显式传入 max_length，实际限制取决于 tokenizer 配置；它与控制输出长度的 max_new_tokens 是两回事。

③ .to(args.device)：把张量移到运行设备

注意，这行还覆盖了 inputs 变量：

执行前：inputs 是聊天字符串
执行后：inputs 是包含张量的 BatchEncoding 对象

所以后面才能通过 inputs["input_ids"]、inputs["attention_mask"] 取出张量，传给 model.generate()。


## 让模型根据输入，逐个生成后续 token，并返回“输入 + 新生成内容”的 token ID

generated_ids = model.generate(
    inputs=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
    max_new_tokens=args.max_new_tokens,
    do_sample=True,
    streamer=streamer,
    pad_token_id=tokenizer.pad_token_id,
    eos_token_id=tokenizer.eos_token_id,
    top_p=args.top_p,
    temperature=args.temperature,
    repetition_penalty=1
)

如果走的是前面 load_from=model 的分支，这里调用的是项目自己实现的 generate()。

1. 输入相关参数

inputs=inputs["input_ids"]

传入第 81 行得到的 token ID，形状是 [1, 输入长度]，包含聊天模板、历史对话和当前问题。模型根据这些内容预测下一个 token。

attention_mask=inputs["attention_mask"]

告诉模型哪些位置是有效输入、哪些位置是填充。通常 1 表示有效，0 表示填充。

2. 生成长度与结束条件

max_new_tokens=args.max_new_tokens

最多新增多少个 token，默认是 8192，不包含输入长度。这只是上限，不代表一定生成这么多，也不保证模型能有效处理这么长的内容。

eos_token_id=tokenizer.eos_token_id

指定结束标记的 ID。在本项目默认 tokenizer 中，对应 <|im_end|>。对于当前这条输入，生成到该标记就提前停止。

pad_token_id=tokenizer.pad_token_id

通常用于指定填充 token。不过，当前项目自己的 generate() 没有使用这个参数执行填充：它通过 **kwargs 接收后继续传给 forward()，没有实际参与生成逻辑。若走 Transformers 加载分支，则按对应实现处理。

3. 如何选择下一个 token

do_sample=True

启用随机采样：根据候选 token 的概率抽取一个，而不是始终选概率最高的那个。因此，同一个问题可能生成不同回答。

temperature=args.temperature  # 默认 0.85

调整采样概率的集中程度。代码中具体是：

logits = logits / temperature

- 小于 1：概率更集中，倾向选择高分 token。
- 等于 1：不调整原始分数。
- 大于 1：概率更平缓，低分 token 更容易被选中。

top_p=args.top_p  # 默认 0.95

先按概率从高到低排列 token，只保留累计概率达到约 95% 的最小候选集合，再从中采样。

例如候选概率是：

A：60%    B：30%    C：8%    D：2%

当 top_p=0.95 时，保留 A、B、C，排除 D。它表示累计概率阈值，不是保留词表中 95% 的 token。

repetition_penalty=1

控制对已经出现过的 token 的惩罚。这里设为 1，表示不施加重复惩罚，所以并不能阻止模型重复输出。

另外，这份自定义实现还有一个未显式传入的默认参数：

top_k=50

所以它实际会先保留分数最高的 50 个候选，再做 top_p 筛选，最后采样。

4. 输出显示与返回值

streamer=streamer

把新生成的 token 交给第 68 行创建的流式输出工具，边生成边打印回答。

最终的 generated_ids 仍然包含完整序列：

[原来的输入 token] + [新生成的回答 token]

因此第 91 行才需要切掉输入部分，再解码出回答：

generated_ids[0][len(inputs["input_ids"][0]):]

整个生成过程就是反复执行：预测下一个 token → 筛选并采样 → 拼接到序列末尾 → 继续预测，直到遇到结束标记或达到长度上限。


## 从生成结果中取出新增的回答 token，再转换成文字

response = tokenizer.decode(
    generated_ids[0][len(inputs["input_ids"][0]):],
    skip_special_tokens=True
)

从里往外拆开看：
```
① generated_ids[0]：取第一条生成结果

generate() 返回的是一个批次的结果，这里只有一条，所以用 [0] 取出来。它包含：

[输入的 token] + [新生成的 token]

② len(inputs["input_ids"][0])：计算原始输入长度

inputs["input_ids"][0] 是第一条输入的 token 序列，len(...) 得到其 token 数量。

这里计算的是全部输入的长度，包括聊天模板、历史对话和当前问题。

③ [输入长度:]：切掉输入，只保留新生成的内容

假设输入有 4 个 token：

generated_ids[0] = [11, 12, 13, 14, 21, 22, 23]
#                  └── 输入 ──┘  └─ 新生成 ─┘

那么切片相当于：

generated_ids[0][4:]
# 得到 [21, 22, 23]

上面的数字只是示意。

④ tokenizer.decode(...)：把 token ID 转回字符串

skip_special_tokens=True

表示解码时跳过 tokenizer 定义的特殊 token，例如 <|im_end|>，让 response 得到可读的回答文字。

这行代码也可以展开成：

full_sequence = generated_ids[0]
input_length = len(inputs["input_ids"][0])
answer_ids = full_sequence[input_length:]

response = tokenizer.decode(answer_ids, skip_special_tokens=True)
```
这里得到的是字符串，没有再次打印；前面的 streamer 已经负责显示回答，response 则用于下一行保存对话历史。