## PretrainDataset(Dataset)

`class PretrainDataset(Dataset)` 用于准备预训练数据：把一段普通文本转换成模型训练需要的 `input_ids` 和 `labels`。

它的整体工作流是：

```text
读取一条文本
    ↓
分词，并限制长度
    ↓
在首尾添加 BOS、EOS
    ↓
用 PAD 补齐到固定长度
    ↓
复制为 labels，把 PAD 位置设为 -100
    ↓
返回 input_ids、labels
```

我们按代码顺序看。

### 1. 初始化：加载数据，保存配置

```python
def __init__(self, data_path, tokenizer, max_length=512):
    super().__init__()
    self.tokenizer = tokenizer
    self.max_length = max_length
    self.samples = load_dataset(
        'json', data_files=data_path, split='train'
    )
```

输入数据通常是 JSONL，每行一条样本：

```jsonl
{"text": "今天天气很好。"}
{"text": "我正在学习大语言模型。"}
```

初始化时保存分词器、最大长度，并加载数据。此时还没有给每条文本分词，分词发生在取样本时。

### 2. `__len__()`：返回样本数量

```python
def __len__(self):
    return len(self.samples)
```

例如文件有 1000 条文本，`len(dataset)` 就是 1000。

### 3. `__getitem__()`：取出一条文本并分词

执行 `dataset[index]` 时，会调用：

```python
sample = self.samples[index]

tokens = self.tokenizer(
    str(sample['text']),
    add_special_tokens=False,
    max_length=self.max_length - 2,
    truncation=True
).input_ids
```

这一步完成“文本 → token ID 列表”。

三个参数分别表示：

- `add_special_tokens=False`：不让 `tokenizer` 自动添加特殊标记，下面手动添加。
- `max_length=self.max_length - 2`：给 BOS、EOS 各留一个位置。
- `truncation=True`：文本过长时截断。

### 4. 添加首尾标记，再补齐长度

```python
tokens = (
    [self.tokenizer.bos_token_id]
    + tokens
    + [self.tokenizer.eos_token_id]
)
```

接着：

```python
input_ids = tokens + [self.tokenizer.pad_token_id] * (
    self.max_length - len(tokens)
)
input_ids = torch.tensor(input_ids, dtype=torch.long)
```

假设 `max_length`=8，文本分成了 3 个 token，处理结果就是：

```text
[BOS, 文本1, 文本2, 文本3, EOS, PAD, PAD, PAD]
```

这样每条样本的长度都是 8，方便组成 batch。`torch.long` 是存储 token ID 所用的整数类型。

### 5. 创建标签，让模型忽略补齐位置

```python
labels = input_ids.clone()
labels[input_ids == self.tokenizer.pad_token_id] = -100
return input_ids, labels
```

`clone()` 复制一个独立张量，因此修改 `labels` 不会影响 `input_ids`。

最终：

```text
input_ids：[BOS, 文本1, 文本2, 文本3, EOS, PAD,  PAD,  PAD ]
labels：   [BOS, 文本1, 文本2, 文本3, EOS, -100, -100, -100]
```

`-100` 表示：这个位置不计算训练损失。PAD 只是为了凑长度，不是需要模型学习的文本。

至于“预测下一个 token”，是在模型内部 (/E:/Workplace/Learn_project/minimind/model/model_minimind.py:256)将输出和标签错开一位实现的：

```text
读取 BOS                  → 预测文本1
读取 BOS、文本1           → 预测文本2
读取 BOS、文本1、文本2    → 预测文本3
读取 BOS、文本1、文本2、文本3 → 预测 EOS
```

所以这个 Dataset 只负责准备数据，不需要自己把 `labels` 提前移动一位。

### `input_ids` 和 `labels`

`input_ids` 和 `labels` 的分工是：

- `input_ids`：模型读什么。
- `labels`：模型应该预测出什么，用来判断预测是否正确。

例如一条样本：

```text
input_ids：[BOS, 文本1, 文本2, 文本3, EOS, PAD,  PAD,  PAD ]
labels：   [BOS, 文本1, 文本2, 文本3, EOS, -100, -100, -100]
```

模型内部会将预测和标签错开一位，形成下面这些训练任务：

| 模型已经读到 | `labels` 提供的下一个目标 | 是否计算损失 |
| --- | --- | --- |
| BOS | 文本1 | 是 |
| BOS、文本1 | 文本2 | 是 |
| BOS、文本1、文本2 | 文本3 | 是 |
| BOS、文本1、文本2、文本3 | EOS | 是 |
| ……EOS | `-100` | 否 |
| ……EOS、PAD | `-100` | 否 |

例如，目标是“文本2”，模型却给“文本3”很高的概率，就会产生较大的损失，训练通过这个损失调整模型参数。没有目标标签，就无法计算这项预测损失。

至于为什么还保留 PAD 对应的标签位置，是为了让每条样本都能组成形状一致的张量。把这些位置写成 `-100`，相当于告诉损失函数：

这个位置只是补齐占位，跳过评分。

所以 `labels` 同时表达了两件事：正确答案是什么，以及哪些位置需要评分。

---
SFTDataset 第 68～69 行用于准备识别 assistant 回答边界的 token ID 序列：

self.bos_id = tokenizer(
    f'{tokenizer.bos_token}assistant\n',
    add_special_tokens=False
).input_ids

self.eos_id = tokenizer(
    f'{tokenizer.eos_token}\n',
    add_special_tokens=False
).input_ids

当前项目中，bos_token 是 "<|im_start|>"，eos_token 是 "<|im_end|>"。因此，这两行分别编码：

<|im_start|>assistant\n
<|im_end|>\n

它们本身不向对话添加内容，而是准备两个匹配标记。后面的 generate_labels() 通过它们找到 assistant 回答的范围，确定哪些 token 需要参与训练损失计算。

为什么 <|im_start|> 和 assistant 之间没有 "role":？

原始 JSON 只是存储格式：

{"role": "assistant", "content": "你好！"}

apply_chat_template() 会读取字段值，按聊天模板生成字符串，例如：

"<|im_start|>assistant\n你好！<|im_end|>\n"

JSON 的键名、冒号、大括号和引号不会自动进入这个字符串。处理顺序是：

JSON 消息 → 聊天模板生成字符串 → tokenizer 转成 ID 列表

为什么 PretrainDataset 用 bos_token_id，这里用 bos_token？

- bos_token 是字符串，可以与 "assistant\n" 拼接。
- bos_token_id 是单个整数，可以直接加入 token ID 列表。

预训练只需在正文 ID 序列前添加一个 BOS：

tokens = [tokenizer.bos_token_id] + tokens

SFT 则需要区分消息角色：

<|im_start|>user\n
<|im_start|>assistant\n

单独匹配 BOS 无法区分两者，因此需要编码整个 "<|im_start|>assistant\n"。这里的 self.bos_id 实际是一个 ID 列表，不是单个 ID。

.input_ids 的作用是什么？

result = tokenizer(text, add_special_tokens=False)
ids = result.input_ids

tokenizer(...) 执行分词并转换为 token ID；.input_ids 只是从返回结果中取出 ID 列表，本身不执行转换。add_special_tokens=False 表示不额外自动添加特殊 token，因为字符串中已经包含所需标记。


---
## SFTDataset()

`class SFTDataset(Dataset)` 用于准备 SFT（监督微调）的对话训练数据。

它把一条结构化对话转换成两个张量：

```python
input_ids  # 完整对话的 token ID，供模型阅读
labels     # 需要模型学习的目标；不计算损失的位置填 -100
```

核心原则是：模型读取完整对话，学习生成 `assistant` 的回答。 用户的问题参与上下文理解，但不作为要求模型生成的训练目标。

下面按工作流拆开看。

### 1. `__init__()`：加载数据，准备识别回答边界

对应 第 62 行 (/E:/Workplace/Learn_project/minimind/dataset/lm_dataset.py:62)：

```python
def __init__(self, jsonl_path, tokenizer, max_length=1024):
    super().__init__()
    self.tokenizer = tokenizer
    self.max_length = max_length
```

这里保存 `tokenizer` 和每条样本的最大 token 数。

接着：

```python
features = Features({
    'conversations': [{
        'role': Value('string'),
        'content': Value('string'),
        'reasoning_content': Value('string'),
        'tools': Value('string'),
        'tool_calls': Value('string')
    }]
})
self.samples = load_dataset(
    'json',
    data_files=jsonl_path,
    split='train',
    features=features
)
```

`features` 为读取的数据指定结构和字段类型。一条普通对话可以理解为：

```json
{
  "conversations": [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！"}
  ]
}
```

其中 `reasoning_content` 用于思考内容，`tools` 和 `tool_calls` 用于工具调用。`split='train'` 是取加载结果中的训练分区，不会自动划出验证集。

最后两行准备回答边界：

```python
self.bos_id = tokenizer(
    f'{tokenizer.bos_token}assistant\n',
    add_special_tokens=False
).input_ids

self.eos_id = tokenizer(
    f'{tokenizer.eos_token}\n',
    add_special_tokens=False
).input_ids
```

根据当前 `tokenizer` 配置，它们编码的是：

```text
bos_id ← "<|im_start|>assistant\n"
eos_id ← "<|im_end|>\n"
```

注意：这里的 `bos_id`、`eos_id` 都是 token ID 列表，不是单个 ID。 名字虽然叫 `bos_id`，实际表示的是一整段“`assistant` 消息开头”，后面用它定位回答。

---

### 2. `__len__()`：告诉 DataLoader 有多少条样本

```python
def __len__(self):
    return len(self.samples)
```

因此：

```python
len(dataset)
```

得到的是对话样本数，不是 token 数。

---

### 3. `__getitem__()`：每取一条样本，就执行整条处理流水线

对应 第 109 行 (/E:/Workplace/Learn_project/minimind/dataset/lm_dataset.py:109)。这是理解整个类的入口：

```python
sample = self.samples[index]
conversations = pre_processing_chat(sample['conversations'])
prompt = self.create_chat_prompt(conversations)
prompt = post_processing_chat(prompt)
input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
input_ids += [self.tokenizer.pad_token_id] * (
    self.max_length - len(input_ids)
)
labels = self.generate_labels(input_ids)
return (
    torch.tensor(input_ids, dtype=torch.long),
    torch.tensor(labels, dtype=torch.long)
)
```

数据依次经历：

```text
一条 conversations
    ↓
对话预处理：可能添加 system 消息
    ↓
套用聊天模板，形成完整字符串
    ↓
后处理：可能删除空思考标签
    ↓
分词 → 截断 → 补齐长度
    ↓
生成 labels，只保留 assistant 回答的监督目标
    ↓
返回两个 LongTensor
```

下面展开其中的步骤。

### 4. 预处理与 `create_chat_prompt()`：把消息列表变成模型能读的对话格式

先执行：

```python
conversations = pre_processing_chat(sample['conversations'])
```

这个辅助函数位于文件开头：

- 如果任意消息带有非空 `tools`，直接保留对话。
- 否则，如果第一条不是 `system`，有 20% 概率在开头添加一条随机 `system` 提示词。
- 已有 `system` 消息时，不额外添加。

然后进入 第 74 行的 `create_chat_prompt()` (/E:/Workplace/Learn_project/minimind/dataset/lm_dataset.py:74)：

```python
for message in conversations:
    message = dict(message)
```

先复制消息字典，避免接下来的字段转换直接修改原字典。

接着处理工具相关字段：

```python
if message.get("role") == "system" and message.get("tools"):
    tools = json.loads(message["tools"]) \
        if isinstance(message["tools"], str) else message["tools"]

if message.get("tool_calls") and isinstance(message["tool_calls"], str):
    message["tool_calls"] = json.loads(message["tool_calls"])
```

因为数据结构把这些字段定义为字符串，所以其中可能保存的是“JSON 文本”。这里将其还原为列表、字典等 Python 对象，供聊天模板使用。

最后：

```python
return self.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
    tools=tools
)
```

这正好接上你前面问的 `tokenizer_config.json`：这里使用的是其中的 `chat_template`。

两个参数的含义：

| 参数 | 这里的作用 |
| --- | --- |
| `tokenize=False` | 先返回格式化后的字符串，暂时不转 token ID |
| `add_generation_prompt=False` | 不在结尾追加一个等待续写的 `assistant` 开头，因为训练样本已包含回答 |

以普通对话为例，格式化结果大致为：

```text
<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
<think>

</think>

你好！<|im_end|>
```

再执行：

```python
prompt = post_processing_chat(prompt)
```

默认有 80% 概率删除空的思考块：

```text
<think>\n\n</think>\n\n
```

它只针对这个空块，不会把有内容的思考过程一起删除。因此，同一条原始数据被多次读取时，最终格式可能有所不同。

#### 详细解读
return self.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
    tools=tools
)

一、messages：需要格式化的消息列表

例如：

messages = [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！"}
]

apply_chat_template() 使用当前 tokenizer 配置中的 chat_template，读取消息的角色、正文等字段，按照模型约定的格式拼接文本。

JSON 的键名、冒号、大括号等存储语法不会自动进入最终文本。

二、tokenize=False：返回字符串，暂时不转成 token ID

当前项目中，上面的普通对话经过模板处理后，返回的字符串展开为：

<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
<think>

</think>

你好！<|im_end|>

使用 repr() 查看时：

'<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n你好！<|im_end|>\n'

这里的空思考块由当前聊天模板添加。

返回值是一整个 str，不是消息列表，也不是 token ID 列表。后续处理顺序为：

prompt = self.create_chat_prompt(conversations)
prompt = post_processing_chat(prompt)  # 可能删除空思考块
input_ids = self.tokenizer(prompt).input_ids[:self.max_length]

即：

消息列表 → 模板生成字符串 → 文本后处理 → 分词得到 token ID

三、add_generation_prompt=False：不在结尾额外追加 assistant 回答前缀

语言模型根据已有文本继续预测下一个 token。推理时，为了让模型开始回答，可以提前准备这样的输入：

<|im_start|>user
你好<|im_end|>
<|im_start|>assistant

末尾的：

"<|im_start|>assistant\n"

就是回答前缀，相当于写好：

用户：你好
助手：

模型接着生成回答正文。

对于支持该参数的聊天模板：

- add_generation_prompt=True：在已有消息后追加回答前缀。
- add_generation_prompt=False：不额外追加前缀，但仍保留消息列表中已有的 assistant 消息。

下面省略思考标签，对比训练与推理：

SFT 训练：样本已经包含标准回答

<|im_start|>user
你好<|im_end|>
<|im_start|>assistant
你好！<|im_end|>

推理：输入中还没有回答，需要模型续写

<|im_start|>user
你好<|im_end|>
<|im_start|>assistant

因此，当前 SFT 代码使用 False：训练样本已有完整回答，不需要在末尾再开启一条没有标准答案的 assistant 消息。

apply_chat_template() 只负责准备文本或 token ID。真正生成回答，需要后续调用 model.generate()。

具体追加哪些前缀，由聊天模板决定。当前 MiniMind 模板在设置 add_generation_prompt=True 时：

默认追加
"<|im_start|>assistant\n<think>\n\n</think>\n\n"

同时设置 open_thinking=True 时追加
"<|im_start|>assistant\n<think>\n"

后一种会打开思考块，让模型从思考内容开始续写。

四、tools=tools：把工具定义交给模板，写入模型上下文

tools 描述当前有哪些工具、工具的用途以及参数要求。当前模板会在工具列表非空时，把这些定义组织成工具说明，写入最终字符串。

需要区分：

| 内容 | 含义 |
|---|---|
| tools | 有哪些工具可以使用 |
| tool_calls | assistant 实际请求调用什么工具、传入什么参数 |

这一步只生成工具说明文本，不执行工具。

训练时提供工具定义，是为了让模型学习“根据给定说明使用工具”。例如：

system：提供 get_weather(city) 工具，说明名称、用途和参数。
user：北京天气怎么样？
assistant：请求调用 get_weather，参数为 {"city": "北京"}。
tool：返回天气结果。
assistant：根据结果回答用户。

模型学习选择工具、提取参数、生成调用格式，以及根据工具结果回答。

在当前 SFT 标签逻辑中，system 中的工具定义作为上下文，不直接作为生成目标计算损失；assistant 中的工具调用和回答属于需要学习的目标。

推理时，可用工具仍由 agent/harness 提供：

| 职责 | 负责方 |
|---|---|
| 提供当前工具定义 | agent/harness |
| 生成工具调用请求 | 模型 |
| 执行工具并返回结果 | agent/harness |
| 根据结果继续回答 | 模型 |

训练会让模型学到工具使用行为，也可能记住某些工具名称，但不会把工具的执行代码、网络连接或访问权限装进模型权重。训练希望模型能根据推理时提供的新工具说明进行调用，实际效果取决于训练数据和模型能力。


### 5. 分词、截断、补齐：得到固定长度的 `input_ids`

```python
input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
```

先对整个字符串分词，再保留前 `max_length` 个 token。这里截断的是 token 数量，不是字符数量。

接着：

```python
input_ids += [self.tokenizer.pad_token_id] * (
    self.max_length - len(input_ids)
)
```

不足长度时，在右侧补 PAD。

例如把每个方块理解为一个 token：

```text
原序列： [对话 token ................]
补齐后： [对话 token ................][PAD][PAD][PAD]
```

固定长度便于 DataLoader 将多条样本堆叠成同一个 batch。

### 6. `generate_labels()`：只让 `assistant` 回答参与损失计算

这是整个类最关键的部分，对应 第 91 行 (/E:/Workplace/Learn_project/minimind/dataset/lm_dataset.py:91)。

先将所有位置设为忽略：

```python
labels = [-100] * len(input_ids)
```

然后扫描序列：

```python
if input_ids[i:i + len(self.bos_id)] == self.bos_id:
```

它比较的是一段 token 序列，判断当前位置是否为：

```text
<|im_start|>assistant\n
```

找到后，回答从这个标记之后开始：

```python
start = i + len(self.bos_id)
```

再向后查找：

```text
<|im_end|>\n
```

找到结尾后：

```python
for j in range(start, min(end + len(self.eos_id), self.max_length)):
    labels[j] = input_ids[j]
```

也就是把 **回答内容和结束标记（包括后面的换行）** 对应的真实 token ID 复制到 `labels`，其余位置继续保留 `-100`。

以删除空思考块后的对话为例：

| 对话部分 | `input_ids` | `labels` |
| --- | --- | --- |
| user 开头、问题及结束标记 | 真实 token ID | `-100` |
| `<\|im_start\|>assistant\n` | 真实 token ID | `-100` |
| 你好！ | 真实 token ID | 相同的真实 token ID |
| `<\|im_end\|>\n` | 真实 token ID | 相同的真实 token ID |
| 补齐的 PAD | PAD ID | 正常闭合的对话中为 `-100` |

`while` 会继续往后扫描，所以多轮对话中每一轮 `assistant` 回答都会被标记。如果保留了思考内容或工具调用内容，它们处于 `assistant` 消息内部，也会参与监督。

我用当前 `tokenizer` 跑了“用户：你好；助手：你好！”这个例子，得到的监督文本确实是：

```text
"你好！<|im_end|>\n"
```
#### 详解
generate_labels() 用于制作 SFT 的训练标签：在完整对话中找出 assistant 的回答，只让这些内容参与损失计算。

它不能只像第 57 行那样替换 PAD，因为两种训练要学习的范围不同。

1. PretrainDataset：学习整段正文

第 57 行：

labels = input_ids.clone()
labels[input_ids == self.tokenizer.pad_token_id] = -100

预训练没有区分用户和助手，正文中的所有 token 都是学习目标，因此只需忽略 PAD：

input_ids：[BOS][正文…………][EOS][PAD]
labels：   [BOS][正文…………][EOS][-100]

2. SFTDataset：读取完整对话，只学习助手回答

SFT 输入中包含用户问题和助手回答：

input_ids：[用户消息…………][助手开头][助手回答…………][结束标记][PAD]
labels：   [-100……………][-100…][助手回答…………][结束标记][-100]

如果只替换 PAD，用户问题也会参与损失计算，模型就同时被训练去生成用户消息。这与当前代码“只监督 assistant 回答”的目标不同。

所以它需要先识别回答边界，再制作标签。

3. generate_labels() 的具体工作流

先把全部位置设为忽略：

labels = [-100] * len(input_ids)

然后从左到右扫描，寻找之前准备的 assistant 开头：

if input_ids[i:i + len(self.bos_id)] == self.bos_id:

匹配的文本是：

"<|im_start|>assistant\n"

找到后，将回答起点设在这个开头之后：

start = i + len(self.bos_id)

接着向后寻找回答结束序列：

"<|im_end|>\n"

最后，将回答内容及结束序列对应的 ID 复制到 labels：

for j in range(start, min(end + len(self.eos_id), self.max_length)):
    labels[j] = input_ids[j]

其余位置继续保留 -100。循环随后继续扫描，处理下一轮 assistant 回答。

例如：

user：你好
assistant：你好！
user：你是谁？
assistant：我是 AI 助手。

这个函数会保留两段监督目标：

"你好！<|im_end|>\n"
"我是 AI 助手。<|im_end|>\n"

两条用户消息及各个 assistant 开头都被屏蔽。如果 assistant 回答中包含思考内容或工具调用，它们也会被保留为监督目标。

因此，第 57 行只需要识别“哪些是 PAD”；generate_labels() 则需要识别“哪些属于 assistant 回答”，判断更复杂，所以要扫描消息边界。

#### 不把[结束标记]也去掉吗？

不去掉，结束标记也需要作为学习目标，教模型什么时候停止回答。

这段代码：

for j in range(start, min(end + len(self.eos_id), self.max_length)):
    labels[j] = input_ids[j]

其中 end 指向结束标记的起点。上界使用：

end + len(self.eos_id)

就是为了把结束标记也包含进去。当前 self.eos_id 对应：

"<|im_end|>\n"

因此保留范围是：

[assistant 开头][回答正文][结束标记及换行]
     忽略          学习          学习

例如模型需要学习：

……你好 → 预测“！”
……你好！ → 预测 <|im_end|>

如果把结束标记也屏蔽掉，这部分损失就无法教模型在回答结束时生成 EOS。

同时要区分：设为 -100 只是不计算该位置的标签损失，并不会从 input_ids 中删除对应内容。

SFTDataset.generate_labels() 用于生成 SFT 标签：先将所有位置设为 -100，再找到每段 assistant 回答，将回答正文和结束序列对应的 token ID 复制到 labels。

for j in range(start, min(end + len(self.eos_id), self.max_length)):
    labels[j] = input_ids[j]

其中：

- start：assistant 开头之后的位置。
- end：完整结束序列的起始位置；未找到时会走到输入末尾。
- end + len(self.eos_id)：让复制范围包含结束序列。

EOS 也参与监督，用于教模型什么时候停止回答。

需要区分：

tokenizer.eos_token_id  # 单个整数 ID

self.eos_id             # EOS 和换行编码得到的 ID 列表

每个 token 对应一个整数 ID，按 token 数截断不会拆开单个 token。当前结束序列包含 EOS 和换行，因此可能出现“EOS 保留，换行被截掉”的情况。

这种情况下，完整结束序列匹配失败，扫描会继续到输入末尾，labels 仍会保留已有的 EOS。换行是在生成 labels 之前被截断的，并非复制遗漏。对于当前训练目标，这通常不构成 bug。

使用 len(self.eos_id) 是为了与整个结束序列保持一致。如果希望只匹配 EOS，可以将定义改为：

self.eos_id = [tokenizer.eos_token_id]

后续仍使用 len(self.eos_id)，此时长度就是 1。


### 7. 返回训练脚本后，怎样用于“预测下一个 token”？

Dataset 返回的两个张量形状都是：

```text
[max_length]
```

DataLoader 把它们组成 batch 后变成：

```text
[batch_size, max_length]
```

训练脚本 (/E:/Workplace/Learn_project/minimind/trainer/train_full_sft.py:36) 将它们交给模型：

```python
res = model(input_ids, labels=labels)
```

随后，模型内部 (/E:/Workplace/Learn_project/minimind/model/model_minimind.py:256) 才执行错位：

```python
x = logits[..., :-1, :]
y = labels[..., 1:]

loss = F.cross_entropy(
    x.reshape(-1, x.size(-1)),
    y.reshape(-1),
    ignore_index=-100
)
```

因此，Dataset 中 `input_ids` 和 `labels` 的位置是对齐的，不需要提前移动一位。 模型计算损失时，才让当前位置的输出预测下一个位置的标签。

例如：

```text
已读上下文                          预测目标
...assistant\n                 → 回答的第一个 token
...assistant\n + 回答第一个 token → 回答的第二个 token
...完整回答                     → <|im_end|>
```

`ignore_index=-100` 让被屏蔽的目标位置不参与交叉熵损失。用户消息依然保留在输入里，模型需要借助它来生成回答。

最后，阅读这段实现时要留意一个边界：它是通过匹配 token 标记识别回答，并没有单独按 PAD ID 屏蔽 `labels`。 正常闭合的对话在回答结束后停止复制，所以 PAD 被忽略；如果原始 `assistant` 消息缺少结束标记，扫描可能延伸到补齐区。另外，如果截断后完全没有保留下 `assistant` 回答，`labels` 就可能全部为 `-100`。


### 数据格式
conversations 的值是一个列表，其中每个元素都是具有指定字段的字典。

可以把它理解为一份“数据结构说明书”：

Features({
    'conversations': [{     # conversations 是列表，每个元素的结构如下
        'role': Value('string'),
        'content': Value('string'),
        'reasoning_content': Value('string'),
        'tools': Value('string'),
        'tool_calls': Value('string')
    }]
})

各层的对应关系是：

| 定义 | 表达的含义 |
|---|---|
| 'conversations' | 一条样本中的对话字段 |
| [...] | 这个字段存放一个消息列表 |
| {...} | 列表中的每条消息是字典 |
| 'role': Value('string') | 消息的 role 字段是字符串 |
| 'content': Value('string') | 消息的 content 字段是字符串 |

定义里只写一个字典，是因为它描述所有消息共同遵循的结构，不代表列表只能有一条消息。

实际数据可以有多条：

{
  "conversations": [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好！"},
    {"role": "user", "content": "你是谁？"},
    {"role": "assistant", "content": "我是一个 AI 助手。"}
  ]
}

这里还有一个术语区别：

- 一个 {"role": ..., "content": ...} 是一条消息。
- 多条消息组成的 conversations 是一段对话。
- 包含这个 conversations 的外层字典，是 Dataset 中的一条样本。

另外，Value('string') 只规定字段的数据类型。它不会规定 role 只能是 "user" 或 "assistant"，也不会检查消息是否按照“用户、助手、用户、助手”的顺序排列。

{"role": "user", "content": "你好"} 按上述 features 加载后，会补成类似：

{
    "role": "user",
    "content": "你好",
    "reasoning_content": None,
    "tools": None,
    "tool_calls": None
}

缺省字段补的是 None，不是空字符串，也不是自动生成内容。

对于当前 SFTDataset：

| 字段 | 普通文本对话中是否可以省略 |
|---|---|
| role | 应提供，用来区分 user、assistant、system 等角色 |
| content | 普通文本消息应提供，表示消息正文 |
| reasoning_content | 可以省略，没有单独的思考内容 |
| tools | 可以省略，没有工具定义 |
| tool_calls | 可以省略，没有工具调用 |

所以，Features 规定了数据结构和类型，但没有完整规定哪些字段在业务上必填。 即使加载器允许某个字段缺失，后面的聊天模板、标签生成逻辑也可能依赖它；尤其缺少 role，就无法正确识别需要训练的 assistant 回答。

### 为什么需要 pre_processing_chat 随机加 20% 的系统提示词？

目的是让模型适应“有 system 提示词”和“没有 system 提示词”两种对话形式。 从代码设计看，这是一种训练数据增强，并不是 SFT 必须执行的步骤。

例如，原始样本是：

user：你好
assistant：你好！有什么可以帮你？

预处理后，它可能保持原样，也可能变成：

system：你是一个专业的 AI 助手，请提供有价值的回答。
user：你好
assistant：你好！有什么可以帮你？

这样做主要有两个作用：

- 适应不同输入形式：实际使用时，用户可能设置 system 提示词，也可能直接提问，训练时覆盖两种情况。
- 增加提示词表达的变化：代码从多个中英文 system 提示词中随机选择，减少模型对某一种固定措辞的依赖。

这里有三个细节：

1. 20% 是每次读取符合条件的样本时，添加 system 的概率，不是提前固定选出训练集的 20%。同一条样本在不同 epoch 中可能得到不同处理。
2. 已有 system 的样本不会再添加；包含非空 tools 字段的对话也会直接保留。
3. system 内容作为上下文输入，不直接作为生成目标计算损失；模型仍然学习 assistant 的回答。

不过，这些随机提示词都比较通用，回答也没有随之修改。因此，它主要帮助模型适应 system 消息的存在和不同措辞，不能单靠这一步就学会遵循任意复杂的 system 指令。

至于为什么恰好是 20%，代码中没有给出实验依据。它是一个可调整的比例：以保留原始对话为主，混入少量带 system 的形式。
