## 2026-04-16 模型缓存链路校验与模块化测试落地

- 完成时间：2026-04-16
- 完成内容：
  - 校验了 `self.model(...)` 的第二个返回值作为新 `past_key_values` 向上回传的可行性，确认该数据流语义正确。
  - 在 `test/` 目录下建立了首批 4 个独立测试脚本：
    - `test/test_model_cache_flow.py`
    - `test/test_attention_mask_flow.py`
    - `test/test_generation_smoke.py`
    - `test/test_pretrain_dataset.py`
  - 这批脚本覆盖了 KV cache 回传、attention mask 对齐、`generate()` 冒烟和预训练数据集输入输出约束。
- 说明：
  - 当时的测试体系采用“可直接运行的独立脚本 + assert”方案，为后续按模块扩展测试打基础。

## 2026-04-16 测试目录分层整理与规范沉淀

- 完成时间：2026-04-16
- 完成内容：
  - 将 `test/` 目录重整为 `test/model/`、`test/data/`、`test/inference/` 三层结构。
  - 迁移并规范化了现有 4 个测试脚本，补齐了文件头测试说明和中文注释。
  - 新增第二批 6 个测试脚本，覆盖 `Attention`、`RMSNorm`、`FeedForward`、`MiniMindBlock`、`MiniMindForCausalLM.forward` 和 `eval_llm` 路径解析。
  - 新增 `test/_shared.py`，统一维护项目根目录注入、最小模型构造和通用断言辅助。
  - 在 `CLAUDE.md` 中新增“测试规范”章节，明确测试目录分层、命名规则、文件头说明要求和维护约定。
- 说明：
  - 当前测试体系继续采用“可直接运行的独立脚本 + assert”方案，不引入完整 `pytest` 迁移。

## 2026-12-17 添加学习用小样本数据集与忽略规则

- 完成时间：2026-12-17
- 完成内容：
  - 在 `test/test_for_study/` 下添加 `pretrain.jsonl` 和 `sft.jsonl`，各含 10 条数据，分别使用 `text` 和 `conversations` 格式。
  - 在 `.gitignore` 中忽略根目录 `/out/` 和所有 `*.jsonl` 文件，包括上述本地测试数据集。
- 验证：两个文件均通过逐行 JSON 解析、条数和字段检查；Git 忽略规则生效。

## 2026-12-17 修复学习脚本直接运行时的数据集导入

- 完成时间：2026-12-17
- 完成内容：在 `test/test_for_study/test_load_dataset.py` 中根据脚本位置将项目根目录加入 `sys.path`，修复直接运行时的 `ModuleNotFoundError: No module named 'dataset'`，并补充测试说明。
- 验证：执行 `uv run test\test_for_study\test_load_dataset.py` 成功，输出 `./model`。

## 2026-12-21 同步全量微调脚本依赖

- 完成时间：2026-12-21
- 完成内容：检查 `trainer/trainer_full_sft.py` 及其本地模块的导入，执行 `uv sync --locked` 同步仓库 `.venv`；所需第三方库已在 `pyproject.toml` 和 `uv.lock` 中声明，无需新增依赖。
- 验证：使用 `.venv/Scripts/python.exe` 成功导入训练脚本以及 `torch`、`numpy`、`transformers`、`datasets`、`swanlab`。

## 2026-12-29 整理 LoRA 模型笔记的源码引用与 Markdown 格式

- 完成时间：2026-12-29
- 完成内容：将 `00_Note/15_LoRA_model.md` 中依赖上游源码行号的引用改为操作名称和代码表达式，统一标题层级、分节、代码块、公式及列表格式，保留原有正文内容与未填写的小节。
- 验证：确认源码行号引用已清除，3 张 Mermaid 图和原有 15 个公式保持不变；代码块配对、标题层级及空行检查通过。

## 2026-12-31 同步模型测试的 attention mask 约定

- 完成时间：2026-12-31
- 完成内容：
  - 修正 Attention、MiniMindBlock 和模型缓存链路测试，在增量前向时扩展 mask，使其覆盖历史 KV 与新增 token。
  - 更新 mask 数据流测试，验证包含历史屏蔽位置时的增量输出与完整前向一致，并确认不可广播的偏短、偏长 mask 按预期报错。
  - 同步测试说明与中文注释，保留可直接运行的独立脚本形式。
- 验证：使用项目 `.venv/Scripts/python.exe` 逐个独立运行 `test/model/` 下全部 8 个测试脚本，全部通过。
