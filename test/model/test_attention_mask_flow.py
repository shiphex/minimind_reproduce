"""
测试目标：
- 验证增量前向的 `attention_mask` 覆盖历史 KV 和新增 token。
- 验证不可广播的偏短、偏长 mask 会报错，不再期待内部自动补齐或裁剪。

预期结果：
- 正确长度的 mask 能正常前向，缓存增长，且结果与全序列前向一致。
- 长度为 7、12 的 mask 与长度为 8 的 KV 不匹配，均应抛出 RuntimeError。

测试步骤：
1. 构造一个小尺寸 MiniMind 模型。
2. 先跑一轮完整输入，拿到历史缓存。
3. 扩展 mask 做增量前向，与完整输入的最后位置 logits 对比。
4. 再分别传入短、长 mask，确认触发维度不匹配错误。
"""
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from test._shared import build_small_model, assert_all_finite


def main():
    """执行 attention mask 长度对齐测试。"""
    torch.manual_seed(42)
    model = build_small_model()

    input_ids = torch.randint(0, model.config.vocab_size, (1, 7))
    # 保留被屏蔽的历史位置，验证扩展 mask 时没有丢失原来的屏蔽信息。
    attention_mask = torch.tensor([[1, 1, 0, 1, 0, 1, 1]], dtype=torch.long)

    # 先建立一轮历史缓存，模拟真实生成链路。
    with torch.no_grad():
        out1 = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)

    next_ids = input_ids[:, -1:]
    next_attention_mask = torch.cat(
        [attention_mask, attention_mask.new_ones(next_ids.shape)], dim=-1
    )
    short_mask = attention_mask
    long_mask = torch.cat(
        [next_attention_mask, attention_mask.new_ones((1, 4))], dim=-1
    )

    # 合法 mask：缓存路径应与使用相同 mask 的全序列路径得到相同结果。
    with torch.no_grad():
        out_next = model(
            input_ids=next_ids,
            attention_mask=next_attention_mask,
            past_key_values=out1.past_key_values,
            use_cache=True,
        )
        out_full = model(
            input_ids=torch.cat([input_ids, next_ids], dim=-1),
            attention_mask=next_attention_mask,
        )

    assert out_next.logits.shape == (1, 1, model.config.vocab_size)
    assert out_next.past_key_values[0][0].shape[1] == 8
    assert out_next.past_key_values[0][1].shape[1] == 8
    assert_all_finite(out_next.logits)
    torch.testing.assert_close(
        out_next.logits, out_full.logits[:, -1:, :], rtol=1e-4, atol=1e-5
    )

    # 非法 mask：当前实现不负责自动调整长度，必须暴露维度不匹配。
    for mask_name, invalid_mask in (("偏短", short_mask), ("偏长", long_mask)):
        try:
            with torch.no_grad():
                model(
                    input_ids=next_ids,
                    attention_mask=invalid_mask,
                    past_key_values=out1.past_key_values,
                    use_cache=True,
                )
        except RuntimeError as exc:
            # 避免把其他无关的运行时异常误判为预期错误。
            assert "must match" in str(exc), str(exc)
        else:
            raise AssertionError(f"{mask_name} mask 应触发维度不匹配错误")

    print("test_attention_mask_flow: PASS")


if __name__ == "__main__":
    main()
