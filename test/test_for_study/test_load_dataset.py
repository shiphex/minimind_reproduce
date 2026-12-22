"""
测试目标：验证学习脚本可以直接运行，并导入项目中的数据集类。
预期结果：成功导入 PretrainDataset 和 SFTDataset，输出 tokenizer 路径。
测试步骤：在项目根目录运行 uv run test/test_for_study/test_load_dataset.py。
"""
from pathlib import Path
import sys


# 直接运行脚本时，将项目根目录加入模块搜索路径，才能找到 dataset 包。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.lm_dataset import PretrainDataset, SFTDataset
from transformers import AutoTokenizer



def test_PretrainDataset_load():
    tokenizer_path = './model'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    train_ds = PretrainDataset(data_path = 'test/test_for_study/pretrain.jsonl',
                               tokenizer = tokenizer,
                               max_length = 32)
    len = train_ds.__len__()
    print(len)
    for i in range(len):
        print(f"content {i}: {train_ds.__getitem__(i)}")


def test_SFTDataset_load():
    tokenizer_path = './model'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    train_ds = SFTDataset(jsonl_path = 'test/test_for_study/sft.jsonl',
                          tokenizer = tokenizer,
                          max_length = 128)
    len = train_ds.__len__()
    print(f"dataset len: {len}")
    for i in range(len):
        input_ids, labels = train_ds.__getitem__(i)
        print(f"content {i}: \n {input_ids}\n{labels}")
    print(f"bos_id: {train_ds.bos_id}")
    print(f"bos_id: {train_ds.eos_id}")
    '''
    bos_id: [1, 1388, 570, 811, 234]
    bos_id: [2, 234]
    '''


if __name__ == "__main__":
    test_SFTDataset_load()
