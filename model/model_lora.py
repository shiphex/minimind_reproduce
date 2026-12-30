from typing import Any

import torch
from torch import optim, nn

class LoRA(nn.Module):
    '''LoRA 网络结构定义.'''
    def __init__(self, 
                 in_features, 
                 out_features, 
                 rank, 
                 lora_alpha=None):
        '''定义 LoRA 的网络结构.
        
        定义 LoRA 网络中的 A、B 两个小矩阵的行列维度, 
        定义 网络的超参数系数 alpha,
        并对两个小矩阵进行初始化: 
            A 初始化为高斯随机
            B 初始化为 0 矩阵

        Args: 
            in_features: 输入维度数, A 矩阵的行数
            out_features: 输出维度数, B 矩阵的列数
            rank: A、B 两个小矩阵的秩, A 矩阵的列数, B 矩阵的行数
            lora_alpha: 比例系数
        
        Returns: 
            None
        '''
        super().__init__()
        self.rank = rank
        self.scaling = (rank if not lora_alpha else lora_alpha) / rank
        self.A = nn.Linear(in_features, rank, bias = False)
        self.B = nn.Linear(rank, out_features, bias = False)
        # 矩阵A高斯初始化
        self.A.weight.data.normal_(mean=0.0, std=0.02)
        # 矩阵B全0初始化
        self.B.weight.data.zero_()


    def forward(self, x):
        '''LoRA 前向传播.
        
        LoRA 的前向传播过程, 
        r/alpha * BAx.

        Args: 
            x: 上一级网络
        
        Returns: 
            LoRA 网络输出
        '''
        return self.B(self.A(x)) * self.scaling


def apply_lora(model,
               rank = 16,
               lora_alpha = None):
    '''为模型添加 LoRA 层, 并更新 p_proj 和 o_proj 前向传播函数.

    为模型的 Attention(GQA) 中的 p_proj 和 o_proj 
    (通过输入输出维度一致来筛选, 非最佳实践) 添加平行的 LoRA 权重, 
    通过嵌套检索来寻找 p_proj 和 o_proj 矩阵。


    Args:
        model: 传入的原始 LLM 模型
        rank: LoRA 的 A、B 两个小矩阵的秩
        lora_alpha: 比例系数
    
    Reutrns:

    '''
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:
            lora = LoRA(module.in_features, 
                        module.out_features, 
                        rank = rank, 
                        lora_alpha = lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward

            # 显式绑定
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora


def load_lora(model, path):
    '''从指定路径加载 LoRA 权重.
    
    在推理开始时, 将已经训练好的 LoRA 权重
    加载到 LLM 基模权重中, 并替换初始化基模权重时初始化的 LoRA 权重。

    Args: 
        model: LLM 基模权重
        path: 训练好的 LoRA 权重路径
    
    '''
    state_dict = torch.load(path, map_location=model.device)
    state_dict = {(k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items()}

    for name, module in model.named_modules():
        if hasattr(module, 'lora'):
            lora_state = {k.replace(f'{name}.lora.', ''): v for k, v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state, strict=False)


def save_lora(model, path):
    '''保存训练好的 LoRA 权重.


    Args: 
        model: 训练好的带有 LoRA 权重的模型
        path: 训练好的 LoRA 权重保存路径
    
    '''
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module, 'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() if k.endswith('.weight') else v.cpu().float()
                          for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)


def merge_lora(model, lora_path, save_path):
    '''把训练好的 LoRA 增量合并进基模权重.
    
    Args: 
        model: 基模权重
        lora_path: LoRA 权重加载路径
        save_path: 合并后的模型权重保存路径
    '''
    load_lora(model, lora_path)
    raw_model = getattr(model, '_orig_mod', model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().float()
            if hasattr(module, 'lora'):
                delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
                state_dict[f'{name}.weight'] += delta.cpu()
            state_dict[f'{name}.weight'] = state_dict[f'{name}.weight'].half()
    torch.save(state_dict, save_path)

