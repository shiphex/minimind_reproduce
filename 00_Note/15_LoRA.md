# 1. 什么是 LoRA？


# 2. 为什么要 LoRA？


# 3. 在哪里需要 LoRA？他的边界又是什么？


# 4. 什么时候需要 LoRA？


# 5. 使用什么进行 LoRA？


# 6. 如何进行 LoRA？

# 1-6. 参考
https://zhuanlan.zhihu.com/p/702629428


# 7. LoRA 相比于 SFT 在训练流程上的差异
## 1. 配置参数
配置参数多出：
``` python
--lora_rank", default=16, type=int, help="LoRA rank")                                               
--lora_alpha", default=None, type=float, help="LoRA alpha（默认等于 rank，即 scaling=1）")          
--lora_name", type=str, default="lora_medical", help="LoRA权重名称(如lora_identity/lora_medical等)")
```

## 2. 冻结基模权重（非 LoRA 权重）
``` python
lora_params = []                            
for name, param in model.named_parameters():
    if 'lora' in name:                      
        param.requires_grad = True          
        lora_params.append(param)           
    else:                                   
        param.requires_grad = False
```
后续只训练 LoRA 权重（lora_params 收集的权重）。

## 3. 优化器中的参数（optimizer）
优化器中传入的权重 lora_params。

## 4. 不启用 compile 加速
[LoRA] monkey-patch forward 与 torch.compile 不兼容

## 5. 还原梯度，并限制梯度整体大小
``` python
scaler.unscale_(optimizer)                                 
torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
```


