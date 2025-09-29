import torch
import torch.nn as nn

from cs336_basics.modeling_Softmax import Softmax

# # 假设这是logits经过log_softmax后的结果 [batch_size=3, num_classes=4]
# log_softmax = torch.tensor([
#     [-2.1, -1.5, -0.8, -2.3],  # 样本1的log概率
#     [-1.8, -2.0, -1.2, -0.9],  # 样本2的log概率
#     [-0.7, -2.5, -1.9, -1.1]   # 样本3的log概率
# ])

# # 目标类别索引 [batch_size=3]
# targets = torch.tensor([2, 3, 0])  # 每个样本的真实类别

# # 使用gather选择每个样本对应目标类别的log概率
# # dim=1表示沿着类别维度（第1个维度）进行收集
# target_log_probs = torch.gather(log_softmax, dim=1, index=targets.unsqueeze(1))
# print("target_log_probs shape:", target_log_probs.shape)  # torch.Size([3, 1])
# print("target_log_probs:", target_log_probs)
# # tensor([[-0.8000],  # 样本1的第2类log概率
# #         [-0.9000],  # 样本2的第3类log概率  
# #         [-0.7000]])  # 样本3的第0类log概率

# # 通常我们会squeeze掉多余的维度
# target_log_probs = target_log_probs.squeeze(1)
# print("after squeeze:", target_log_probs)  # tensor([-0.8000, -0.9000, -0.7000])


class CELoss(nn.Module):

    def __init__(self, device=None, dtype=None):
        super().__init__()
        self.device = device
        self.dtype = dtype

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        # logits  [B, Vocab_size]
        # targets [B]
        max_logits = torch.max(logits, dim=-1, keepdim=True).values
        
        logits_stable = logits - max_logits

        log_softmax = logits_stable - torch.log(torch.sum(torch.exp(logits_stable), dim=-1, keepdim=True))
        # compute all log probs then select the log prob of the target
        log_probs_of_targets = torch.gather(log_softmax, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        return -torch.mean(log_probs_of_targets)
