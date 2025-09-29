import math

import torch
import torch.nn as nn

from einops import einsum

from cs336_basics.modeling_Softmax import Softmax

# 1. einops 不可以重复命名
# 2. einsum 的 pattern 不是“变量名随便起”，而是“同名就对齐、求和，不同名就视为独立新轴”。
# 3. Mask 实际上不是取 0，而是取 1e-9
# 4. Softmax 是在编码维度上进行，而非 Batch 或者句子长度

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, Q, K, V, mask=None):
        # Q: [..., seq_len, d_q]
        # K: [..., seq_len, d_k], d_k = d_q
        # V: [..., seq_len, d_v]
        # mask: [..., seq_len, seq_len]
        d_k = K.size(-1)
        attn_scores = einsum(Q, K, "... q_len d_k, ... k_len d_k -> ... q_len k_len") / math.sqrt(d_k)

        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == False, -1e9)

        softmax = Softmax()
        attn_probs = softmax(attn_scores, dim=-1)

        out = einsum(attn_probs, V, "... q_len k_len, ... k_len d_v -> ... q_len d_v")
        
        return out
