import torch
import torch.nn as nn

from einops import rearrange, repeat

from cs336_basics.modeling_ScaledAttention import ScaledDotProductAttention
from cs336_basics.modeling_ROPE import ROPE
from cs336_basics.modeling_Linear import Linear

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, device=None, dtype=None, rope_embedding: ROPE | None = None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.device = device
        self.dtype = dtype
        self.rope_embedding = rope_embedding

        self.q_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.k_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.v_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)
        self.o_proj = Linear(d_model, d_model, device=self.device, dtype=self.dtype)

    
    def forward(self, in_features: torch.Tensor, mask: torch.Tensor | None = None):
        # Q : [Batchsize, seq_len, d_q]
        # K : [Batchsize, seq_len, d_k]
        # V : [Batchsize, seq_len, d_v]
        # O : [Batchsize, d_model, d_v]
        # mask : [Batchsize, seq_len, seq_len]

        # Project Q, K, V
        Q = self.q_proj(in_features)
        K = self.k_proj(in_features)
        V = self.v_proj(in_features)

        # Split into heads
        Q = rearrange(Q, "batch seq_len (num_heads d_q) -> batch num_heads seq_len d_q", num_heads=self.num_heads)
        K = rearrange(K, "batch seq_len (num_heads d_k) -> batch num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "batch seq_len (num_heads d_v) -> batch num_heads seq_len d_v", num_heads=self.num_heads)

        if self.rope_embedding is not None:
            Q = self.rope_embedding(Q)
            K = self.rope_embedding(K)

        # mask : [Batchsize, seq_len, seq_len]
        if mask is None:
            # causal masking
            mask = torch.triu(torch.ones(in_features.shape[1], in_features.shape[1]), diagonal=1).to(self.device)
            mask = repeat(mask, "seq_len_i seq_len_j -> batch num_heads seq_len_i seq_len_j", batch=in_features.shape[0], num_heads=self.num_heads)
            mask = mask.bool()
            mask = ~mask # Note to do inverse, because True stands for Non-Mask
        else:
            mask = mask.bool()


        scaled_dot_product_attention = ScaledDotProductAttention()
        multi_attn_output = scaled_dot_product_attention(Q, K, V, mask)

        attn_output = rearrange(multi_attn_output, "batch num_heads seq_len d_v -> batch seq_len (num_heads d_v)")

        return self.o_proj(attn_output)


