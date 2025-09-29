import torch
import torch.nn as nn

from cs336_basics.modeling_MHA import MultiHeadAttention
from cs336_basics.modeling_RMSNorm import RMSNorm
from cs336_basics.modeling_PWFFN import PWFFN
from cs336_basics.modeling_ROPE import ROPE

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.device = device
        self.dtype = dtype  

        self.attn = MultiHeadAttention(d_model, num_heads, device=device, dtype=dtype)
        self.attn_norm = RMSNorm(d_model, eps=1e-5, device=device, dtype=dtype)
        self.ffn = PWFFN(d_model, d_ff, device=device, dtype=dtype)
        self.ffn_norm = RMSNorm(d_model, eps=1e-5, device=device, dtype=dtype)
        

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        batch_size, seq_len, d_model = x.shape

        position = torch.arange(0, seq_len, device=self.device)

        rope_embedding = ROPE(self.theta, self.d_model // self.num_heads, self.max_seq_len, device=self.device, token_positions=position)
        self.attn.rope_embedding = rope_embedding

        x_after_norm = self.attn_norm(x)
        x = x + self.attn(x_after_norm, mask)

        x_after_norm = self.ffn_norm(x)
        x = x + self.ffn(x_after_norm)

        return x
    
    