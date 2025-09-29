import torch
import torch.nn as nn

from cs336_basics.modeling_TransformerBlock import TransformerBlock
from cs336_basics.modeling_Embedding import Embedding
from cs336_basics.modeling_RMSNorm import RMSNorm
from cs336_basics.modeling_Linear import Linear

class TransformerLM(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float, num_layers: int, vocab_size: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        self.device = device
        self.dtype = dtype
        
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, max_seq_len, theta, device=device, dtype=dtype) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model, eps=1e-5, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)


    def forward(self, tokens: torch.Tensor):
        x = self.token_embeddings(tokens)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)
        return logits