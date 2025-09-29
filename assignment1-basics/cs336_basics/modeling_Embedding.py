import torch
import torch.nn as nn

from einops import einsum

class Embedding(nn.Module):

    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype

        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=torch.float32 if dtype is None else dtype))

        nn.init.trunc_normal_(self.weight, mean=0, std=1.0, a=-3.0, b=3.0)

    def forward(self, x: torch.Tensor):
        return self.weight[x]