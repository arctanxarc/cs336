import torch
import torch.nn as nn

from einops import einsum


class Linear(nn.Module):

    def  __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype

        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        self.std = 2/(self.in_features + self.out_features)
        
        nn.init.trunc_normal_(self.weight, mean=0, std=self.std, a=-3 * self.std ** 0.5, b=3 * self.std ** 0.5)

    def forward(self, x: torch.Tensor):
        return einsum(self.weight, x, "d_out d_in, ... d_in -> ... d_out")
