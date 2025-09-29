import torch
import torch.nn as nn

from einops import reduce

class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):

        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))
        torch.nn.init.constant_(self.weight, 1.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # prevent the risk of overflow
        in_dtype = x.dtype
        x = x.to(torch.float32)

        # general way
        # rms_sum = x.pow(2).mean(dim=-1, keepdim=True) + self.eps
        # einops way
        rms_sum = reduce(x.pow(2), '... d -> ... 1', 'mean') + self.eps
        x_norm = x / rms_sum.sqrt() * self.weight

        return x_norm.to(in_dtype)

        
