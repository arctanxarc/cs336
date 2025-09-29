import torch
import torch.nn as nn

from cs336_basics.modeling_Linear import Linear

def silu(x):
    return x * torch.sigmoid(x)

class PWFFN(nn.Module):

    def __init__(self, d_model: int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        # assert d_ff == 8 * d_model // 3, "d_ff must be 8 * d_model // 3"
        self.device = device
        self.dtype = dtype

        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_w1 = silu(self.w1(x))
        x_w3 = self.w3(x)

        return self.w2(x_w1 * x_w3)