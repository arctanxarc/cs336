import torch
import torch.nn as nn

from einops import rearrange

# 1. [] 是直接在前面加一个维度, 可以用 rearrange 来做 stack 的操作
# 2. 当你执行 position * freqs 时，PyTorch 会进行广播（broadcasting）操作：
# position 的形状是 [12, 1]，表示 12 个位置，每个位置是一个标量
# freqs 的形状是 [1, 8]，表示 1 个位置，有 8 个频率值
# 广播后，position 扩展为 [12, 8]，每行都是相同的位置值
# 广播后，freqs 扩展为 [12, 8]，每列都是相同的频率值
# 然后进行元素级别的乘法

class ROPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, token_positions: torch.Tensor = None):
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        self.token_positions = token_positions

        if token_positions is None:
            position = torch.arange(0, max_seq_len, device=device).unsqueeze(1) # [max_seq_len, 1]
        else:
            if token_positions.dim() > 2:
                token_positions = token_positions.squeeze(0)
                token_positions[0] = (token_positions[0] if token_positions[0] <= max_seq_len else max_seq_len)
                position = token_positions.unsqueeze(1) # [..., 1]
            elif token_positions.dim() == 1:
                token_positions[0] = (token_positions[0] if token_positions[0] <= max_seq_len else max_seq_len)
                position = token_positions.unsqueeze(1) # [..., 1]
            else:
                raise ValueError(f"token_positions must be 2D, but got {token_positions.shape}")

        dim = torch.arange(0, d_k, 2, device=device)
        freqs = 1.0 / theta ** (dim / d_k)

        freqs = freqs.unsqueeze(0) # [1, d_k // 2]

        freq_angles = position * freqs # [max_seq_len, d_k // 2]

        sin = torch.sin(freq_angles)
        cos = torch.cos(freq_angles)

        self.register_buffer("sin", sin, persistent=False) # persistent=False means when saving checkpoints, there parameters will not be saved.
        self.register_buffer("cos", cos, persistent=False)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., seq_len, d_model], [B, num_head, S, D]
        x_pair = rearrange(x, '... s (d two) -> ... s d two', two=2)
        x_even = x_pair[..., 0]
        x_odd = x_pair[..., 1]

        x_even_new = x_even * self.cos - x_odd * self.sin # [..., seq_len, d_k // 2]    
        x_odd_new = x_even * self.sin + x_odd * self.cos # [..., seq_len, d_k // 2]
        
        # einops
        x = rearrange([x_even_new, x_odd_new], 'two ... d -> ... (d two)') # [..., seq_len, d_k], using list is adding a dimension in the forward.

        return x