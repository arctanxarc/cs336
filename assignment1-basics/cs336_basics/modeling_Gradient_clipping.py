import torch
from typing import Iterable


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, sigma=1e-6) -> None:
    parameters = [p for p in parameters if p.grad is not None]
    if len(parameters) == 0:
        return

    total_norm = torch.norm(torch.tensor([p.grad.detach().norm() for p in parameters]))
    if total_norm > max_l2_norm:
        scale = max_l2_norm / (total_norm + sigma)
        for p in parameters:
            p.grad.detach().mul_(scale)
        
    
