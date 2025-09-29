from collections.abc import Callable, Iterable
from typing import Optional
import torch
import math

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8, device=None, dtype=None):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if betas[0] < 0 or betas[0] > 1:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if betas[1] < 0 or betas[1] > 1:
            raise ValueError(f"Invalid beta2: {betas[1]}")
        if weight_decay < 0:
            raise ValueError(f"Invalid weight decay: {weight_decay}")
        if eps < 0:
            raise ValueError(f"Invalid eps: {eps}")
        defaults = {
            "lr": lr,
            "beta1": betas[0],
            "beta2": betas[1],
            "weight_decay": weight_decay,
            "eps": eps,
            "device": device,
            "dtype": dtype,
        }
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        eps = self.defaults["eps"]
        beta1 = self.defaults["beta1"]
        beta2 = self.defaults["beta2"]
        weight_decay = self.defaults["weight_decay"]

        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.

            for p in group["params"]:
                if p.grad is None:
                    continue
            
                grad = p.grad.data 
                state = self.state[p]
                t = state.get("t", 1)
                m = state.get("m", torch.zeros_like(p, device=p.device, dtype=p.dtype))
                v = state.get("v", torch.zeros_like(p, device=p.device, dtype=p.dtype))
                
                # updates m, v
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad ** 2

                # Compute adjusted α for iteration t
                lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)

                # Update the parameters
                p.data -= lr_t * m / (torch.sqrt(v) + eps)

                # Apply weight decay
                p.data -= lr * weight_decay * p.data

                # Save states
                state["t"] = t + 1
                state["m"] = m
                state["v"] = v

        return loss
