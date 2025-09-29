import torch
import torch.nn as nn


class Softmax(nn.Module):

    def __init__(self):
        super().__init__()
    
    def forward(self, in_features: torch.Tensor, dim: int) -> torch.Tensor:

        max_value = torch.max(in_features, dim=dim, keepdim=True).values # Get max at the given dimension

        exp_in_features = torch.exp(in_features - max_value)

        sum_exp_in_features = torch.sum(exp_in_features, dim=dim, keepdim=True)

        return exp_in_features / sum_exp_in_features
    