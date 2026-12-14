import torch

def residual_block(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    out = torch.relu(w1 @ x)
    out = w2 @ out
    

    return torch.relu(out + x)