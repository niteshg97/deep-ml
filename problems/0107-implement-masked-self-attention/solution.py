import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)

def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    d_k = Q.size(-1)
    #scaled Dot product
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    scores = scores + mask  # mask applied 
    max_scores = scores.max(dim=-1, keepdim=True).values #Numerical stable softmax
    exp_scores = torch.exp(scores - max_scores)
    attention_weights = exp_scores / exp_scores.sum(dim=-1, keepdim=True)
    output = torch.matmul(attention_weights, V)
    
    return output