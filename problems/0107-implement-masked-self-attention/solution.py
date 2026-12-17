import torch

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return torch.matmul(X, W_q), torch.matmul(X, W_k), torch.matmul(X, W_v)
    
def masked_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    d_k = Q.size(-1)
    
    # Compute scaled dot-product attention scores
    scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
    
    # Apply the mask (-inf at blocked positions)
    scores = scores + mask
    
    # Numerically stable softmax (subtract max before exp)
    max_scores = scores.max(dim=-1, keepdim=True).values
    exp_scores = torch.exp(scores - max_scores)
    attention_weights = exp_scores / exp_scores.sum(dim=-1, keepdim=True)
    
    # Compute the final weighted sum of values
    output = torch.matmul(attention_weights, V)
    
    return output