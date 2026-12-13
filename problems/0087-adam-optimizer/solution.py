import torch

def adam_optimizer(
    parameter: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    t: int,
    learning_rate: float = 0.001,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1e-8
):
    parameter = torch.as_tensor(parameter, dtype=torch.float64)
    grad = torch.as_tensor(grad, dtype=torch.float64)
    m = torch.as_tensor(m, dtype=torch.float64)
    v = torch.as_tensor(v, dtype=torch.float64)
    
    # Update biased first moment estimate
    m = beta1 * m + (1 - beta1) * grad
    
    # Update biased second raw moment estimate
    v = beta2 * v + (1 - beta2) * (grad ** 2)
    
    # Compute bias-corrected first moment estimate
    m_hat = m / (1 - beta1 ** t)
    
    # Compute bias-corrected second raw moment estimate
    v_hat = v / (1 - beta2 ** t)
    
    # Update parameters
    parameter = parameter - learning_rate * m_hat / (torch.sqrt(v_hat) + epsilon)
    
    return parameter, m, v