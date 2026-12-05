"""
Layer Normalization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - batch_norm
import torch

def batch_norm(a, g, b, eps=1e-5):
    """
    Apply batch normalization to a tensor of shape (N, H).

    Computes the mean and population variance across the batch
    dimension for each hidden unit, then applies learnable
    gain (g) and bias (b).

    Args:
        a (torch.Tensor): Input tensor of shape (N, H).
        g (torch.Tensor): Learnable gain of shape (H,).
        b (torch.Tensor): Learnable bias of shape (H,).
        eps (float): Small constant for numerical stability.

    Returns:
        torch.Tensor: Batch-normalized tensor of shape (N, H).
    """

    # Calculate the mean and population variance for each hidden unit.
    mean = torch.mean(a, dim=0)
    var = torch.mean((a - mean) ** 2, dim=0)

    # Normalize each hidden unit across the batch dimension.
    normalized = (a - mean) / torch.sqrt(var + eps)

    # Apply the learnable gain and bias.
    return g * normalized + b

# Step 2 - layer_norm
def layer_norm(a, g, b, eps=1e-5):
    """
    Apply layer normalization to a tensor over its last dimension.

    Computes the mean and population variance independently for
    each case across the hidden units, then applies the learnable
    gain (g) and bias (b).

    Args:
        a (torch.Tensor): Input tensor of shape (N, H), (B, T, H),
                          or any shape ending in H.
        g (torch.Tensor): Learnable gain of shape (H,).
        b (torch.Tensor): Learnable bias of shape (H,).
        eps (float): Small constant for numerical stability.

    Returns:
        torch.Tensor: Layer-normalized tensor with the same shape as a.
    """

    # Calculate the mean and population variance over the last dimension.
    mean = torch.mean(a, dim=-1, keepdim=True)
    var = torch.mean((a - mean) ** 2, dim=-1, keepdim=True)

    # Normalize each case independently.
    normalized = (a - mean) / torch.sqrt(var + eps)

    # Apply the learnable gain and bias.
    return g * normalized + b

