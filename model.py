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

# Step 3 - LayerNorm
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, n, eps=1e-5):
        """
        Initialize Layer Normalization with learnable gain and bias.

        Args:
            n (int): Number of hidden units.
            eps (float): Small constant for numerical stability.
        """
        super().__init__()

        # Initialize learnable gain and bias parameters.
        self.g = nn.Parameter(torch.ones(n))
        self.b = nn.Parameter(torch.zeros(n))

        self.eps = eps

    def forward(self, a):
        """
        Normalize each case independently over the last dimension.

        Layer normalization uses the same computation in both
        training and evaluation modes.
        """
        return layer_norm(a, self.g, self.b, self.eps)


class BatchNorm(nn.Module):
    def __init__(self, n, eps=1e-5, momentum=0.1):
        """
        Initialize Batch Normalization with learnable parameters
        and running statistics.

        Args:
            n (int): Number of hidden units.
            eps (float): Small constant for numerical stability.
            momentum (float): Momentum for updating running statistics.
        """
        super().__init__()

        # Initialize learnable gain and bias parameters.
        self.g = nn.Parameter(torch.ones(n))
        self.b = nn.Parameter(torch.zeros(n))

        self.eps = eps
        self.momentum = momentum

        # Register running statistics as buffers.
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def forward(self, a):
        """
        Apply batch normalization.

        During training, use the current batch statistics and update
        the running statistics without tracking gradients.

        During evaluation, use the stored running statistics.
        """

        if self.training:
            # Calculate batch mean and population variance.
            mean = torch.mean(a, dim=0)
            var = torch.mean((a - mean) ** 2, dim=0)

            # Update running statistics without tracking gradients.
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(
                    self.momentum * mean.detach()
                )

                self.running_var.mul_(1 - self.momentum).add_(
                    self.momentum * var.detach()
                )

            # Normalize using the current batch statistics.
            return batch_norm(a, self.g, self.b, self.eps)

        else:
            # Normalize using stored running statistics during evaluation.
            normalized = (a - self.running_mean) / torch.sqrt(
                self.running_var + self.eps
            )

            # Apply learnable gain and bias.
            return self.g * normalized + self.b

# Step 4 - case_output
def case_output(norm, case, batchmates):
    """
    Apply a normalizer to one training case together with other cases
    and return the normalized output corresponding to the first case.

    Args:
        norm: A callable normalizer that accepts a tensor of shape (N, H).
        case (torch.Tensor): The target training case of shape (H,).
        batchmates (torch.Tensor): Other training cases of shape (K, H).

    Returns:
        torch.Tensor: Normalized output for the target case, of shape (H,).
    """

    # Add a batch dimension to the target case.
    case_batch = case.unsqueeze(0)

    # Stack the target case first, followed by the other training cases.
    batch = torch.cat((case_batch, batchmates), dim=0)

    # Apply the normalizer to the complete batch.
    normalized_batch = norm(batch)

    # Return the normalized output corresponding to the target case.
    return normalized_batch[0]

# Step 5 - normalized_summed_inputs
def normalized_summed_inputs(X, W, method, eps=0.0):
    """
    Compute normalized summed inputs using Batch, Weight, or Layer
    Normalization.

    The summed inputs are calculated as:
        a = X @ W.T

    Args:
        X (torch.Tensor): Input data of shape (N, d).
        W (torch.Tensor): Weight matrix of shape (H, d).
        method (str): Normalization method: "batch", "weight", or "layer".
        eps (float): Small constant added to the variance for numerical stability.

    Returns:
        torch.Tensor: Normalized summed inputs of shape (N, H).

    Raises:
        ValueError: If an unsupported normalization method is provided.
    """

    # Calculate the summed inputs.
    a = X @ W.T

    if method == "batch":
        # Calculate the mean and population variance across the batch.
        mean = torch.mean(a, dim=0, keepdim=True)
        var = torch.mean((a - mean) ** 2, dim=0, keepdim=True)

        # Normalize each hidden unit across all training cases.
        return (a - mean) / torch.sqrt(var + eps)

    elif method == "weight":
        # Weight normalization uses zero mean and the L2 norm
        # of each incoming weight vector as the standard deviation.
        var = torch.sum(W ** 2, dim=1, keepdim=True)

        # Normalize each summed input using its corresponding weight norm.
        return a / torch.sqrt(var.squeeze(-1).unsqueeze(0) + eps)

    elif method == "layer":
        # Calculate the mean and population variance across hidden units
        # independently for each training case.
        mean = torch.mean(a, dim=-1, keepdim=True)
        var = torch.mean((a - mean) ** 2, dim=-1, keepdim=True)

        # Normalize each training case independently.
        return (a - mean) / torch.sqrt(var + eps)

    else:
        raise ValueError(
            f"Unsupported normalization method: {method}. "
            "Choose 'batch', 'weight', or 'layer'."
        )

