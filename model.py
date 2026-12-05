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

# Step 6 - invariance_table
TRANSFORMS = (
    "weight matrix re-scaling",
    "weight matrix re-centering",
    "weight vector re-scaling",
    "dataset re-scaling",
    "dataset re-centering",
    "single case re-scaling"
)


def transform(X, W, kind, delta=3.0, seed=0):
    """
    Apply one of the six transformations to the input data or weights.

    The original tensors are never modified.

    Args:
        X (torch.Tensor): Input data of shape (N, d).
        W (torch.Tensor): Weight matrix of shape (H, d).
        kind (str): Name of the transformation to apply.
        delta (float): Scaling factor.
        seed (int): Random seed for reproducible transformations.

    Returns:
        tuple: Transformed tensors (X2, W2).
    """

    # Create independent copies of the input tensors.
    X2 = X.clone()
    W2 = W.clone()

    # Create a random generator for reproducibility.
    g = torch.Generator().manual_seed(seed)

    if kind == "weight matrix re-scaling":
        # Scale the entire weight matrix.
        W2 = delta * W

    elif kind == "weight matrix re-centering":
        # Add the same random vector to every row of W.
        shift = torch.randn(
            1, W.shape[1],
            generator=g,
            dtype=W.dtype
        ).to(W.device)

        W2 = W + shift

    elif kind == "weight vector re-scaling":
        # Scale only the first row of the weight matrix.
        W2[0] = delta * W2[0]

    elif kind == "dataset re-scaling":
        # Scale the entire dataset.
        X2 = delta * X

    elif kind == "dataset re-centering":
        # Add the same random vector to every row of X.
        shift = torch.randn(
            1, X.shape[1],
            generator=g,
            dtype=X.dtype
        ).to(X.device)

        X2 = X + shift

    elif kind == "single case re-scaling":
        # Scale only the first training case.
        X2[0] = delta * X2[0]

    else:
        raise ValueError(f"Unknown transformation: {kind}")

    return X2, W2


def invariance_table(X, W, delta=3.0, seed=0, tol=1e-6):
    """
    Numerically check the invariance of Batch, Weight, and Layer
    Normalization under all six transformations.

    A transformation is considered invariant if the normalized
    summed inputs remain equal within the specified tolerance.

    Args:
        X (torch.Tensor): Input data of shape (N, d).
        W (torch.Tensor): Weight matrix of shape (H, d).
        delta (float): Scaling factor for rescaling transformations.
        seed (int): Random seed for reproducibility.
        tol (float): Absolute and relative tolerance for comparison.

    Returns:
        dict: Nested dictionary containing Boolean invariance results
              for each normalization method and transformation.
    """

    # Define the normalization methods.
    methods = ("batch", "weight", "layer")

    # Store the invariance results.
    results = {}

    for method in methods:
        # Calculate the original normalized summed inputs.
        before = normalized_summed_inputs(X, W, method)

        # Store results for the current normalization method.
        results[method] = {}

        for kind in TRANSFORMS:
            # Apply the selected transformation.
            X2, W2 = transform(X, W, kind, delta, seed)

            # Calculate normalized summed inputs after transformation.
            after = normalized_summed_inputs(X2, W2, method)

            # Check whether the original and transformed outputs match.
            results[method][kind] = torch.allclose(
                before,
                after,
                atol=tol,
                rtol=tol
            )

    return results

# Step 7 - RNNCell
class RNNCell(nn.Module):
    def __init__(self, d, h, ln=True):
        """
        Initialize a recurrent neural network cell.

        Args:
            d (int): Input dimension.
            h (int): Hidden-state dimension.
            ln (bool): Whether to apply Layer Normalization.
        """
        super().__init__()

        self.hidden_size = h

        # Input-to-hidden and hidden-to-hidden transformations.
        self.Wxh = nn.Linear(d, h, bias=False)
        self.Whh = nn.Linear(h, h, bias=False)

        if ln:
            # Apply Layer Normalization to the summed inputs.
            self.ln = LayerNorm(h)
        else:
            # Use a learnable bias instead of Layer Normalization.
            self.ln = None
            self.b = nn.Parameter(torch.zeros(h))

    def forward(self, x, h_prev):
        """
        Perform one recurrent time step.

        Args:
            x (torch.Tensor): Current input of shape (B, d).
            h_prev (torch.Tensor): Previous hidden state of shape (B, h).

        Returns:
            torch.Tensor: Updated hidden state of shape (B, h).
        """

        # Calculate the summed input from the current input
        # and the previous hidden state.
        a = self.Whh(h_prev) + self.Wxh(x)

        if self.ln is not None:
            # Normalize the summed inputs before applying tanh.
            a = self.ln(a)
        else:
            # Add the learnable bias when Layer Normalization is disabled.
            a = a + self.b

        # Apply the tanh activation to obtain the new hidden state.
        return torch.tanh(a)

# Step 8 - unroll
def unroll(cell, X, lengths=None):
    """
    Run a recurrent cell over a batch of sequences.

    Supports variable-length sequences by keeping the hidden state
    unchanged after each sequence reaches its specified length.

    Args:
        cell: Recurrent cell with a hidden_size attribute.
        X (torch.Tensor): Input tensor of shape (B, T, d).
        lengths (list or torch.Tensor, optional): Sequence lengths
            of shape (B,). Each length must be between 1 and T.
            If None, all sequences are assumed to have length T.

    Returns:
        tuple:
            states (torch.Tensor): Hidden states at every time step,
                of shape (B, T, hidden_size).
            last (torch.Tensor): Final hidden state of each sequence,
                of shape (B, hidden_size).
    """

    # Extract batch size and sequence length.
    B, T, _ = X.shape

    # Initialize sequence lengths.
    if lengths is None:
        lengths = torch.full(
            (B,),
            T,
            dtype=torch.long,
            device=X.device
        )
    else:
        lengths = torch.as_tensor(
            lengths,
            dtype=torch.long,
            device=X.device
        )

        if lengths.shape != (B,):
            raise ValueError("lengths must have shape (B,)")

        if torch.any((lengths < 1) | (lengths > T)):
            raise ValueError("Sequence lengths must be between 1 and T")

    # Initialize the hidden state with zeros.
    h = X.new_zeros(B, cell.hidden_size)

    # Store hidden states at every time step.
    states = []

    # Process the sequence one time step at a time.
    for t in range(T):

        # Calculate the candidate hidden state.
        h_new = cell(X[:, t, :], h)

        # Identify sequences that are still active.
        active = (t < lengths).unsqueeze(1)

        # Update active sequences while preserving completed ones.
        h = torch.where(active, h_new, h)

        # Save the hidden state for the current time step.
        states.append(h)

    # Stack all hidden states along the time dimension.
    states = torch.stack(states, dim=1)

    # The final hidden state is the state after each sequence's last step.
    last = h

    return states, last

# Step 9 - hidden_dynamics
import copy


def hidden_dynamics(cell, X, scale):
    """
    Measure the mean absolute hidden-state values across time.

    Creates a deep copy of the recurrent cell, scales its input-to-hidden
    and hidden-to-hidden weights, and runs the copied cell over X.

    The original cell remains unchanged.

    Args:
        cell: Recurrent cell containing Wxh and Whh linear layers.
        X (torch.Tensor): Input sequences of shape (B, T, d).
        scale (float): Scaling factor applied to the recurrent weights.

    Returns:
        list: Mean absolute hidden-state values at each time step.
    """

    # Create a deep copy so the original cell is not modified.
    cell_copy = copy.deepcopy(cell)

    # Scale the weights without tracking gradients.
    with torch.no_grad():
        cell_copy.Wxh.weight.mul_(scale)
        cell_copy.Whh.weight.mul_(scale)

    # Run the copied recurrent cell over the input sequences.
    # No gradients are required for this experiment.
    with torch.no_grad():
        states, _ = unroll(cell_copy, X)

        # Calculate the mean absolute hidden-state value
        # across the batch and hidden dimensions at each time step.
        dynamics = states.abs().mean(dim=(0, 2))

    # Return the measurements as a Python list of floats.
    return dynamics.tolist()

# Step 10 - GRUCell
class GRUCell(nn.Module):
    def __init__(self, d, h, ln=True):
        """
        Initialize a Gated Recurrent Unit cell.

        Args:
            d (int): Input dimension.
            h (int): Hidden-state dimension.
            ln (bool): Whether to apply Layer Normalization.
        """
        super().__init__()

        self.hidden_size = h

        # Input-to-gate and hidden-to-gate transformations.
        self.Wx = nn.Linear(d, 2 * h, bias=False)
        self.Wh = nn.Linear(h, 2 * h, bias=False)

        # Input-to-candidate and hidden-to-candidate transformations.
        self.W = nn.Linear(d, h, bias=False)
        self.U = nn.Linear(h, h, bias=False)

        self.ln = ln

        if ln:
            # Separate Layer Normalization for each matrix-vector product.
            self.ln1 = LayerNorm(2 * h)
            self.ln2 = LayerNorm(2 * h)
            self.ln3 = LayerNorm(h)
            self.ln4 = LayerNorm(h)

    def forward(self, x, h_prev):
        """
        Perform one GRU time step.

        Args:
            x (torch.Tensor): Current input of shape (B, d).
            h_prev (torch.Tensor): Previous hidden state of shape (B, h).

        Returns:
            torch.Tensor: Updated hidden state of shape (B, h).
        """

        if self.ln:
            # Normalize hidden-to-gate and input-to-gate products separately.
            zr = self.ln1(self.Wh(h_prev)) + self.ln2(self.Wx(x))

            # Split the combined gates into update and reset gates.
            z, r = zr.chunk(2, dim=-1)

            # Normalize the candidate-state weight products separately.
            candidate = torch.tanh(
                self.ln3(self.W(x))
                + torch.sigmoid(r) * self.ln4(self.U(h_prev))
            )

        else:
            # Calculate the update and reset gate inputs without normalization.
            zr = self.Wh(h_prev) + self.Wx(x)

            # Split the combined gates into update and reset gates.
            z, r = zr.chunk(2, dim=-1)

            # Calculate the candidate hidden state.
            candidate = torch.tanh(
                self.W(x)
                + torch.sigmoid(r) * self.U(h_prev)
            )

        # Apply the sigmoid activation to the update gate.
        z = torch.sigmoid(z)

        # Combine the previous hidden state and candidate state.
        h_new = (1 - z) * h_prev + z * candidate

        return h_new

# Step 11 - get_batch
import os
import tempfile
import urllib.request


def load_names_stream():
    """
    Download and process the names dataset into a continuous
    character-level stream.

    Names are separated by '.' characters, including a separator
    before the first name and after the last name.

    Returns:
        tuple:
            data (torch.Tensor): Long tensor containing character indices.
            chars (list): Sorted list of distinct characters.
    """

    # Dataset URL and temporary file location.
    url = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
    filepath = os.path.join(tempfile.gettempdir(), "makemore_names.txt")

    # Download the dataset only if it has not already been saved.
    if not os.path.exists(filepath):
        urllib.request.urlretrieve(url, filepath)

    # Read the saved dataset and split it into individual names.
    with open(filepath, "r", encoding="utf-8") as file:
        names = file.read().split()

    # Join all names into one continuous stream.
    # Add a separator before the first name and after the last name.
    text = "." + ".".join(names) + "."

    # Build a sorted vocabulary of distinct characters.
    chars = sorted(set(text))

    # Create a character-to-index mapping.
    char_to_idx = {ch: i for i, ch in enumerate(chars)}

    # Convert the complete text stream into character indices.
    data = torch.tensor(
        [char_to_idx[ch] for ch in text],
        dtype=torch.long
    )

    return data, chars


def get_batch(data, batch_size, T, generator):
    """
    Extract random windows from the character stream and create
    their corresponding next-character targets.

    Args:
        data (torch.Tensor): Long tensor containing character indices.
        batch_size (int): Number of random sequences to generate.
        T (int): Length of each input sequence.
        generator (torch.Generator): Random number generator.

    Returns:
        tuple:
            x (torch.Tensor): Input sequences of shape (batch_size, T).
            y (torch.Tensor): Target sequences of shape (batch_size, T).
    """

    # Validate the input sequence length.
    if T <= 0 or T >= len(data):
        raise ValueError("T must be greater than 0 and smaller than len(data).")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    # Draw random starting positions for each sequence.
    ix = torch.randint(
        0,
        len(data) - T,
        (batch_size,),
        generator=generator
    )

    # Generate indices for each sequence window.
    offsets = torch.arange(T)
    indices = ix.unsqueeze(1) + offsets.unsqueeze(0)

    # Extract input sequences and targets shifted by one character.
    x = data[indices]
    y = data[indices + 1]

    return x, y

# Step 12 - CharRNN
class CharRNN(nn.Module):
    def __init__(self, vocab_size, cell, emb_dim=16):
        """
        Initialize a character-level recurrent language model.

        Args:
            vocab_size (int): Number of unique characters in the vocabulary.
            cell: Recurrent cell with hidden_size and input size emb_dim.
            emb_dim (int): Dimension of character embeddings.
        """
        super().__init__()

        # Convert character indices into dense embedding vectors.
        self.emb = nn.Embedding(vocab_size, emb_dim)

        # Store the recurrent cell.
        self.cell = cell

        # Project hidden states into vocabulary-sized output logits.
        self.out = nn.Linear(cell.hidden_size, vocab_size)

    def forward(self, ids):
        """
        Process character sequences and predict the next character.

        Args:
            ids (torch.Tensor): Character indices of shape (B, T).

        Returns:
            torch.Tensor: Next-character prediction logits
                          of shape (B, T, vocab_size).
        """

        # Convert character indices into embeddings.
        x = self.emb(ids)

        # Unroll the recurrent cell over the embedded sequences.
        states, _ = unroll(self.cell, x)

        # Convert every hidden state into vocabulary-sized logits.
        logits = self.out(states)

        return logits

# Step 13 - train_lm
import torch.nn.functional as F


def train_lm(model, data, steps, batch_size=8, T=32, lr=3e-3, seed=0):
    """
    Train a character-level language model using Adam and
    next-character cross-entropy.

    Args:
        model: Character-level recurrent language model (CharRNN).
        data (torch.Tensor): Character-index stream.
        steps (int): Number of training iterations.
        batch_size (int): Number of sequences per batch.
        T (int): Length of each input sequence.
        lr (float): Adam learning rate.
        seed (int): Random seed for reproducible batch sampling.

    Returns:
        list: Training loss values as Python floats, one per step.
    """

    # Create a seeded random generator for reproducible batch sampling.
    g = torch.Generator().manual_seed(seed)

    # Initialize the Adam optimizer.
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Set the model to training mode.
    model.train()

    # Store the training losses.
    losses = []

    for _ in range(steps):

        # Generate a batch of input sequences and next-character targets.
        x, y = get_batch(data, batch_size, T, g)

        # Forward pass: calculate next-character prediction logits.
        logits = model(x)

        # Calculate cross-entropy loss over all batch and time positions.
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        # Clear previously accumulated gradients.
        optimizer.zero_grad()

        # Backpropagate the loss.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        # Record the loss as a Python float.
        losses.append(loss.item())

    return losses

# Step 14 - compare_init_scales
import math


def compare_init_scales(data, vocab_size, scales, steps, hidden=64, seed=0):
    """
    Compare plain and layer-normalized RNN language models
    under different recurrent weight initialization scales.

    Both models start from the same initialization for each scale.

    Args:
        data (torch.Tensor): Character-index stream.
        vocab_size (int): Number of unique characters.
        scales (iterable): Recurrent weight scaling factors.
        steps (int): Number of training steps.
        hidden (int): Hidden-state dimension.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: Dictionary containing the mean of the last
              min(50, steps) training losses for each model
              and initialization scale.
    """

    if steps <= 0:
        raise ValueError("steps must be greater than zero.")

    results = {}

    # Test every initialization scale.
    for scale in scales:

        # Train plain and layer-normalized RNNs in the specified order.
        for ln in (False, True):

            # Reset the random seed for identical initialization.
            torch.manual_seed(seed)

            # Initialize the recurrent cell.
            cell = RNNCell(16, hidden, ln=ln)

            # Create a reproducible generator for recurrent weights.
            g = torch.Generator().manual_seed(seed + 1)

            # Scale the hidden-to-hidden weights.
            with torch.no_grad():
                cell.Whh.weight.copy_(
                    torch.randn(hidden, hidden, generator=g)
                    * scale / math.sqrt(hidden)
                )

            # Initialize the character-level language model.
            model = CharRNN(vocab_size, cell)

            # Train the model using the existing training function.
            losses = train_lm(
                model,
                data,
                steps,
                seed=seed
            )

            # Calculate the mean of the last min(50, steps) losses.
            window = min(50, steps)
            mean_loss = sum(losses[-window:]) / window

            # Store the result using the required dictionary key.
            model_name = "layer norm" if ln else "plain"
            results[(model_name, scale)] = float(mean_loss)

    return results

