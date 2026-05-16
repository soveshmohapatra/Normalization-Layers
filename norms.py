"""
Four Normalization Layers from Scratch — Pure PyTorch
======================================================
Side-by-side implementations of:
    BatchNorm1d  -- normalizes over the BATCH dimension
    LayerNorm    -- normalizes over the FEATURE dimension (per sample)
    RMSNorm      -- LayerNorm without the mean subtraction
    GroupNorm    -- normalizes within groups of channels (per sample)

Reading these in one file makes the family obvious. The differences are:
    - Which axes are reduced over
    - Whether the mean is subtracted (LayerNorm) or only the variance scaled (RMSNorm)
    - Whether running statistics are tracked (BatchNorm yes, others no)
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
class BatchNorm1d(nn.Module):
    """
    Normalises across the batch dimension, per feature.

        For each feature j:  y_j = (x_j - mean_batch) / sqrt(var_batch + eps)
                              y_j = gamma_j * y_j + beta_j

    Tracks running mean and variance during training for use at eval time.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.eps = eps
        self.momentum = momentum
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        # Running stats (no gradient)
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            mean = x.mean(dim=0)
            var = x.var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(1 - self.momentum).add_(self.momentum * mean)
                self.running_var.mul_(1 - self.momentum).add_(self.momentum * var)
        else:
            mean, var = self.running_mean, self.running_var
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


# ---------------------------------------------------------------------------
class LayerNorm(nn.Module):
    """
    Normalises across the feature dimension, per sample.

        For each sample i:  y_i = (x_i - mean_features) / sqrt(var_features + eps)
                            y_i = gamma * y_i + beta

    Independent of batch size — used in Transformers because batch sizes
    vary widely and BatchNorm's batch-dependent statistics are problematic.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """
    Zhang & Sennrich, 2019. LayerNorm with the mean subtraction removed.

        rms(x) = sqrt(mean(x²) + eps)
        y = gamma * x / rms(x)

    The mean-subtraction step in LayerNorm is *load-bearing for nothing* —
    Llama, Mistral, and most modern open LLMs dropped it. RMSNorm has
    one fewer reduce and one less add per token; on a 70B model that is
    a real number of FLOPs and a real fraction of memory bandwidth.

    No additive bias either; one learnable parameter per feature.
    """

    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * x / rms


# ---------------------------------------------------------------------------
class GroupNorm(nn.Module):
    """
    Wu & He, 2018. Splits the feature dimension into G groups and
    normalises within each group, per sample.

        Reshape (B, C) -> (B, G, C/G)
        Normalise across the C/G axis
        Reshape back

    Standard for image diffusion models and small-batch vision tasks
    because it is batch-size-independent like LayerNorm but more
    expressive (mixes across a fraction of features rather than all of them).
    """

    def __init__(self, num_features: int, num_groups: int = 8, eps: float = 1e-5):
        super().__init__()
        assert num_features % num_groups == 0
        self.num_groups = num_groups
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape
        x = x.view(B, self.num_groups, C // self.num_groups)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x_hat = (x - mean) / torch.sqrt(var + self.eps)
        x_hat = x_hat.view(B, C)
        return self.gamma * x_hat + self.beta


# ---------------------------------------------------------------------------
class Identity(nn.Module):
    """No normalisation — for the baseline."""

    def __init__(self, _num_features: int):
        super().__init__()

    def forward(self, x):
        return x


NORM_LAYERS = {
    "None":      Identity,
    "BatchNorm": BatchNorm1d,
    "LayerNorm": LayerNorm,
    "RMSNorm":   RMSNorm,
    "GroupNorm": lambda C: GroupNorm(C, num_groups=8),
}
