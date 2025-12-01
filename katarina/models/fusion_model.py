"""
FusionModel — Tiny MLP Classifier for MiniKatarina
--------------------------------------------------

Inputs:
    x ∈ R^(input_dim)
        = [graph_embedding (384) ; text_embedding (384)]

Architecture:
    Linear(input_dim → hidden)
    ReLU
    LayerNorm
    Dropout(0.1)
    Linear(hidden → num_classes)

This minimal architecture is intentionally chosen
to be fast, robust on small datasets, and easy to train.
"""

import torch
import torch.nn as nn


class FusionModel(nn.Module):
    """
    Tiny feed-forward classifier used in the MiniKatarina fusion pipeline.
    """

    def __init__(self, input_dim: int, hidden: int = 128, num_classes: int = 10):
        super().__init__()

        self.input_dim = input_dim
        self.hidden = hidden
        self.num_classes = num_classes

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.LayerNorm(hidden),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Tensor of shape [B, input_dim]

        Returns:
            Tensor of shape [B, num_classes] = logits
        """
        return self.net(x)

