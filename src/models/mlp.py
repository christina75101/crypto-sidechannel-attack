"""A1: MLP-5 baseline architecture."""

import torch
import torch.nn as nn


class MLP5(nn.Module):
    """
    5-layer fully connected network.

    Architecture:
        Input (700) -> [FC(200) -> BN -> ReLU -> Dropout(0.3)] x5 -> FC(num_classes) -> Softmax
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 hidden_units: int = 200, dropout: float = 0.3):
        super().__init__()

        layers = []
        in_features = input_length
        for _ in range(5):
            layers += [
                nn.Linear(in_features, hidden_units),
                nn.BatchNorm1d(hidden_units),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_features = hidden_units

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_units, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, input_length) or (N, input_length, 1)
        if x.dim() == 3:
            x = x.squeeze(-1)
        x = self.features(x)
        return self.classifier(x)
