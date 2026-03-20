"""A2: VGG-CNN (ASCAD reference) and A3: Zaid-CNN (efficient)."""

import torch
import torch.nn as nn


class VGGCNN(nn.Module):
    """
    A2: VGG-style CNN — ASCAD reference model.

    Architecture:
        Input (700, 1)
        -> [Conv1D(f, k=11) -> BN -> ReLU -> AvgPool(2)] x5  (filters: 64,128,256,512,512)
        -> Flatten
        -> FC(4096) -> ReLU -> Dropout(0.5)
        -> FC(4096) -> ReLU -> Dropout(0.5)
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 filters: list = None, kernel_size: int = 11,
                 pool_size: int = 2, fc_units: int = 4096, dropout: float = 0.5):
        super().__init__()
        if filters is None:
            filters = [64, 128, 256, 512, 512]

        conv_layers = []
        in_channels = 1
        length = input_length
        for f in filters:
            conv_layers += [
                nn.Conv1d(in_channels, f, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(f),
                nn.ReLU(),
                nn.AvgPool1d(pool_size),
            ]
            in_channels = f
            length = length // pool_size

        self.features = nn.Sequential(*conv_layers)
        flat_size = in_channels * length

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, length) or (N, length, 1)
        x = _ensure_channels_first(x)
        x = self.features(x)
        return self.classifier(x)


class ZaidCNN(nn.Module):
    """
    A3: Efficient CNN from Zaid et al.

    Architecture:
        Input (700, 1)
        -> Conv1D(4,  k=1,  s=1) -> BN -> SELU -> AvgPool(2)
        -> Conv1D(8,  k=25, s=1) -> BN -> SELU -> AvgPool(4)
        -> Conv1D(16, k=3,  s=1) -> BN -> SELU -> AvgPool(4)
        -> Flatten
        -> FC(15) -> SELU -> FC(10) -> SELU -> FC(10) -> SELU
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(1, 4, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(4),
            nn.SELU(),
            nn.AvgPool1d(2),

            nn.Conv1d(4, 8, kernel_size=25, stride=1, padding=12),
            nn.BatchNorm1d(8),
            nn.SELU(),
            nn.AvgPool1d(4),

            nn.Conv1d(8, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(16),
            nn.SELU(),
            nn.AvgPool1d(4),
        )

        # Compute flattened size
        length = input_length // 2 // 4 // 4
        flat_size = 16 * length

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, 15),
            nn.SELU(),
            nn.Linear(15, 10),
            nn.SELU(),
            nn.Linear(10, 10),
            nn.SELU(),
            nn.Linear(10, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _ensure_channels_first(x)
        x = self.features(x)
        return self.classifier(x)


def _ensure_channels_first(x: torch.Tensor) -> torch.Tensor:
    """Convert (N, L) or (N, L, 1) to (N, 1, L)."""
    if x.dim() == 2:
        return x.unsqueeze(1)
    if x.dim() == 3 and x.shape[-1] == 1:
        return x.permute(0, 2, 1)
    return x
