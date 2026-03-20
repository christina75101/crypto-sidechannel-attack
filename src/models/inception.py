"""A5: InceptionNet-SCA with multi-scale parallel convolutions."""

import torch
import torch.nn as nn


class InceptionModule1D(nn.Module):
    """
    Inception module with four branches:
        Branch1: Conv1D(c, k=1)
        Branch2: Conv1D(c, k=3)
        Branch3: Conv1D(c, k=5)
        Branch4: MaxPool(3) -> Conv1D(c, k=1)
    Output channels: 4 * c
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.branch1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)
        self.branch2 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.branch3 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.branch4_pool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.branch4_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4_conv(self.branch4_pool(x))
        return torch.cat([b1, b2, b3, b4], dim=1)


class InceptionNetSCA(nn.Module):
    """
    A5: InceptionNet-SCA.

    Architecture:
        Input (700, 1)
        -> InceptionModule(32) -> AvgPool(2)   [out: 4*32=128 channels]
        -> InceptionModule(64) -> AvgPool(2)   [out: 4*64=256 channels]
        -> InceptionModule(128) -> AvgPool(2)  [out: 4*128=512 channels]
        -> Flatten -> FC(256) -> ReLU -> Dropout(0.5)
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 inception_filters: list = None, pool_size: int = 2,
                 fc_units: int = 256, dropout: float = 0.5):
        super().__init__()
        if inception_filters is None:
            inception_filters = [32, 64, 128]

        modules = []
        in_channels = 1
        length = input_length
        for f in inception_filters:
            modules.append(InceptionModule1D(in_channels, f))
            modules.append(nn.ReLU(inplace=True))
            modules.append(nn.AvgPool1d(pool_size))
            in_channels = 4 * f
            length = length // pool_size

        self.features = nn.Sequential(*modules)
        flat_size = in_channels * length

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() == 3 and x.shape[-1] == 1:
            x = x.permute(0, 2, 1)
        x = self.features(x)
        return self.classifier(x)
