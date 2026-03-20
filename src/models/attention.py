"""A6: SE-CNN (Squeeze-and-Excitation) and A7: CBAM-CNN."""

import torch
import torch.nn as nn


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation block for 1D feature maps."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).unsqueeze(-1)
        return x * scale


class SECNN(nn.Module):
    """
    A6: SE-CNN.

    Architecture:
        Input (700, 1)
        -> [Conv1D(f, k=11) -> SE-Block -> BN -> ReLU -> AvgPool(2)] x3  (f: 32,64,128)
        -> Flatten -> FC(256) -> ReLU -> Dropout(0.5)
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 filters: list = None, kernel_size: int = 11,
                 pool_size: int = 2, se_reduction: int = 16,
                 fc_units: int = 256, dropout: float = 0.5):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128]

        conv_blocks = []
        in_channels = 1
        length = input_length
        for f in filters:
            conv_blocks.append(_SEConvBlock(in_channels, f, kernel_size, se_reduction, pool_size))
            in_channels = f
            length = length // pool_size

        self.features = nn.Sequential(*conv_blocks)
        flat_size = in_channels * length

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _to_channels_first(x)
        x = self.features(x)
        return self.classifier(x)


class _SEConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, reduction, pool_size):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.se = SEBlock1D(out_channels, reduction)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool1d(pool_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.pool(x)


# ---------------------------------------------------------------------------
# CBAM
# ---------------------------------------------------------------------------

class ChannelAttention1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=-1)
        max_ = x.amax(dim=-1)
        attn = torch.sigmoid(self.fc(avg) + self.fc(max_))
        return x * attn.unsqueeze(-1)


class SpatialAttention1D(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        max_ = x.amax(dim=1, keepdim=True)
        combined = torch.cat([avg, max_], dim=1)
        attn = torch.sigmoid(self.conv(combined))
        return x * attn


class CBAMBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention1D(channels, reduction)
        self.spatial_attn = SpatialAttention1D(spatial_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        return self.spatial_attn(x)


class CBAMCNN(nn.Module):
    """
    A7: CBAM-CNN.

    Architecture:
        Input (700, 1)
        -> [Conv1D(f, k=11) -> CBAM -> BN -> ReLU -> AvgPool(2)] x3  (f: 32,64,128)
        -> Flatten -> FC(256) -> ReLU -> Dropout(0.5)
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 filters: list = None, kernel_size: int = 11,
                 pool_size: int = 2, fc_units: int = 256, dropout: float = 0.5):
        super().__init__()
        if filters is None:
            filters = [32, 64, 128]

        conv_blocks = []
        in_channels = 1
        length = input_length
        for f in filters:
            conv_blocks.append(_CBAMConvBlock(in_channels, f, kernel_size, pool_size))
            in_channels = f
            length = length // pool_size

        self.features = nn.Sequential(*conv_blocks)
        flat_size = in_channels * length

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_size, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _to_channels_first(x)
        x = self.features(x)
        return self.classifier(x)


class _CBAMConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_size):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size,
                              padding=kernel_size // 2)
        self.cbam = CBAMBlock1D(out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool1d(pool_size)

    def forward(self, x):
        x = self.conv(x)
        x = self.cbam(x)
        x = self.bn(x)
        x = self.relu(x)
        return self.pool(x)


def _to_channels_first(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        return x.unsqueeze(1)
    if x.dim() == 3 and x.shape[-1] == 1:
        return x.permute(0, 2, 1)
    return x
