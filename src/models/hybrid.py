"""A10: CNN-Transformer hybrid — CNN feature extraction followed by Transformer."""

import torch
import torch.nn as nn

from .transformer import PositionalEncoding


class CNNTransformer(nn.Module):
    """
    A10: CNN-Transformer Hybrid.

    Architecture:
        Input (700, 1)
        -> Conv1D(32, k=11) -> BN -> ReLU -> AvgPool(2)   output: (32, 350)
        -> Conv1D(64, k=11) -> BN -> ReLU -> AvgPool(2)   output: (64, 175)
        -> Reshape: (175, 64)  == (seq_len, d_model)
        -> PositionalEncoding
        -> TransformerEncoderLayer(d_model=64, nhead=4) x2
        -> GlobalAvgPool over sequence
        -> FC(128) -> ReLU
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 cnn_filters: list = None, kernel_size: int = 11,
                 pool_size: int = 2, d_model: int = 64, nhead: int = 4,
                 num_transformer_layers: int = 2, dropout: float = 0.1,
                 fc_units: int = 128):
        super().__init__()
        if cnn_filters is None:
            cnn_filters = [32, 64]

        assert cnn_filters[-1] == d_model, (
            f"Last CNN filter count ({cnn_filters[-1]}) must equal d_model ({d_model}) "
            "so the feature map can be directly fed as token embeddings."
        )

        conv_layers = []
        in_channels = 1
        seq_len = input_length
        for f in cnn_filters:
            conv_layers += [
                nn.Conv1d(in_channels, f, kernel_size=kernel_size,
                          padding=kernel_size // 2),
                nn.BatchNorm1d(f),
                nn.ReLU(inplace=True),
                nn.AvgPool1d(pool_size),
            ]
            in_channels = f
            seq_len = seq_len // pool_size

        self.cnn = nn.Sequential(*conv_layers)

        self.pos_enc = PositionalEncoding(d_model=d_model, max_len=seq_len, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, fc_units),
            nn.ReLU(),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN expects (N, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() == 3 and x.shape[-1] == 1:
            x = x.permute(0, 2, 1)

        x = self.cnn(x)                  # (N, d_model, seq_len)
        x = x.permute(0, 2, 1)          # (N, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)          # (N, seq_len, d_model)
        x = x.mean(dim=1)               # GlobalAvgPool
        return self.classifier(x)
