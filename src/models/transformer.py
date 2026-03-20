"""A9: Transformer-Encoder for side-channel traces."""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerEncoderSCA(nn.Module):
    """
    A9: Transformer-Encoder.

    Architecture:
        Input (700, 1)
        -> Linear projection to d_model=64
        -> PositionalEncoding
        -> TransformerEncoderLayer(d_model=64, nhead=4, dim_ff=256) x4
        -> GlobalAvgPool over sequence
        -> FC(128) -> ReLU -> Dropout(0.3)
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 d_model: int = 64, nhead: int = 4, num_layers: int = 4,
                 dim_feedforward: int = 256, dropout: float = 0.3, fc_units: int = 128):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len=input_length, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, fc_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure (N, seq_len, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        elif x.dim() == 3 and x.shape[1] == 1:
            x = x.permute(0, 2, 1)

        x = self.input_proj(x)         # (N, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.encoder(x)            # (N, seq_len, d_model)
        x = x.mean(dim=1)              # GlobalAvgPool over sequence
        return self.classifier(x)
