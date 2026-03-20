"""A8: LSTM-SCA — 2-layer LSTM for side-channel traces."""

import torch
import torch.nn as nn


class LSTMSCA(nn.Module):
    """
    A8: LSTM-SCA.

    Architecture:
        Input (700, 1)  [treated as sequence of 700 time-steps with 1 feature each]
        -> LSTM(128, return_sequences=True)
        -> Dropout(0.3)
        -> LSTM(128, return_sequences=False)  [use last hidden state]
        -> Dropout(0.3)
        -> FC(256) -> ReLU
        -> FC(num_classes)
    """

    def __init__(self, input_length: int = 700, num_classes: int = 256,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3,
                 fc_units: int = 256):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=1, hidden_size=hidden_size,
                             batch_first=True, bidirectional=False)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size,
                             batch_first=True, bidirectional=False)
        self.drop2 = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, fc_units),
            nn.ReLU(),
            nn.Linear(fc_units, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure shape (N, seq_len, 1)
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        elif x.dim() == 3 and x.shape[1] == 1:
            x = x.permute(0, 2, 1)

        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])  # last time step
        return self.classifier(out)
