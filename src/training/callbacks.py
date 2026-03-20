"""Training callbacks: early stopping and model checkpointing."""

from pathlib import Path

import torch
import torch.nn as nn


class EarlyStopping:
    """Stop training when monitored metric stops improving."""

    def __init__(self, patience: int = 30, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best_value = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if value < self.best_value - self.min_delta:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class ModelCheckpoint:
    """Save the model whenever the monitored metric improves."""

    def __init__(self, checkpoint_path: str):
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.best_value = float("inf")

    def step(self, value: float, model: nn.Module) -> bool:
        if value < self.best_value:
            self.best_value = value
            torch.save(model.state_dict(), self.checkpoint_path)
            return True
        return False

    def load_best(self, model: nn.Module, device: torch.device) -> nn.Module:
        model.load_state_dict(torch.load(self.checkpoint_path, map_location=device))
        return model
