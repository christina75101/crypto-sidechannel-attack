"""Standard training loop for all architectures."""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .callbacks import EarlyStopping, ModelCheckpoint
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingConfig:
    lr: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 200
    early_stopping_patience: int = 30
    scheduler_factor: float = 0.5
    scheduler_patience: int = 10
    label_smoothing: float = 0.1
    checkpoint_dir: str = "checkpoints"
    run_name: str = "run"
    device: str = "cuda"


@dataclass
class TrainingResult:
    train_losses: list = field(default_factory=list)
    val_losses: list = field(default_factory=list)
    train_accs: list = field(default_factory=list)
    val_accs: list = field(default_factory=list)
    best_val_loss: float = float("inf")
    epochs_trained: int = 0
    training_time: float = 0.0


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
) -> TrainingResult:
    """
    Standard training loop: Adam + ReduceLROnPlateau + EarlyStopping.

    Returns the model loaded with the best checkpoint weights.
    """
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = Adam(model.parameters(), lr=config.lr, betas=(0.9, 0.999))
    scheduler = ReduceLROnPlateau(optimizer, factor=config.scheduler_factor,
                                   patience=config.scheduler_patience, verbose=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    checkpoint_path = Path(config.checkpoint_dir) / f"{config.run_name}_best.pt"
    early_stop = EarlyStopping(patience=config.early_stopping_patience)
    checkpointer = ModelCheckpoint(str(checkpoint_path))

    result = TrainingResult()
    t_start = time.time()

    for epoch in range(1, config.max_epochs + 1):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for traces, labels in train_loader:
            traces, labels = traces.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(traces)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(labels)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += len(labels)

        train_loss /= train_total
        train_acc = train_correct / train_total

        # Validation
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        result.train_losses.append(train_loss)
        result.val_losses.append(val_loss)
        result.train_accs.append(train_acc)
        result.val_accs.append(val_acc)

        improved = checkpointer.step(val_loss, model)
        if improved:
            result.best_val_loss = val_loss

        if epoch % 10 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"Epoch {epoch:3d} | train_loss={train_loss:.4f} acc={train_acc:.3f} "
                f"| val_loss={val_loss:.4f} acc={val_acc:.3f} | lr={lr:.2e}"
            )

        if early_stop.step(val_loss):
            logger.info(f"Early stopping at epoch {epoch}")
            break

    result.epochs_trained = epoch
    result.training_time = time.time() - t_start

    # Restore best weights
    checkpointer.load_best(model, device)
    return result


def _evaluate(model: nn.Module, loader: DataLoader,
               criterion: nn.Module, device: torch.device) -> tuple:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for traces, labels in loader:
            traces, labels = traces.to(device), labels.to(device)
            outputs = model(traces)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
    return total_loss / total, correct / total
