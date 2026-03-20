"""Visualization utilities for SCA evaluation results."""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


ARCH_NAMES = {
    "mlp5": "MLP-5",
    "vgg_cnn": "VGG-CNN",
    "zaid_cnn": "Zaid-CNN",
    "resnet18": "ResNet-18",
    "inception_sca": "InceptionNet",
    "se_cnn": "SE-CNN",
    "cbam_cnn": "CBAM-CNN",
    "lstm_sca": "LSTM-SCA",
    "transformer_enc": "Transformer",
    "cnn_transformer": "CNN-Trans",
}


def plot_ge_curves(
    ge_results: dict,
    title: str = "Guessing Entropy",
    save_path: Optional[str] = None,
    max_traces: int = 1000,
) -> plt.Figure:
    """
    Plot GE curves for multiple architectures.

    Args:
        ge_results: {arch_name: {"ge_mean": array, "ge_std": array}}
        title: Plot title.
        save_path: If given, save figure to this path.
        max_traces: X-axis limit.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    for arch, data in ge_results.items():
        ge_mean = data["ge_mean"][:max_traces]
        ge_std = data.get("ge_std")
        n = np.arange(1, len(ge_mean) + 1)
        label = ARCH_NAMES.get(arch, arch)
        line, = ax.plot(n, ge_mean, label=label)
        if ge_std is not None:
            ax.fill_between(n, ge_mean - ge_std[:max_traces],
                            ge_mean + ge_std[:max_traces],
                            alpha=0.15, color=line.get_color())

    ax.axhline(y=0.5, color="black", linestyle="--", linewidth=0.8, label="GE=0.5 threshold")
    ax.set_xlabel("Number of Attack Traces")
    ax.set_ylabel("Guessing Entropy (bits)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(1, max_traces)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_sr_curves(
    sr_results: dict,
    title: str = "Success Rate",
    save_path: Optional[str] = None,
    max_traces: int = 1000,
) -> plt.Figure:
    """Plot SR curves for multiple architectures."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for arch, data in sr_results.items():
        sr = data["sr"][:max_traces]
        n = np.arange(1, len(sr) + 1)
        ax.plot(n, sr, label=ARCH_NAMES.get(arch, arch))

    ax.axhline(y=0.9, color="black", linestyle="--", linewidth=0.8, label="SR=0.9")
    ax.set_xlabel("Number of Attack Traces")
    ax.set_ylabel("Success Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(1, max_traces)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_efficiency_frontier(
    summary_df,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Scatter plot: NT0 vs. number of parameters (F4).

    Args:
        summary_df: pandas DataFrame with columns [architecture, nt0, num_params].
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, row in summary_df.iterrows():
        ax.scatter(row["num_params"], row["nt0"], s=80, zorder=3)
        ax.annotate(ARCH_NAMES.get(row["architecture"], row["architecture"]),
                    (row["num_params"], row["nt0"]),
                    textcoords="offset points", xytext=(5, 3), fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("Number of Trainable Parameters (log scale)")
    ax.set_ylabel("NT₀ (traces to GE < 0.5)")
    ax.set_title("Attack Efficiency Frontier")
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_training_curves(
    history: dict,
    arch_name: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: {"train_losses": [...], "val_losses": [...],
                  "train_accs": [...], "val_accs": [...]}
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = np.arange(1, len(history["train_losses"]) + 1)
    ax1.plot(epochs, history["train_losses"], label="Train")
    ax1.plot(epochs, history["val_losses"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{ARCH_NAMES.get(arch_name, arch_name)} — Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_accs"], label="Train")
    ax2.plot(epochs, history["val_accs"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"{ARCH_NAMES.get(arch_name, arch_name)} — Accuracy")
    ax2.legend()

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_ge_desync(
    ge_by_desync: dict,
    arch_name: str,
    save_path: Optional[str] = None,
    max_traces: int = 1000,
) -> plt.Figure:
    """
    Plot GE curves for a single architecture at different desync levels.

    Args:
        ge_by_desync: {desync_level: {"ge_mean": array}}
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    for desync, data in sorted(ge_by_desync.items()):
        ge_mean = data["ge_mean"][:max_traces]
        n = np.arange(1, len(ge_mean) + 1)
        ax.plot(n, ge_mean, label=f"desync={desync}")

    ax.axhline(y=0.5, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Number of Attack Traces")
    ax.set_ylabel("Guessing Entropy (bits)")
    ax.set_title(f"{ARCH_NAMES.get(arch_name, arch_name)} — Robustness to Desynchronization")
    ax.legend()
    ax.set_xlim(1, max_traces)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def _save_or_show(fig: plt.Figure, save_path: Optional[str]) -> None:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
