"""DPA Contest v4 dataset loader."""

from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import h5py
import numpy as np

from .preprocessing import preprocess_traces, apply_desync, compute_labels
from .ascad import SCADataset, TorchSCADataset, make_loaders


def load_dpav4(
    h5_path: str,
    target_byte: int = 0,
    leakage_model: str = "identity",
    desync: int = 0,
    profiling_n: Optional[int] = None,
    attack_n: Optional[int] = None,
    rng_seed: int = 42,
) -> tuple:
    """
    Load the DPA Contest v4 dataset from an HDF5 file.

    Expected HDF5 structure (pre-converted):
        /profiling/traces       float32 (N, 3000)
        /profiling/plaintexts   uint8   (N, 16)
        /profiling/key          uint8   (16,)
        /attack/traces          float32 (M, 3000)
        /attack/plaintexts      uint8   (M, 16)
        /attack/key             uint8   (16,)

    Returns:
        (train_dataset, val_dataset, attack_dataset, fit_stats)
    """
    rng = np.random.default_rng(rng_seed)
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"DPA-v4 file not found: {h5_path}")

    with h5py.File(path, "r") as f:
        prof_traces = f["profiling/traces"][:]
        prof_pt = f["profiling/plaintexts"][:]
        prof_key = f["profiling/key"][:]
        atk_traces = f["attack/traces"][:]
        atk_pt = f["attack/plaintexts"][:]
        atk_key = f["attack/key"][:]

    if profiling_n is not None:
        prof_traces = prof_traces[:profiling_n]
        prof_pt = prof_pt[:profiling_n]
    if attack_n is not None:
        atk_traces = atk_traces[:attack_n]
        atk_pt = atk_pt[:attack_n]

    correct_key = int(prof_key[target_byte])
    atk_correct_key = int(atk_key[target_byte])

    prof_labels = compute_labels(prof_pt, target_byte, correct_key, leakage_model)
    atk_labels = compute_labels(atk_pt, target_byte, atk_correct_key, leakage_model)

    # Validation split
    val_split = int(0.9 * len(prof_traces))
    val_traces = prof_traces[val_split:]
    val_pt = prof_pt[val_split:]
    val_labels = prof_labels[val_split:]
    prof_traces = prof_traces[:val_split]
    prof_pt = prof_pt[:val_split]
    prof_labels = prof_labels[:val_split]

    prof_traces, fit_stats = preprocess_traces(prof_traces)
    val_traces, _ = preprocess_traces(val_traces, fit_stats)
    atk_traces, _ = preprocess_traces(atk_traces, fit_stats)

    if desync > 0:
        prof_traces = apply_desync(prof_traces, desync, rng)
        val_traces = apply_desync(val_traces, desync, rng)

    train_ds = SCADataset(prof_traces, prof_pt, prof_key, prof_labels)
    val_ds = SCADataset(val_traces, val_pt, prof_key, val_labels)
    atk_ds = SCADataset(atk_traces, atk_pt, atk_key, atk_labels)

    return train_ds, val_ds, atk_ds, fit_stats
