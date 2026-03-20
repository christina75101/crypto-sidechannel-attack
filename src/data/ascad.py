"""ASCAD dataset loaders (ASCAD-F, ASCAD-V, ASCAD-V2)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .preprocessing import preprocess_traces, apply_desync, compute_labels, num_classes_for_model


@dataclass
class SCADataset:
    """Container for a split of an SCA dataset."""
    traces: np.ndarray          # (N, samples)
    plaintexts: np.ndarray      # (N, 16)
    key: np.ndarray             # (16,) for fixed-key datasets; (N, 16) for variable-key
    labels: np.ndarray          # (N,)


class TorchSCADataset(Dataset):
    def __init__(self, traces: np.ndarray, labels: np.ndarray):
        self.traces = torch.from_numpy(traces).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.traces[idx], self.labels[idx]


def load_ascad(
    h5_path: str,
    target_byte: int = 2,
    leakage_model: str = "identity",
    desync: int = 0,
    profiling_n: Optional[int] = None,
    attack_n: Optional[int] = None,
    variable_key: bool = False,
    rng_seed: int = 42,
) -> tuple:
    """
    Load an ASCAD HDF5 file and return (profiling, validation, attack) SCADataset objects.

    Expected HDF5 structure:
        /Profiling_traces/traces        float32 (N, samples)
        /Profiling_traces/metadata      structured array with 'plaintext', 'key' fields
        /Attack_traces/traces           float32 (M, samples)
        /Attack_traces/metadata         structured array with 'plaintext', 'key' fields

    Args:
        h5_path: Path to the .h5 file.
        target_byte: Index of the AES key byte to attack.
        leakage_model: 'identity' or 'hamming_weight'.
        desync: Maximum random shift to apply (0 = no desync).
        profiling_n: Limit profiling traces (None = use all).
        attack_n: Limit attack traces (None = use all).
        variable_key: If True, key differs per trace (use per-trace key).
        rng_seed: Seed for desync RNG.

    Returns:
        (train_dataset, val_dataset, attack_dataset, fit_stats)
        fit_stats = (mean, std) computed on profiling traces for inference normalization
    """
    rng = np.random.default_rng(rng_seed)
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"ASCAD file not found: {h5_path}")

    with h5py.File(path, "r") as f:
        prof_traces = f["Profiling_traces/traces"][:]
        prof_meta = f["Profiling_traces/metadata"][:]
        atk_traces = f["Attack_traces/traces"][:]
        atk_meta = f["Attack_traces/metadata"][:]

    # Slice if requested
    if profiling_n is not None:
        prof_traces = prof_traces[:profiling_n]
        prof_meta = prof_meta[:profiling_n]
    if attack_n is not None:
        atk_traces = atk_traces[:attack_n]
        atk_meta = atk_meta[:attack_n]

    # Extract plaintexts and keys
    prof_pt = np.array([m["plaintext"] for m in prof_meta], dtype=np.uint8)
    atk_pt = np.array([m["plaintext"] for m in atk_meta], dtype=np.uint8)

    if variable_key:
        prof_key_byte = np.array([m["key"][target_byte] for m in prof_meta], dtype=np.uint8)
        atk_key = np.array([m["key"] for m in atk_meta], dtype=np.uint8)
        atk_correct_key = atk_key[0, target_byte]  # first trace key (all same for attack set)
    else:
        prof_key_byte = prof_meta[0]["key"][target_byte]
        atk_key = atk_meta[0]["key"]
        atk_correct_key = int(atk_key[target_byte])

    # Compute labels
    if variable_key:
        prof_labels = np.array([
            _sbox_label(prof_pt[i, target_byte], int(k), leakage_model)
            for i, k in enumerate(prof_key_byte)
        ], dtype=np.int64)
    else:
        prof_labels = compute_labels(prof_pt, target_byte, int(prof_key_byte), leakage_model)

    atk_labels = compute_labels(atk_pt, target_byte, atk_correct_key, leakage_model)

    # Validation split (last 10% of profiling)
    val_split = int(0.9 * len(prof_traces))
    val_traces = prof_traces[val_split:]
    val_pt = prof_pt[val_split:]
    val_labels = prof_labels[val_split:]
    prof_traces = prof_traces[:val_split]
    prof_pt = prof_pt[:val_split]
    prof_labels = prof_labels[:val_split]

    # Standardize (fit on profiling, apply to all)
    prof_traces, fit_stats = preprocess_traces(prof_traces)
    val_traces, _ = preprocess_traces(val_traces, fit_stats)
    atk_traces, _ = preprocess_traces(atk_traces, fit_stats)

    # Desynchronization on profiling/validation (not attack — attack uses clean traces)
    if desync > 0:
        prof_traces = apply_desync(prof_traces, desync, rng)
        val_traces = apply_desync(val_traces, desync, rng)

    train_ds = SCADataset(prof_traces, prof_pt, _extract_key(prof_meta[0], variable_key), prof_labels)
    val_ds = SCADataset(val_traces, val_pt, _extract_key(atk_meta[0], variable_key), val_labels)
    atk_ds = SCADataset(atk_traces, atk_pt, atk_meta[0]["key"] if not variable_key else atk_key,
                        atk_labels)

    return train_ds, val_ds, atk_ds, fit_stats


def _extract_key(meta_row, variable_key: bool) -> np.ndarray:
    return meta_row["key"]


def _sbox_label(pt_byte: int, key_byte: int, leakage_model: str) -> int:
    from .preprocessing import AES_SBOX, HW_TABLE
    iv = AES_SBOX[pt_byte ^ key_byte]
    return int(iv) if leakage_model == "identity" else int(HW_TABLE[iv])


def make_loaders(
    train_ds: SCADataset,
    val_ds: SCADataset,
    batch_size: int = 256,
    num_workers: int = 4,
) -> tuple:
    train_loader = DataLoader(
        TorchSCADataset(train_ds.traces, train_ds.labels),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        TorchSCADataset(val_ds.traces, val_ds.labels),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader
