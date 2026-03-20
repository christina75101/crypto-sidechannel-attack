"""Side-channel attack evaluation: key rank, GE, SR."""

import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.preprocessing import AES_SBOX, HW_TABLE
from .metrics import compute_NT0


TARGET_BYTE = 2  # default; overridden per experiment


def compute_key_rank(
    model: nn.Module,
    attack_traces: np.ndarray,
    attack_plaintexts: np.ndarray,
    correct_key_byte: int,
    target_byte: int = TARGET_BYTE,
    leakage_model: str = "identity",
    device: Optional[torch.device] = None,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Compute key rank for increasing numbers of attack traces.

    Args:
        model: Trained model returning logits.
        attack_traces: (N, samples) float32 numpy array.
        attack_plaintexts: (N, 16) uint8 numpy array.
        correct_key_byte: The true key byte value.
        target_byte: Index of the target key byte.
        leakage_model: 'identity' or 'hamming_weight'.
        device: Inference device.
        batch_size: Batch size for inference.

    Returns:
        ranks: (N,) array — rank of correct key after each trace.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model.to(device)

    # Batch inference — get log-softmax outputs
    log_probs_all = _batch_predict(model, attack_traces, device, batch_size)  # (N, num_classes)

    num_traces = len(attack_traces)
    key_scores = np.zeros(256, dtype=np.float64)
    ranks = np.empty(num_traces, dtype=np.int32)

    for n in range(num_traces):
        pt_byte = int(attack_plaintexts[n, target_byte])
        log_p = log_probs_all[n]

        for key_cand in range(256):
            iv = int(AES_SBOX[pt_byte ^ key_cand])
            if leakage_model == "identity":
                class_idx = iv
            else:
                class_idx = int(HW_TABLE[iv])
            key_scores[key_cand] += log_p[class_idx]

        sorted_keys = np.argsort(key_scores)[::-1]
        ranks[n] = int(np.where(sorted_keys == correct_key_byte)[0][0])

    return ranks


def _batch_predict(model: nn.Module, traces: np.ndarray,
                   device: torch.device, batch_size: int) -> np.ndarray:
    """Return log-softmax probabilities for all traces."""
    results = []
    tensor = torch.from_numpy(traces).float()
    for i in range(0, len(traces), batch_size):
        batch = tensor[i: i + batch_size].to(device)
        with torch.no_grad():
            logits = model(batch)
            log_p = F.log_softmax(logits, dim=1).cpu().numpy()
        results.append(log_p)
    return np.vstack(results)


def compute_guessing_entropy(
    model: nn.Module,
    attack_traces: np.ndarray,
    attack_plaintexts: np.ndarray,
    correct_key_byte: int,
    target_byte: int = TARGET_BYTE,
    leakage_model: str = "identity",
    num_experiments: int = 100,
    device: Optional[torch.device] = None,
) -> tuple:
    """
    Compute mean Guessing Entropy over multiple random orderings of attack traces.

    GE(n) = E[log2(rank + 1)] for n attack traces.

    Returns:
        ge_mean: (N,) mean GE
        ge_std:  (N,) std of GE
    """
    rng = np.random.default_rng(seed=0)
    all_ranks = []

    for _ in range(num_experiments):
        idx = rng.permutation(len(attack_traces))
        ranks = compute_key_rank(
            model,
            attack_traces[idx],
            attack_plaintexts[idx],
            correct_key_byte,
            target_byte=target_byte,
            leakage_model=leakage_model,
            device=device,
        )
        all_ranks.append(ranks)

    all_ranks = np.array(all_ranks, dtype=np.float64)
    log_ranks = np.log2(all_ranks + 1)
    return log_ranks.mean(axis=0), log_ranks.std(axis=0)


def compute_success_rate(
    model: nn.Module,
    attack_traces: np.ndarray,
    attack_plaintexts: np.ndarray,
    correct_key_byte: int,
    target_byte: int = TARGET_BYTE,
    leakage_model: str = "identity",
    num_experiments: int = 100,
    max_traces: int = 1000,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    Compute Success Rate SR(n) = P(rank=0 | n traces).

    Returns:
        sr: (max_traces,) array with values in [0, 1]
    """
    rng = np.random.default_rng(seed=0)
    success_count = np.zeros(max_traces, dtype=np.float64)

    for _ in range(num_experiments):
        idx = rng.permutation(len(attack_traces))[:max_traces]
        ranks = compute_key_rank(
            model,
            attack_traces[idx],
            attack_plaintexts[idx],
            correct_key_byte,
            target_byte=target_byte,
            leakage_model=leakage_model,
            device=device,
        )
        # Find first n where rank == 0 and credit all subsequent n
        zero_indices = np.where(ranks == 0)[0]
        if len(zero_indices) > 0:
            first_zero = zero_indices[0]
            success_count[first_zero:] += 1

    return success_count / num_experiments


def evaluate_model(
    model: nn.Module,
    attack_dataset,
    target_byte: int,
    leakage_model: str = "identity",
    num_experiments: int = 100,
    max_attack_traces: int = 1000,
    device: Optional[torch.device] = None,
) -> dict:
    """
    Full evaluation: GE curve, SR curve, NT0, inference time.

    Returns dict with keys: ge_mean, ge_std, sr, nt0, inference_ms_per_trace.
    """
    traces = attack_dataset.traces
    plaintexts = attack_dataset.plaintexts
    key = attack_dataset.key
    correct_key = int(key[target_byte]) if key.ndim == 1 else int(key[0, target_byte])

    # Inference time (single trace)
    t0 = time.perf_counter()
    _ = _batch_predict(model, traces[:100], device or torch.device("cpu"), batch_size=100)
    inference_ms = (time.perf_counter() - t0) / 100 * 1000

    ge_mean, ge_std = compute_guessing_entropy(
        model, traces, plaintexts, correct_key,
        target_byte=target_byte, leakage_model=leakage_model,
        num_experiments=num_experiments, device=device,
    )
    sr = compute_success_rate(
        model, traces, plaintexts, correct_key,
        target_byte=target_byte, leakage_model=leakage_model,
        num_experiments=num_experiments, max_traces=max_attack_traces, device=device,
    )
    nt0 = compute_NT0(ge_mean)

    return {
        "ge_mean": ge_mean,
        "ge_std": ge_std,
        "sr": sr,
        "nt0": nt0,
        "inference_ms_per_trace": inference_ms,
    }
