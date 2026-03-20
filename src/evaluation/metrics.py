"""SCA evaluation metrics: GE, SR, NT0."""

import numpy as np


def compute_NT0(ge_curve: np.ndarray, threshold: float = 0.5) -> int:
    """
    Find minimum number of traces where GE stays below threshold for 50 consecutive values.

    Args:
        ge_curve: Array of mean GE values indexed by number of traces (0-based).
        threshold: GE threshold (default 0.5 ≈ rank < 2).

    Returns:
        NT0: 1-based trace count, or -1 if key recovery not achieved.
    """
    window = 50
    for n in range(len(ge_curve)):
        end = min(n + window, len(ge_curve))
        if np.all(ge_curve[n:end] < threshold):
            return n + 1
    return -1


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """
    Cliff's delta non-parametric effect size.

    Interpretation:
        |d| < 0.147 : negligible
        |d| < 0.330 : small
        |d| < 0.474 : medium
        |d| >= 0.474: large
    """
    dominance = 0
    for xi in x:
        for yi in y:
            if xi > yi:
                dominance += 1
            elif xi < yi:
                dominance -= 1
    return dominance / (len(x) * len(y))


def cliffs_delta_fast(x: np.ndarray, y: np.ndarray) -> float:
    """Vectorised Cliff's delta (faster for large arrays)."""
    x = np.asarray(x)
    y = np.asarray(y)
    dominance = np.sum(x[:, None] > y[None, :]) - np.sum(x[:, None] < y[None, :])
    return dominance / (len(x) * len(y))
