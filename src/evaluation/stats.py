"""Statistical analysis: Friedman test, Nemenyi post-hoc, Cliff's delta."""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from .metrics import cliffs_delta_fast


def statistical_comparison(results_df: pd.DataFrame, metric: str = "nt0") -> tuple:
    """
    Non-parametric comparison of multiple architectures across datasets.

    Args:
        results_df: DataFrame with columns [architecture, dataset, seed, nt0, ...]
        metric: Column name to compare.

    Returns:
        (friedman_stat, p_value, posthoc_matrix_or_None)
    """
    pivot = results_df.pivot_table(
        values=metric,
        index="dataset",
        columns="architecture",
        aggfunc="mean",
    )

    cols = [pivot[col].values for col in pivot.columns]
    stat, p_value = friedmanchisquare(*cols)

    posthoc = None
    if p_value < 0.05:
        try:
            from scikit_posthocs import posthoc_nemenyi_friedman
            posthoc = posthoc_nemenyi_friedman(pivot.values.T)
            posthoc.index = pivot.columns
            posthoc.columns = pivot.columns
        except ImportError:
            pass

    return stat, p_value, posthoc


def pairwise_effect_sizes(results_df: pd.DataFrame,
                          metric: str = "nt0") -> pd.DataFrame:
    """
    Compute Cliff's delta effect size between every pair of architectures.

    Returns:
        DataFrame (architectures x architectures) of Cliff's delta values.
    """
    archs = results_df["architecture"].unique()
    matrix = pd.DataFrame(index=archs, columns=archs, dtype=float)

    for a1 in archs:
        for a2 in archs:
            x = results_df.loc[results_df["architecture"] == a1, metric].values
            y = results_df.loc[results_df["architecture"] == a2, metric].values
            valid = (x != -1) & (y != -1)
            if valid.sum() < 2:
                matrix.loc[a1, a2] = np.nan
            else:
                matrix.loc[a1, a2] = cliffs_delta_fast(x[valid], y[valid])

    return matrix


def summarize_results(results_df: pd.DataFrame, metric: str = "nt0") -> pd.DataFrame:
    """
    Aggregate results: mean ± std and median per (architecture, dataset).
    """
    grp = results_df.groupby(["architecture", "dataset"])[metric]
    return pd.DataFrame({
        "mean": grp.mean(),
        "std": grp.std(),
        "median": grp.median(),
        "min": grp.min(),
        "max": grp.max(),
    }).reset_index()
