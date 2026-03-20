"""
Statistical analysis and figure generation for all phases.

Produces:
    - T3: NT0 results table
    - T4: Training efficiency table
    - T5: Statistical significance matrix
    - F1: GE curves (ASCAD-F desync=0)
    - F2: GE curves by desync level
    - F3: SR curves
    - F4: NT0 vs. parameters scatter
    - F5: Training convergence curves
    - F6: Critical Difference diagram (Nemenyi)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd

from src.evaluation.stats import statistical_comparison, pairwise_effect_sizes, summarize_results
from src.evaluation.visualization import (
    plot_ge_curves, plot_sr_curves, plot_efficiency_frontier, plot_ge_desync,
)
from src.utils import get_logger

logger = get_logger(__name__)


def load_results(json_path: str) -> pd.DataFrame:
    with open(json_path) as f:
        data = json.load(f)
    return pd.DataFrame(data)


def load_ge_curves(results_dir: str, df: pd.DataFrame) -> dict:
    """Load saved GE .npy files, grouped by architecture."""
    ge_by_arch = {}
    for _, row in df.iterrows():
        arch = row["architecture"]
        seed = row["seed"]
        desync = row.get("desync", 0)
        dataset = row.get("dataset", "ascad_f")
        run_name = f"{arch}_{dataset}_d{desync}_s{seed}"
        ge_path = Path(results_dir) / f"{run_name}_ge.npy"
        if ge_path.exists():
            ge = np.load(ge_path)
            if arch not in ge_by_arch:
                ge_by_arch[arch] = []
            ge_by_arch[arch].append(ge)
    # Average over seeds
    return {arch: {"ge_mean": np.mean(curves, axis=0)}
            for arch, curves in ge_by_arch.items()}


def generate_tables(df: pd.DataFrame, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # T3: NT0 across (architecture, dataset) pairs
    t3 = summarize_results(df, metric="nt0")
    t3.to_csv(output_dir / "T3_nt0_results.csv", index=False)
    logger.info(f"T3 saved: {output_dir / 'T3_nt0_results.csv'}")

    # T4: Training efficiency
    efficiency_cols = ["architecture", "dataset", "seed",
                       "training_time_s", "epochs_trained", "num_params",
                       "inference_ms_per_trace"]
    available = [c for c in efficiency_cols if c in df.columns]
    t4 = df[available].groupby(["architecture", "dataset"]).agg(
        training_time_mean=("training_time_s", "mean"),
        epochs_mean=("epochs_trained", "mean"),
        num_params=("num_params", "first"),
        inference_ms=("inference_ms_per_trace", "mean"),
    ).reset_index()
    t4.to_csv(output_dir / "T4_efficiency.csv", index=False)
    logger.info(f"T4 saved: {output_dir / 'T4_efficiency.csv'}")

    # T5: Statistical significance
    stat, p_val, posthoc = statistical_comparison(df, metric="nt0")
    logger.info(f"Friedman test: stat={stat:.3f}, p={p_val:.4f}")
    sig_info = {"friedman_stat": stat, "p_value": p_val}
    with open(output_dir / "T5_friedman.json", "w") as f:
        json.dump(sig_info, f, indent=2)
    if posthoc is not None:
        posthoc.to_csv(output_dir / "T5_posthoc_nemenyi.csv")
        logger.info("T5 Nemenyi matrix saved.")

    # Effect sizes
    effect = pairwise_effect_sizes(df, metric="nt0")
    effect.to_csv(output_dir / "T5_cliffs_delta.csv")
    logger.info("Cliff's delta matrix saved.")


def generate_figures(df: pd.DataFrame, results_dir: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # F1: GE curves ASCAD-F desync=0
    df_f = df[(df["dataset"] == "ascad_f") & (df.get("desync", pd.Series([0]*len(df))) == 0)] \
        if "desync" in df.columns else df[df["dataset"] == "ascad_f"]
    ge_data = load_ge_curves(results_dir, df_f)
    if ge_data:
        plot_ge_curves(ge_data, title="GE Curves — ASCAD-F (desync=0)",
                       save_path=str(output_dir / "F1_ge_ascad_f.png"))

    # F2: GE by desync for best arch
    if "desync" in df.columns:
        best_arch = df.groupby("architecture")["nt0"].median().idxmin()
        ge_desync = {}
        for desync in [0, 50, 100]:
            df_d = df[(df["architecture"] == best_arch) & (df["desync"] == desync)]
            ge_d = load_ge_curves(results_dir, df_d)
            if best_arch in ge_d:
                ge_desync[desync] = ge_d[best_arch]
        if ge_desync:
            plot_ge_desync(ge_desync, best_arch,
                           save_path=str(output_dir / "F2_ge_desync.png"))

    # F4: Efficiency frontier
    if "num_params" in df.columns:
        frontier = df.groupby("architecture").agg(
            nt0=("nt0", "median"), num_params=("num_params", "first")
        ).reset_index()
        plot_efficiency_frontier(frontier, save_path=str(output_dir / "F4_efficiency_frontier.png"))


def main():
    parser = argparse.ArgumentParser(description="Analyze results and generate outputs")
    parser.add_argument("--results_json", required=True, help="Path to summary JSON file")
    parser.add_argument("--results_dir", required=True,
                        help="Directory containing GE .npy files")
    parser.add_argument("--output_dir", default="results/analysis")
    args = parser.parse_args()

    df = load_results(args.results_json)
    output_dir = Path(args.output_dir)

    generate_tables(df, output_dir / "tables")
    generate_figures(df, args.results_dir, output_dir / "figures")
    logger.info(f"Analysis complete. Outputs in {output_dir}")


if __name__ == "__main__":
    main()
