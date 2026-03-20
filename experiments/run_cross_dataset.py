"""
Phase 3: Cross-dataset evaluation (E3.1 - E3.25).

    E3.1-E3.10:  All 10 architectures on ASCAD-V
    E3.11-E3.20: Top 5 architectures on ASCAD-V2
    E3.21-E3.25: Top 5 architectures on DPA-v4
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow

from experiments.run_full_comparison import run_single, ALL_ARCHITECTURES, SEEDS
from src.utils import get_logger

logger = get_logger(__name__, log_file="results/logs/phase3.log")


def load_top5(results_json: str) -> list:
    """Load phase2 results and return top-5 architectures by median NT0."""
    import json
    import pandas as pd
    with open(results_json) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    # Exclude -1 (key not recovered) from median but keep for ranking
    df["nt0_rank"] = df["nt0"].replace(-1, 99999)
    top5 = (df.groupby("architecture")["nt0_rank"]
              .median()
              .sort_values()
              .head(5)
              .index.tolist())
    logger.info(f"Top-5 architectures: {top5}")
    return top5


def main():
    parser = argparse.ArgumentParser(description="Phase 3: Cross-dataset evaluation")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--leakage_model", default="identity",
                        choices=["identity", "hamming_weight"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--phase2_results", default="results/phase2/ascad_f_summary.json",
                        help="Phase 2 JSON to determine top-5 architectures")
    parser.add_argument("--dataset", default="all",
                        choices=["all", "ascad_v", "ascad_v2", "dpav4"])
    args = parser.parse_args()

    top5 = None
    if Path(args.phase2_results).exists():
        top5 = load_top5(args.phase2_results)
    else:
        logger.warning("Phase 2 results not found; using all architectures for top-5 slots.")
        top5 = ALL_ARCHITECTURES[:5]

    schedule = []
    if args.dataset in ("all", "ascad_v"):
        for arch in ALL_ARCHITECTURES:
            for seed in SEEDS:
                schedule.append(("ascad_v", arch, 0, seed))

    if args.dataset in ("all", "ascad_v2"):
        for arch in top5:
            for seed in SEEDS:
                schedule.append(("ascad_v2", arch, 0, seed))

    if args.dataset in ("all", "dpav4"):
        for arch in top5:
            for seed in SEEDS:
                schedule.append(("dpav4", arch, 0, seed))

    mlflow.set_experiment("DL-SCA-Benchmark-Phase3")

    all_results = []
    for dataset_name, arch, desync, seed in schedule:
        with mlflow.start_run(run_name=f"{arch}_{dataset_name}_s{seed}"):
            mlflow.log_params({
                "architecture": arch, "dataset": dataset_name,
                "desync": desync, "seed": seed,
                "leakage_model": args.leakage_model,
            })
            result = run_single(
                arch, dataset_name, desync, seed,
                args.data_dir, args.leakage_model, args.device,
                phase="phase3",
            )
            mlflow.log_metrics({k: v for k, v in result.items()
                                 if isinstance(v, (int, float))})
            all_results.append(result)

    out_path = Path("results/phase3/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Phase 3 complete. Results saved to {out_path}")


if __name__ == "__main__":
    main()
