"""
Phase 1: Baseline experiments (E1.1 - E1.3).

Experiments:
    E1.1  MLP-5    ASCAD-F  desync=0  seeds x5
    E1.2  VGG-CNN  ASCAD-F  desync=0  seeds x5
    E1.3  Zaid-CNN ASCAD-F  desync=0  seeds x5

Validates experimental setup and establishes baselines.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import mlflow
import numpy as np
import torch

from src.data import load_ascad, make_loaders, num_classes_for_model
from src.models import build_model
from src.training import train_model, TrainingConfig
from src.evaluation import evaluate_model
from src.utils import set_seed, get_logger

logger = get_logger(__name__, log_file="results/logs/phase1.log")

PHASE1_EXPERIMENTS = [
    {"id": "E1.1", "arch": "mlp5",    "dataset": "ascad_f", "desync": 0},
    {"id": "E1.2", "arch": "vgg_cnn", "dataset": "ascad_f", "desync": 0},
    {"id": "E1.3", "arch": "zaid_cnn","dataset": "ascad_f", "desync": 0},
]

SEEDS = [42, 123, 456, 789, 1024]


def run_experiment(exp: dict, data_dir: str, leakage_model: str, device: str):
    arch = exp["arch"]
    dataset_name = exp["dataset"]
    desync = exp["desync"]
    results = []

    mlflow.set_experiment("DL-SCA-Benchmark-Phase1")

    for seed in SEEDS:
        run_name = f"{exp['id']}_{arch}_{dataset_name}_d{desync}_s{seed}"
        logger.info(f"Starting {run_name}")
        set_seed(seed)

        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({
                "exp_id": exp["id"],
                "architecture": arch,
                "dataset": dataset_name,
                "desync": desync,
                "seed": seed,
                "leakage_model": leakage_model,
            })

            # Load data
            h5_path = str(Path(data_dir) / "ASCAD.h5")
            train_ds, val_ds, atk_ds, _ = load_ascad(
                h5_path, target_byte=2, leakage_model=leakage_model,
                desync=desync, rng_seed=seed,
            )
            train_loader, val_loader = make_loaders(train_ds, val_ds, batch_size=256)

            num_classes = num_classes_for_model(leakage_model)
            input_length = train_ds.traces.shape[1]
            model = build_model(arch, input_length=input_length, num_classes=num_classes)

            # Count parameters
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            mlflow.log_param("num_params", num_params)

            # Train
            config = TrainingConfig(
                checkpoint_dir=f"checkpoints/phase1",
                run_name=run_name,
                device=device,
            )
            train_result = train_model(model, train_loader, val_loader, config)

            mlflow.log_metrics({
                "best_val_loss": train_result.best_val_loss,
                "epochs_trained": train_result.epochs_trained,
                "training_time_s": train_result.training_time,
            })

            # Evaluate
            dev = torch.device(device if torch.cuda.is_available() else "cpu")
            eval_result = evaluate_model(
                model, atk_ds, target_byte=2,
                leakage_model=leakage_model,
                num_experiments=100,
                max_attack_traces=min(1000, len(atk_ds.traces)),
                device=dev,
            )

            nt0 = eval_result["nt0"]
            ge_at_100 = float(eval_result["ge_mean"][99]) if len(eval_result["ge_mean"]) >= 100 else -1
            sr_at_100 = float(eval_result["sr"][99]) if len(eval_result["sr"]) >= 100 else -1

            mlflow.log_metrics({
                "nt0": nt0,
                "ge_at_100": ge_at_100,
                "sr_at_100": sr_at_100,
                "inference_ms_per_trace": eval_result["inference_ms_per_trace"],
                "num_params": num_params,
            })

            logger.info(f"{run_name} | NT0={nt0} | GE@100={ge_at_100:.3f} | SR@100={sr_at_100:.3f}")
            results.append({
                "exp_id": exp["id"], "architecture": arch, "dataset": dataset_name,
                "desync": desync, "seed": seed,
                "nt0": nt0, "ge_at_100": ge_at_100, "sr_at_100": sr_at_100,
                "training_time_s": train_result.training_time,
                "epochs_trained": train_result.epochs_trained,
                "num_params": num_params,
            })

            # Save GE curve
            ge_path = f"results/phase1/{run_name}_ge.npy"
            Path(ge_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(ge_path, eval_result["ge_mean"])
            mlflow.log_artifact(ge_path)

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Baseline experiments")
    parser.add_argument("--data_dir", default="data", help="Directory with dataset HDF5 files")
    parser.add_argument("--leakage_model", default="identity", choices=["identity", "hamming_weight"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--exp_id", default=None, help="Run only this experiment ID (e.g. E1.1)")
    args = parser.parse_args()

    experiments = PHASE1_EXPERIMENTS
    if args.exp_id is not None:
        experiments = [e for e in experiments if e["id"] == args.exp_id]

    all_results = []
    for exp in experiments:
        results = run_experiment(exp, args.data_dir, args.leakage_model, args.device)
        all_results.extend(results)

    out_path = Path("results/phase1/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Phase 1 complete. Results saved to {out_path}")


if __name__ == "__main__":
    main()
