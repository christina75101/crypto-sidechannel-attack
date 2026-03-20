"""
Phase 2: Full architecture comparison (E2.1 - E2.30).

All 10 architectures on ASCAD-F at desync levels 0, 50, 100.
Each configuration run with 5 seeds.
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
from src.models import ARCHITECTURE_REGISTRY, build_model
from src.training import train_model, TrainingConfig
from src.evaluation import evaluate_model, plot_ge_curves
from src.utils import set_seed, get_logger

logger = get_logger(__name__, log_file="results/logs/phase2.log")

ALL_ARCHITECTURES = list(ARCHITECTURE_REGISTRY.keys())
SEEDS = [42, 123, 456, 789, 1024]
DESYNC_LEVELS = [0, 50, 100]

DATASET_CONFIGS = {
    "ascad_f": {"file": "ASCAD.h5", "target_byte": 2, "variable_key": False},
    "ascad_v": {"file": "ASCAD_variable.h5", "target_byte": 2, "variable_key": True},
    "ascad_v2": {"file": "ASCAD_v2.h5", "target_byte": 0, "variable_key": False},
    "dpav4": {"file": "dpav4.h5", "target_byte": 0, "variable_key": False},
}


def run_single(
    arch: str, dataset_name: str, desync: int, seed: int,
    data_dir: str, leakage_model: str, device: str,
    phase: str = "phase2",
) -> dict:
    set_seed(seed)
    run_name = f"{arch}_{dataset_name}_d{desync}_s{seed}"
    logger.info(f"[{phase}] Starting {run_name}")

    ds_cfg = DATASET_CONFIGS[dataset_name]
    h5_path = str(Path(data_dir) / ds_cfg["file"])

    if dataset_name == "dpav4":
        from src.data import load_dpav4
        train_ds, val_ds, atk_ds, _ = load_dpav4(
            h5_path, target_byte=ds_cfg["target_byte"],
            leakage_model=leakage_model, desync=desync, rng_seed=seed,
        )
    else:
        train_ds, val_ds, atk_ds, _ = load_ascad(
            h5_path, target_byte=ds_cfg["target_byte"],
            leakage_model=leakage_model, desync=desync,
            variable_key=ds_cfg["variable_key"], rng_seed=seed,
        )

    num_classes = num_classes_for_model(leakage_model)
    input_length = train_ds.traces.shape[1]
    model = build_model(arch, input_length=input_length, num_classes=num_classes)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_loader, val_loader = make_loaders(train_ds, val_ds, batch_size=256)
    config = TrainingConfig(
        checkpoint_dir=f"checkpoints/{phase}",
        run_name=run_name,
        device=device,
    )
    train_result = train_model(model, train_loader, val_loader, config)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    eval_result = evaluate_model(
        model, atk_ds,
        target_byte=ds_cfg["target_byte"],
        leakage_model=leakage_model,
        num_experiments=100,
        max_attack_traces=min(1000, len(atk_ds.traces)),
        device=dev,
    )

    nt0 = eval_result["nt0"]
    ge_at_100 = float(eval_result["ge_mean"][99]) if len(eval_result["ge_mean"]) >= 100 else -1.0
    sr_at_100 = float(eval_result["sr"][99]) if len(eval_result["sr"]) >= 100 else -1.0

    logger.info(
        f"[{phase}] {run_name} | params={num_params:,} | NT0={nt0} "
        f"| GE@100={ge_at_100:.3f} | SR@100={sr_at_100:.3f}"
    )

    # Persist GE curve
    ge_path = f"results/{phase}/{run_name}_ge.npy"
    Path(ge_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(ge_path, eval_result["ge_mean"])

    return {
        "architecture": arch,
        "dataset": dataset_name,
        "desync": desync,
        "seed": seed,
        "nt0": nt0,
        "ge_at_100": ge_at_100,
        "sr_at_100": sr_at_100,
        "training_time_s": train_result.training_time,
        "epochs_trained": train_result.epochs_trained,
        "num_params": num_params,
        "inference_ms_per_trace": eval_result["inference_ms_per_trace"],
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 2: Full architecture comparison")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--leakage_model", default="identity",
                        choices=["identity", "hamming_weight"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arch", default=None, help="Run single architecture only")
    parser.add_argument("--desync", type=int, default=None, help="Run single desync level only")
    parser.add_argument("--dataset", default="ascad_f")
    args = parser.parse_args()

    archs = [args.arch] if args.arch else ALL_ARCHITECTURES
    desync_levels = [args.desync] if args.desync is not None else DESYNC_LEVELS

    mlflow.set_experiment("DL-SCA-Benchmark-Phase2")

    all_results = []
    for arch in archs:
        for desync in desync_levels:
            for seed in SEEDS:
                with mlflow.start_run(run_name=f"{arch}_{args.dataset}_d{desync}_s{seed}"):
                    mlflow.log_params({
                        "architecture": arch, "dataset": args.dataset,
                        "desync": desync, "seed": seed,
                        "leakage_model": args.leakage_model,
                    })
                    result = run_single(
                        arch, args.dataset, desync, seed,
                        args.data_dir, args.leakage_model, args.device,
                        phase="phase2",
                    )
                    mlflow.log_metrics({k: v for k, v in result.items()
                                        if isinstance(v, (int, float))})
                    all_results.append(result)

    out_path = Path(f"results/phase2/{args.dataset}_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Phase 2 complete. Results saved to {out_path}")


if __name__ == "__main__":
    main()
