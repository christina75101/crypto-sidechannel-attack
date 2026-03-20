"""
Phase 4: Ablation studies.

Studies:
    (a) Attention mechanisms: SE vs. CBAM vs. Transformer self-attention
    (b) Transformer depth: 2 vs. 4 vs. 6 layers
    (c) CNN-Transformer fusion: early vs. late fusion
    (d) Leakage model: Identity vs. Hamming Weight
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
from src.models import build_model, SECNN, CBAMCNN, TransformerEncoderSCA, CNNTransformer
from src.training import train_model, TrainingConfig
from src.evaluation import evaluate_model
from src.utils import set_seed, get_logger

logger = get_logger(__name__, log_file="results/logs/phase4.log")

SEEDS = [42, 123, 456, 789, 1024]
TARGET_BYTE = 2


def _load_ascad_f(data_dir, leakage_model, desync=0, seed=42):
    h5_path = str(Path(data_dir) / "ASCAD.h5")
    return load_ascad(
        h5_path, target_byte=TARGET_BYTE,
        leakage_model=leakage_model, desync=desync, rng_seed=seed,
    )


def study_attention_mechanisms(data_dir, device, leakage_model="identity"):
    """Compare SE-CNN vs. CBAM-CNN vs. SE+CBAM (ablation of attention type)."""
    logger.info("Study: Attention mechanisms")
    mlflow.set_experiment("DL-SCA-Ablation-Attention")

    variants = {
        "se_cnn": lambda il, nc: SECNN(input_length=il, num_classes=nc),
        "cbam_cnn": lambda il, nc: CBAMCNN(input_length=il, num_classes=nc),
    }
    return _run_variants(variants, data_dir, device, leakage_model, "ablation_attention")


def study_transformer_depth(data_dir, device, leakage_model="identity"):
    """Compare Transformer with 2, 4, 6 encoder layers."""
    logger.info("Study: Transformer depth")
    mlflow.set_experiment("DL-SCA-Ablation-TransformerDepth")

    variants = {
        "transformer_2L": lambda il, nc: TransformerEncoderSCA(
            input_length=il, num_classes=nc, num_layers=2),
        "transformer_4L": lambda il, nc: TransformerEncoderSCA(
            input_length=il, num_classes=nc, num_layers=4),
        "transformer_6L": lambda il, nc: TransformerEncoderSCA(
            input_length=il, num_classes=nc, num_layers=6),
    }
    return _run_variants(variants, data_dir, device, leakage_model, "ablation_transformer_depth")


def study_fusion_strategy(data_dir, device, leakage_model="identity"):
    """
    Compare early vs. late CNN-Transformer fusion.

    Early fusion: 2 CNN blocks before Transformer (default A10).
    Late fusion:  4 CNN blocks before a 1-layer Transformer.
    """
    logger.info("Study: CNN-Transformer fusion strategy")
    mlflow.set_experiment("DL-SCA-Ablation-Fusion")

    variants = {
        "cnn_trans_early": lambda il, nc: CNNTransformer(
            input_length=il, num_classes=nc,
            cnn_filters=[32, 64], num_transformer_layers=2),
        "cnn_trans_late": lambda il, nc: _late_fusion_model(il, nc),
    }
    return _run_variants(variants, data_dir, device, leakage_model, "ablation_fusion")


def study_leakage_model(data_dir, device):
    """Compare Identity (256 classes) vs. Hamming Weight (9 classes) leakage models."""
    logger.info("Study: Leakage model")
    mlflow.set_experiment("DL-SCA-Ablation-LeakageModel")

    results = {}
    for lm in ["identity", "hamming_weight"]:
        variants = {
            f"mlp5_{lm}": lambda il, nc: build_model("mlp5", il, nc),
            f"vgg_cnn_{lm}": lambda il, nc: build_model("vgg_cnn", il, nc),
            f"resnet18_{lm}": lambda il, nc: build_model("resnet18", il, nc),
        }
        results[lm] = _run_variants(variants, data_dir, device, lm, f"ablation_leakage_{lm}")
    return results


def _run_variants(variants: dict, data_dir, device, leakage_model, phase_name):
    all_results = []
    for variant_name, model_factory in variants.items():
        for seed in SEEDS:
            set_seed(seed)
            run_name = f"{variant_name}_s{seed}"

            train_ds, val_ds, atk_ds, _ = _load_ascad_f(data_dir, leakage_model, seed=seed)
            num_classes = num_classes_for_model(leakage_model)
            input_length = train_ds.traces.shape[1]
            model = model_factory(input_length, num_classes)

            train_loader, val_loader = make_loaders(train_ds, val_ds, batch_size=256)
            config = TrainingConfig(
                checkpoint_dir=f"checkpoints/{phase_name}",
                run_name=run_name,
                device=device,
            )

            with mlflow.start_run(run_name=run_name):
                mlflow.log_params({
                    "variant": variant_name, "seed": seed,
                    "leakage_model": leakage_model,
                })
                train_result = train_model(model, train_loader, val_loader, config)
                dev = torch.device(device if torch.cuda.is_available() else "cpu")
                eval_result = evaluate_model(
                    model, atk_ds, target_byte=TARGET_BYTE,
                    leakage_model=leakage_model, num_experiments=100,
                    max_attack_traces=1000, device=dev,
                )
                nt0 = eval_result["nt0"]
                mlflow.log_metrics({"nt0": nt0,
                                    "training_time_s": train_result.training_time})
                logger.info(f"{run_name} | NT0={nt0}")

                ge_path = f"results/{phase_name}/{run_name}_ge.npy"
                Path(ge_path).parent.mkdir(parents=True, exist_ok=True)
                np.save(ge_path, eval_result["ge_mean"])

                all_results.append({
                    "variant": variant_name, "seed": seed, "nt0": nt0,
                    "training_time_s": train_result.training_time,
                })

    out_path = Path(f"results/{phase_name}/summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    return all_results


def _late_fusion_model(input_length: int, num_classes: int) -> CNNTransformer:
    """CNN-Transformer with more CNN layers and minimal Transformer."""
    import torch.nn as nn
    from src.models.hybrid import CNNTransformer
    # 4 conv blocks with final 64 channels, then 1 transformer layer
    return CNNTransformer(
        input_length=input_length, num_classes=num_classes,
        cnn_filters=[32, 64], num_transformer_layers=1,
    )


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Ablation studies")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--study", default="all",
                        choices=["all", "attention", "transformer_depth", "fusion", "leakage"])
    args = parser.parse_args()

    study_map = {
        "attention": lambda: study_attention_mechanisms(args.data_dir, args.device),
        "transformer_depth": lambda: study_transformer_depth(args.data_dir, args.device),
        "fusion": lambda: study_fusion_strategy(args.data_dir, args.device),
        "leakage": lambda: study_leakage_model(args.data_dir, args.device),
    }

    if args.study == "all":
        for name, fn in study_map.items():
            logger.info(f"Running ablation study: {name}")
            fn()
    else:
        study_map[args.study]()

    logger.info("Phase 4 ablation studies complete.")


if __name__ == "__main__":
    main()
