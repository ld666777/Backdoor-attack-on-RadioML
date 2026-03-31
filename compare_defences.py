from __future__ import annotations

import argparse
import csv
from argparse import Namespace
from pathlib import Path

from badnets_rml.pipeline import run_defense_experiment, run_train_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare BadNets ASR and defenses across multiple models"
    )
    parser.add_argument("--data-path", type=str, required=True, help="Path to RML2016.10a pickle file")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["cnn1d", "gru", "lstm", "resnet1d", "tcn", "cldnn"],
        choices=["cnn1d", "gru", "lstm", "resnet1d", "tcn", "cldnn"],
    )
    parser.add_argument(
        "--defenses",
        nargs="+",
        default=["spectral", "fine_tune"],
        choices=["spectral", "fine_tune"],
    )

    # attack/train args
    parser.add_argument("--attack", type=str, default="badnets", choices=["none", "badnets", "sine_tone"])
    parser.add_argument("--target-label", type=str, default="QPSK")
    parser.add_argument("--source-label", type=str, default=None)
    parser.add_argument("--poison-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--snr-min", type=int, default=None)
    parser.add_argument("--snr-max", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)

    # trigger args
    parser.add_argument("--trigger-position", type=int, default=96)
    parser.add_argument("--trigger-length", type=int, default=16)
    parser.add_argument("--trigger-alpha", type=float, default=0.9)
    parser.add_argument("--trigger-mode", type=str, default="constant", choices=["constant", "sine"])
    parser.add_argument("--trigger-amp-i", type=float, default=2.5)
    parser.add_argument("--trigger-amp-q", type=float, default=-2.5)
    parser.add_argument("--trigger-freq", type=float, default=3.0)
    parser.add_argument("--absolute-trigger", action="store_true")
    parser.add_argument("--additive-trigger", action="store_true")

    # defense args
    parser.add_argument("--remove-rate", type=float, default=0.05)
    parser.add_argument("--use-known-target", action="store_true")
    parser.add_argument("--retrain-epochs", type=int, default=8)
    parser.add_argument("--retrain-lr", type=float, default=1e-3)

    parser.add_argument("--ft-epochs", type=int, default=4)
    parser.add_argument("--ft-lr", type=float, default=3e-4)
    parser.add_argument("--freeze-feature-extractor", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for model_name in args.models:
        train_run_dir = out_dir / f"train_{model_name}"

        train_args = Namespace(
            command="train",
            data_path=args.data_path,
            out_dir=str(train_run_dir),
            model=model_name,
            attack=args.attack,
            target_label=args.target_label,
            source_label=args.source_label,
            poison_rate=args.poison_rate,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            early_stop_patience=args.early_stop_patience,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            snr_min=args.snr_min,
            snr_max=args.snr_max,
            seed=args.seed,
            device=args.device,
            num_workers=args.num_workers,
            trigger_position=args.trigger_position,
            trigger_length=args.trigger_length,
            trigger_alpha=args.trigger_alpha,
            trigger_mode=args.trigger_mode,
            trigger_amp_i=args.trigger_amp_i,
            trigger_amp_q=args.trigger_amp_q,
            trigger_freq=args.trigger_freq,
            absolute_trigger=args.absolute_trigger,
            additive_trigger=args.additive_trigger,
        )

        print(f"\n[Train] model={model_name}")
        train_result = run_train_experiment(train_args)
        base_metrics = train_result["metrics"]

        for defense_name in args.defenses:
            defense_run_dir = out_dir / f"defense_{model_name}_{defense_name}"

            defense_args = Namespace(
                command="defend",
                run_dir=str(train_run_dir),
                data_path=args.data_path,
                out_dir=str(defense_run_dir),
                defense=defense_name,
                batch_size=args.batch_size,
                seed=args.seed,
                device=args.device,
                num_workers=args.num_workers,
                weight_decay=args.weight_decay,
                early_stop_patience=args.early_stop_patience,
                remove_rate=args.remove_rate,
                use_known_target=args.use_known_target,
                retrain_epochs=args.retrain_epochs,
                retrain_lr=args.retrain_lr,
                ft_epochs=args.ft_epochs,
                ft_lr=args.ft_lr,
                freeze_feature_extractor=args.freeze_feature_extractor,
            )

            print(f"[Defense] model={model_name}, defense={defense_name}")
            defense_result = run_defense_experiment(defense_args)
            defense_metrics = defense_result["defense_metrics"]

            clean_before = float(base_metrics.get("clean_accuracy", 0.0))
            asr_before = float(base_metrics.get("attack_success_rate", 0.0))
            clean_after = float(defense_metrics.get("clean_accuracy", 0.0))
            asr_after = float(defense_metrics.get("attack_success_rate", 0.0))

            rows.append(
                {
                    "model": model_name,
                    "defense": defense_name,
                    "clean_accuracy_before": clean_before,
                    "clean_accuracy_after": clean_after,
                    "attack_success_rate_before": asr_before,
                    "attack_success_rate_after": asr_after,
                    "clean_accuracy_delta": clean_after - clean_before,
                    "asr_reduction": asr_before - asr_after,
                }
            )

    summary_path = out_dir / "defense_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "defense",
                "clean_accuracy_before",
                "clean_accuracy_after",
                "attack_success_rate_before",
                "attack_success_rate_after",
                "clean_accuracy_delta",
                "asr_reduction",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved defense summary to: {summary_path}")


if __name__ == "__main__":
    main()