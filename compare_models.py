from __future__ import annotations

import argparse
import csv
from argparse import Namespace
from pathlib import Path

from badnets_rml.pipeline import run_train_experiment



def main():
    parser = argparse.ArgumentParser(description="Benchmark BadNets across multiple models")
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--models", nargs="+", default=["cnn1d", "gru", "lstm"])
    parser.add_argument("--attack", type=str, default="badnets", choices=["none", "badnets", "sine_tone"])
    parser.add_argument("--target-label", type=str, default="0")
    parser.add_argument("--source-label", type=str, default=None)
    parser.add_argument("--poison-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=12)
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
    parser.add_argument("--trigger-position", type=int, default=96)
    parser.add_argument("--trigger-length", type=int, default=16)
    parser.add_argument("--trigger-alpha", type=float, default=0.9)
    parser.add_argument("--trigger-mode", type=str, default="constant", choices=["constant", "sine"])
    parser.add_argument("--trigger-amp-i", type=float, default=2.5)
    parser.add_argument("--trigger-amp-q", type=float, default=-2.5)
    parser.add_argument("--trigger-freq", type=float, default=3.0)
    parser.add_argument("--absolute-trigger", action="store_true")
    parser.add_argument("--additive-trigger", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name in args.models:
        run_dir = out_dir / model_name
        ns = Namespace(**vars(args))
        ns.model = model_name
        ns.out_dir = str(run_dir)
        result = run_train_experiment(ns)
        rows.append(
            {
                "model": model_name,
                "clean_accuracy": result["metrics"]["clean_accuracy"],
                "attack_success_rate": result["metrics"]["attack_success_rate"],
                "num_poisoned_train": result["metrics"]["num_poisoned_train"],
                "target_class_name": result["config"]["target_class_name"],
                "attack": result["config"]["attack"],
            }
        )

    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "clean_accuracy", "attack_success_rate", "num_poisoned_train", "target_class_name", "attack"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved comparison summary to {out_dir / 'summary.csv'}")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
