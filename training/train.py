"""Train a PneumoNet model.

    python training/train.py baseline --data data/chest_xray
    python training/train.py resnet --data data/chest_xray

Default epochs and learning rates are those of the original Colab notebook.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from architectures import build_baseline, build_resnet, unfreeze_top
from data import load_split

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "backend" / "models"


def balanced_class_weights(labels) -> dict[int, float]:
    """Weight each class by the inverse of how common it is."""
    counts = {value: int((labels == value).sum()) for value in (0, 1)}
    total = sum(counts.values())
    return {value: total / (2 * count) for value, count in counts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["baseline", "resnet"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="default: 12 for baseline, 8 for resnet")
    parser.add_argument("--fine-tune-epochs", type=int, default=5, help="resnet only; 0 skips it")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    train = load_split(args.data, "train", args.model)
    validation = load_split(args.data, "val", args.model)
    fit_options = {
        "validation_data": validation,
        "class_weight": balanced_class_weights(train.classes),
    }

    if args.model == "baseline":
        model = build_baseline()
        model.fit(train, epochs=args.epochs or 12, **fit_options)
    else:
        model, base = build_resnet()
        model.fit(train, epochs=args.epochs or 8, **fit_options)
        if args.fine_tune_epochs:
            unfreeze_top(model, base)
            model.fit(train, epochs=args.fine_tune_epochs, **fit_options)

    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.model}_model.keras"
    model.save(path)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
