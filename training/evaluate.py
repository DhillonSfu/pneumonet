"""Evaluate a trained model on the test split, using the API's own preprocessing.

    python training/evaluate.py baseline --data data/chest_xray

Using the serving code means the score describes what the app really does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from pneumonet.config import Settings  # noqa: E402
from pneumonet.metrics import ConfusionMatrix, wilson_interval  # noqa: E402
from pneumonet.model_store import ModelStore  # noqa: E402
from pneumonet.preprocessing import PREPROCESSORS, load_image  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def evaluate(model, key: str, test_dir: Path, threshold: float) -> ConfusionMatrix:
    counts = {"tn": 0, "fp": 0, "fn": 0, "tp": 0}
    for folder, positive in (("NORMAL", False), ("PNEUMONIA", True)):
        files = [p for p in sorted((test_dir / folder).iterdir()) if p.suffix.lower() in EXTENSIONS]
        for path in files:
            batch = PREPROCESSORS[key](load_image(path.read_bytes()))
            predicted = float(model(batch, training=False)[0][0]) >= threshold
            counts[("t" if predicted == positive else "f") + ("p" if predicted else "n")] += 1
    return ConfusionMatrix(**counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["baseline", "resnet"])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()

    settings = Settings.from_env()
    model = ModelStore(settings.model_dir).get(args.model)
    matrix = evaluate(model, args.model, args.data / "test", settings.threshold)
    report = {
        "model": args.model,
        "threshold": settings.threshold,
        "confusion_matrix": {k: getattr(matrix, k) for k in ("tn", "fp", "fn", "tp")},
        "metrics": {k: round(v, 4) for k, v in matrix.summary().items()},
        "accuracy_95ci": [
            round(v, 4) for v in wilson_interval(matrix.tp + matrix.tn, matrix.total)
        ],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
