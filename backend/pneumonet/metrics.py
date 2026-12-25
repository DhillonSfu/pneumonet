"""Classification metrics from a 2x2 confusion matrix. Pneumonia is the positive class.

Run `python -m pneumonet.metrics` from backend/ to print every matrix in
results/evaluation.json.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

RESULTS_FILE = Path(__file__).resolve().parents[2] / "results" / "evaluation.json"


def _ratio(top: float, bottom: float) -> float:
    return top / bottom if bottom else 0.0


@dataclass(frozen=True)
class ConfusionMatrix:
    tn: int
    fp: int
    fn: int
    tp: int

    def __post_init__(self) -> None:
        if min(self.tn, self.fp, self.fn, self.tp) < 0:
            raise ValueError("Counts cannot be negative.")
        if self.total == 0:
            raise ValueError("The matrix is empty.")

    @property
    def total(self) -> int:
        return self.tn + self.fp + self.fn + self.tp

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total

    @property
    def precision(self) -> float:
        return _ratio(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return _ratio(self.tp, self.tp + self.fn)

    @property
    def specificity(self) -> float:
        return _ratio(self.tn, self.tn + self.fp)

    @property
    def f1(self) -> float:
        return _ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn)

    def summary(self) -> dict[str, float]:
        names = ("accuracy", "precision", "recall", "specificity", "f1")
        return {name: getattr(self, name) for name in names}


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion."""
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Need 0 <= successes <= total and total > 0.")
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (centre - margin) / scale, (centre + margin) / scale


def main() -> None:
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    for section in ("test_run", "report_placeholders"):
        print(f"\n{section}: {results[section]['status']}")
        for key, entry in results[section]["models"].items():
            matrix = ConfusionMatrix(**entry["confusion_matrix"])
            low, high = wilson_interval(matrix.tp + matrix.tn, matrix.total)
            values = "  ".join(f"{k} {v:.1%}" for k, v in matrix.summary().items())
            print(f"  {key:9} n={matrix.total}  {values}  (accuracy 95% CI {low:.1%}-{high:.1%})")


if __name__ == "__main__":
    main()
