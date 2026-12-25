import json

import pytest

from pneumonet.metrics import RESULTS_FILE, ConfusionMatrix, wilson_interval

RESULTS = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))


def matrix(section: str, model: str) -> ConfusionMatrix:
    return ConfusionMatrix(**RESULTS[section]["models"][model]["confusion_matrix"])


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("baseline", (0.8958, 0.8842, 0.9590, 0.7906, 0.9200)),
        ("resnet", (0.8942, 0.8750, 0.9692, 0.7692, 0.9197)),
    ],
)
def test_recorded_run_metrics(model, expected):
    assert tuple(matrix("test_run", model).summary().values()) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("model", ["baseline", "resnet"])
def test_recorded_run_matches_the_dataset_split(model):
    counts = RESULTS["test_run"]["class_counts"]
    result = matrix("test_run", model)
    assert result.tn + result.fp == counts["normal"]
    assert result.fn + result.tp == counts["pneumonia"]


@pytest.mark.parametrize("model", ["baseline", "resnet"])
def test_report_values_do_not_follow_from_their_own_matrix(model):
    stated = RESULTS["report_placeholders"]["models"][model]["stated"]
    result = matrix("report_placeholders", model)
    assert abs(result.precision - stated["precision"]) > 0.02
    assert abs(result.recall - stated["recall"]) > 0.02


def test_no_positive_predictions_gives_zero_not_a_crash():
    result = ConfusionMatrix(tn=5, fp=0, fn=5, tp=0)
    assert (result.precision, result.recall, result.f1) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("counts", [(0, 0, 0, 0), (-1, 1, 1, 1)])
def test_invalid_matrices_are_rejected(counts):
    with pytest.raises(ValueError):
        ConfusionMatrix(*counts)


def test_the_two_models_overlap_within_the_margin_of_error():
    low_b, high_b = wilson_interval(185 + 374, 624)
    low_r, high_r = wilson_interval(180 + 378, 624)
    assert low_b < 558 / 624 < high_b
    assert low_r < 559 / 624 < high_r
