import { describe, expect, it } from "vitest";
import evaluation from "../../results/evaluation.json";
import { calculate, f1, proportion } from "../src/metrics";

const { baseline, resnet } = evaluation.test_run.models;

describe("metrics", () => {
  // Same expected values as backend/tests/test_metrics.py
  it("matches the backend for the baseline CNN", () => {
    const m = calculate(baseline.confusion_matrix);
    expect(m.accuracy.value).toBeCloseTo(0.8958, 4);
    expect(m.precision.value).toBeCloseTo(0.8842, 4);
    expect(m.recall.value).toBeCloseTo(0.959, 4);
    expect(m.specificity.value).toBeCloseTo(0.7906, 4);
    expect(f1(baseline.confusion_matrix)).toBeCloseTo(0.92, 3);
  });

  it("matches the backend for ResNet50", () => {
    expect(calculate(resnet.confusion_matrix).accuracy.value).toBeCloseTo(0.8942, 4);
    expect(f1(resnet.confusion_matrix)).toBeCloseTo(0.9197, 4);
  });

  it("handles an empty group", () => {
    expect(proportion(0, 0)).toEqual({ value: 0, low: 0, high: 0 });
  });
});
