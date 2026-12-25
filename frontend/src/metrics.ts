export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface Proportion {
  value: number;
  low: number;
  high: number;
}

export type MetricKey = "accuracy" | "precision" | "recall" | "specificity";

/** A proportion with its 95% Wilson confidence interval. */
export function proportion(successes: number, total: number): Proportion {
  if (total <= 0) return { value: 0, low: 0, high: 0 };
  const z = 1.96;
  const p = successes / total;
  const scale = 1 + (z * z) / total;
  const centre = p + (z * z) / (2 * total);
  const margin = z * Math.sqrt((p * (1 - p)) / total + (z * z) / (4 * total * total));
  return { value: p, low: (centre - margin) / scale, high: (centre + margin) / scale };
}

export function calculate({ tn, fp, fn, tp }: ConfusionMatrix): Record<MetricKey, Proportion> {
  return {
    accuracy: proportion(tp + tn, tn + fp + fn + tp),
    precision: proportion(tp, tp + fp),
    recall: proportion(tp, tp + fn),
    specificity: proportion(tn, tn + fp),
  };
}

export function f1({ fp, fn, tp }: ConfusionMatrix): number {
  const bottom = 2 * tp + fp + fn;
  return bottom ? (2 * tp) / bottom : 0;
}

export const percent = (value: number): string => `${(value * 100).toFixed(1)}%`;
