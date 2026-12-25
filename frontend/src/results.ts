import evaluation from "../../results/evaluation.json";
import { calculate, f1, percent, type ConfusionMatrix, type MetricKey } from "./metrics";

const { baseline, resnet } = evaluation.test_run.models;

const METRICS: { key: MetricKey; name: string; meaning: string }[] = [
  { key: "accuracy", name: "Accuracy", meaning: "All images classified correctly" },
  { key: "recall", name: "Recall", meaning: "Pneumonia images that were caught" },
  { key: "specificity", name: "Specificity", meaning: "Normal images that were cleared" },
  { key: "precision", name: "Precision", meaning: "Pneumonia predictions that were right" },
];

// The axis starts at 70% to separate the values. It is labelled on the chart.
const AXIS_START = 0.7;
const position = (value: number): number => ((value - AXIS_START) / (1 - AXIS_START)) * 100;

function row(metric: (typeof METRICS)[number]): string {
  const series = [
    { className: "cnn", data: calculate(baseline.confusion_matrix)[metric.key] },
    { className: "resnet", data: calculate(resnet.confusion_matrix)[metric.key] },
  ];
  const marks = series
    .map(({ className, data }) => {
      const left = position(data.low);
      const width = position(data.high) - left;
      return `<div class="lane ${className}">
        <span class="interval" style="left:${left}%;width:${width}%"></span>
        <span class="point" style="left:${position(data.value)}%"></span>
      </div>`;
    })
    .join("");
  const values = series
    .map(
      ({ className, data }) =>
        `<td class="number ${className}"><strong>${percent(data.value)}</strong>
         <small>${percent(data.low)} to ${percent(data.high)}</small></td>`,
    )
    .join("");
  return `<tr>
    <th scope="row">${metric.name}<small>${metric.meaning}</small></th>
    <td class="plot" aria-hidden="true">${marks}</td>${values}
  </tr>`;
}

function matrix(name: string, className: string, m: ConfusionMatrix): string {
  return `<table class="matrix ${className}">
    <caption>${name}</caption>
    <thead><tr><td></td><th scope="col">Said normal</th><th scope="col">Said pneumonia</th></tr></thead>
    <tbody>
      <tr><th scope="row">Was normal</th>
        <td class="right">${m.tn}</td><td class="wrong">${m.fp}<small>false alarms</small></td></tr>
      <tr><th scope="row">Was pneumonia</th>
        <td class="wrong">${m.fn}<small>missed</small></td><td class="right">${m.tp}</td></tr>
    </tbody>
  </table>`;
}

export function renderResults(root: HTMLElement): void {
  root.innerHTML = `
    <div class="table-scroll"><table class="metrics">
      <thead><tr>
        <th scope="col">Metric</th>
        <th scope="col" class="axis" aria-label="Chart from 70% to 100%">
          <span>70%</span><span>80%</span><span>90%</span><span>100%</span></th>
        <th scope="col" class="number cnn">${baseline.name}</th>
        <th scope="col" class="number resnet">${resnet.name}</th>
      </tr></thead>
      <tbody>${METRICS.map(row).join("")}</tbody>
    </table></div>
    <p class="note">Ranges are 95% confidence intervals. F1 is
      ${percent(f1(baseline.confusion_matrix))} for both models.</p>
    <div class="matrices">
      ${matrix(baseline.name, "cnn", baseline.confusion_matrix)}
      ${matrix(resnet.name, "resnet", resnet.confusion_matrix)}
    </div>`;
}
