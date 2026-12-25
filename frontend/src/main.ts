import "./style.css";
import { ApiError, getHealth, predict, type Health, type ModelKey, type Prediction } from "./api";
import { percent } from "./metrics";
import { renderResults } from "./results";
import { validateFile } from "./validation";

const NAMES: Record<ModelKey, string> = { baseline: "Baseline CNN", resnet: "ResNet50" };

function el<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element #${id}`);
  return node as T;
}

const dropzone = el("dropzone");
const fileInput = el<HTMLInputElement>("file");
const preview = el<HTMLImageElement>("preview");
const overlay = el<HTMLImageElement>("overlay");
const opacity = el<HTMLInputElement>("opacity");
const message = el("message");
const output = el("output");
const runButton = el<HTMLButtonElement>("run");
const clearButton = el<HTMLButtonElement>("clear");
const modelInputs = [...document.querySelectorAll<HTMLInputElement>('input[name="model"]')];

let file: File | null = null;
let previewUrl = "";
let health: Health | null = null;
let busy = false;

const selectedModel = (): ModelKey => modelInputs.find((i) => i.checked)!.value as ModelKey;

function showMessage(text: string, kind: "error" | "info" = "error"): void {
  message.textContent = text;
  message.className = `message ${kind}`;
  message.hidden = text === "";
}

function clearResult(): void {
  output.replaceChildren();
  overlay.hidden = true;
  overlay.removeAttribute("src");
  el("overlay-control").hidden = true;
}

/** Say what is wrong before the user tries to run a model that is not there. */
function refresh(): void {
  const state = health?.models[selectedModel()];
  const usable = state?.status === "available";
  runButton.disabled = busy || !file || !usable;
  clearButton.disabled = busy || !file;
  runButton.textContent = busy ? "Analyzing…" : "Analyze image";
  dropzone.setAttribute("aria-busy", String(busy));
}

function showModelStatus(offlineText = ""): void {
  for (const key of ["baseline", "resnet"] as const) {
    const badge = el(`status-${key}`);
    const status = health?.models[key].status;
    badge.textContent =
      status === "available" ? "Ready" : status ? "Weights not installed" : "API offline";
    badge.className = `badge ${status === "available" ? "ok" : "off"}`;
  }
  const missing = health && Object.values(health.models).some((m) => m.status !== "available");
  el("setup").hidden = !offlineText && !missing;
  el("setup-text").textContent =
    offlineText ||
    "Trained weights are not part of this repository, so predictions are switched off. " +
      "The README explains how to add them.";
  refresh();
}

function setFile(next: File): void {
  const problem = validateFile(next);
  if (problem) {
    showMessage(problem);
    return;
  }
  const url = URL.createObjectURL(next);
  const probe = new Image();
  probe.onload = () => {
    URL.revokeObjectURL(previewUrl);
    previewUrl = url;
    file = next;
    preview.src = url;
    preview.alt = `Uploaded image ${next.name}`;
    el("stage").hidden = false;
    el("prompt").hidden = true;
    el("meta").textContent = `${next.name} · ${probe.naturalWidth} × ${probe.naturalHeight} px`;
    showMessage("");
    clearResult();
    refresh();
  };
  probe.onerror = () => {
    URL.revokeObjectURL(url);
    showMessage("This file could not be read as an image.");
  };
  probe.src = url;
}

function reset(): void {
  URL.revokeObjectURL(previewUrl);
  previewUrl = "";
  file = null;
  preview.removeAttribute("src");
  el("stage").hidden = true;
  el("prompt").hidden = false;
  el("meta").textContent = "";
  showMessage("");
  clearResult();
  refresh();
}

function showPrediction(result: Prediction): void {
  const positive = result.label === "PNEUMONIA";
  const probability = percent(result.pneumonia_probability);
  output.innerHTML = `
    <p class="eyebrow">${NAMES[result.model]} output</p>
    <p class="label ${positive ? "positive" : "negative"}">${positive ? "Pneumonia" : "Normal"}</p>
    <div class="scale" role="img" aria-label="Pneumonia score ${probability}, threshold ${percent(result.threshold)}">
      <span class="fill ${positive ? "positive" : "negative"}" style="width:${probability}"></span>
      <span class="threshold" style="left:${percent(result.threshold)}"></span>
    </div>
    <p>Pneumonia score <strong>${probability}</strong>. At ${percent(result.threshold)} or above,
      the model says pneumonia.</p>
    <p class="note">This score is not the chance that a person has pneumonia.</p>`;
  if (result.heatmap) {
    overlay.src = result.heatmap;
    overlay.hidden = false;
    el("overlay-control").hidden = false;
  } else {
    showMessage(`No heatmap: ${result.heatmap_error ?? "unknown reason"}`, "info");
  }
}

async function run(): Promise<void> {
  if (!file || busy) return;
  busy = true;
  showMessage("");
  clearResult();
  refresh();
  try {
    showPrediction(await predict(file, selectedModel()));
  } catch (error) {
    showMessage(error instanceof ApiError ? error.message : "Something went wrong.");
    void checkHealth();
  } finally {
    busy = false;
    refresh();
  }
}

async function checkHealth(): Promise<void> {
  try {
    health = await getHealth();
    showModelStatus();
  } catch (error) {
    health = null;
    showModelStatus(error instanceof ApiError ? error.message : "The API is not available.");
  }
}

fileInput.addEventListener("change", () => {
  const chosen = fileInput.files?.[0];
  if (chosen) setFile(chosen);
  fileInput.value = "";
});
for (const name of ["dragenter", "dragover"]) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragging");
  });
}
for (const name of ["dragleave", "drop"]) {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragging");
  });
}
dropzone.addEventListener("drop", (event) => {
  const dropped = event.dataTransfer?.files[0];
  if (dropped && !busy) setFile(dropped);
});
for (const input of modelInputs) {
  input.addEventListener("change", () => {
    clearResult();
    refresh();
  });
}
opacity.addEventListener("input", () => {
  overlay.style.opacity = String(Number(opacity.value) / 100);
});
runButton.addEventListener("click", () => void run());
clearButton.addEventListener("click", reset);
el("retry").addEventListener("click", () => void checkHealth());

renderResults(el("results-body"));
refresh();
void checkHealth();
