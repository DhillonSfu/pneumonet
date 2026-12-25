export type ModelKey = "baseline" | "resnet";
export type ModelState = "available" | "missing" | "lfs_pointer" | "load_error";

export interface Health {
  threshold: number;
  models: Record<ModelKey, { status: ModelState; detail: string }>;
}

export interface Prediction {
  model: ModelKey;
  label: "NORMAL" | "PNEUMONIA";
  confidence: number;
  pneumonia_probability: number;
  threshold: number;
  heatmap: string | null;
  heatmap_error: string | null;
}

export class ApiError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.code = code;
  }
}

const BASE_URL: string = import.meta.env.VITE_API_BASE_URL ?? "";
const OFFLINE = "The API is not running. Start it with: python backend/app.py";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE_URL}${path}`, init);
  } catch {
    throw new ApiError("offline", OFFLINE);
  }
  // A proxy or static host may answer with HTML when the API is down.
  const body = await response.json().catch(() => null);
  if (body === null) throw new ApiError("offline", OFFLINE);
  if (!response.ok) {
    throw new ApiError(body.error?.code ?? "unknown", body.error?.message ?? "Request failed.");
  }
  return body as T;
}

export const getHealth = (): Promise<Health> => request<Health>("/api/health");

export function predict(image: File, model: ModelKey): Promise<Prediction> {
  const form = new FormData();
  form.append("image", image);
  form.append("model", model);
  return request<Prediction>("/api/predict", { method: "POST", body: form });
}
