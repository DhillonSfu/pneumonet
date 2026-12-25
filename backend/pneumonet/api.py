"""HTTP API: GET /api/health and POST /api/predict."""

from __future__ import annotations

import logging

from flask import Flask, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .config import Settings
from .model_store import MODEL_FILES, ModelStore, ModelUnavailableError
from .preprocessing import (
    PREPROCESSORS,
    UnreadableImageError,
    UnsupportedImageError,
    load_image,
)

log = logging.getLogger(__name__)


def error(status: int, code: str, message: str):
    return jsonify({"error": {"code": code, "message": message}}), status


def classify(probability: float, threshold: float) -> tuple[str, float]:
    """Turn P(pneumonia) into a label and the model's score for that label."""
    if probability >= threshold:
        return "PNEUMONIA", probability
    return "NORMAL", 1.0 - probability


def create_app(settings: Settings | None = None, store: ModelStore | None = None) -> Flask:
    settings = settings or Settings.from_env()
    store = store or ModelStore(settings.model_dir)

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    CORS(app, resources={r"/api/*": {"origins": list(settings.allowed_origins)}})

    @app.get("/api/health")
    def health():
        models = {}
        for key in MODEL_FILES:
            status = store.status(key)
            models[key] = {"status": status.status, "detail": status.detail}
        return jsonify({"status": "ok", "threshold": settings.threshold, "models": models})

    @app.post("/api/predict")
    def predict():
        upload = request.files.get("image")
        if upload is None:
            return error(400, "missing_image", "Send an image in the 'image' field.")
        key = request.form.get("model", "baseline")
        if key not in MODEL_FILES:
            return error(400, "invalid_model", "'model' must be 'baseline' or 'resnet'.")

        try:
            image = load_image(upload.read())
        except UnsupportedImageError as exc:
            return error(415, "unsupported_image", str(exc))
        except UnreadableImageError as exc:
            return error(422, "unreadable_image", str(exc))

        try:
            model = store.get(key)
        except ModelUnavailableError as exc:
            return error(503, f"model_{exc.status}", str(exc))

        batch = PREPROCESSORS[key](image)
        probability = float(model(batch, training=False)[0][0])
        label, confidence = classify(probability, settings.threshold)
        heatmap, heatmap_error = _explain(model, batch, key, label, image.size)
        return jsonify(
            {
                "model": key,
                "label": label,
                "confidence": confidence,
                "pneumonia_probability": probability,
                "threshold": settings.threshold,
                "heatmap": heatmap,
                "heatmap_error": heatmap_error,
            }
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error(413, "file_too_large", f"The limit is {settings.max_upload_mb} MB.")

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        return error(exc.code or 500, "http_error", exc.description or exc.name)

    @app.errorhandler(Exception)
    def unexpected(_):
        log.exception("Unhandled error")
        return error(500, "internal_error", "Something went wrong on the server.")

    return app


def _explain(model, batch, key, label, size) -> tuple[str | None, str | None]:
    """Grad-CAM is optional: if it fails, the prediction is still returned."""
    from .gradcam import TARGET_LAYERS, GradCamError, compute_heatmap, heatmap_to_data_url

    try:
        heatmap = compute_heatmap(model, batch, TARGET_LAYERS[key], label == "PNEUMONIA")
        return heatmap_to_data_url(heatmap, size), None
    except GradCamError as exc:
        return None, str(exc)
    except Exception:
        log.exception("Grad-CAM failed")
        return None, "The heatmap could not be created."
