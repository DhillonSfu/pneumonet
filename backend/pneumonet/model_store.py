"""Find, check and load trained models.

If a model is not usable, the store says why. It never substitutes a made-up
prediction.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

LFS_HEADER = b"version https://git-lfs.github.com/spec/"
MODEL_FILES = {
    "baseline": ("baseline_model.h5", "baseline_model.keras"),
    "resnet": ("resnet_model.h5", "resnet_model.keras"),
}


class ModelUnavailableError(RuntimeError):
    def __init__(self, key: str, status: str, detail: str) -> None:
        super().__init__(detail)
        self.key = key
        self.status = status


@dataclass(frozen=True)
class ModelStatus:
    status: str  # "available", "missing", "lfs_pointer" or "load_error"
    detail: str


def is_lfs_pointer(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(len(LFS_HEADER)) == LFS_HEADER


class ModelStore:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self._lock = threading.Lock()
        self._loaded: dict[str, tuple[tuple, Any]] = {}
        self._failed: dict[str, tuple[tuple, str]] = {}

    def _find(self, key: str) -> Path | None:
        candidates = (self.model_dir / name for name in MODEL_FILES[key])
        return next((path for path in candidates if path.is_file()), None)

    @staticmethod
    def _version(path: Path) -> tuple:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)

    def status(self, key: str) -> ModelStatus:
        """Check the file without loading TensorFlow."""
        path = self._find(key)
        if path is None:
            return ModelStatus("missing", f"{MODEL_FILES[key][0]} is not installed.")
        if is_lfs_pointer(path):
            return ModelStatus(
                "lfs_pointer", f"{path.name} is a Git LFS pointer, not trained weights."
            )
        failed = self._failed.get(key)
        if failed and failed[0] == self._version(path):
            return ModelStatus("load_error", failed[1])
        return ModelStatus("available", f"{path.name} is installed.")

    def get(self, key: str) -> Any:
        """Return the loaded model. Replacing the file on disk triggers a reload."""
        with self._lock:
            status = self.status(key)
            if status.status != "available":
                raise ModelUnavailableError(key, status.status, status.detail)
            path = self._find(key)
            version = self._version(path)
            cached = self._loaded.get(key)
            if cached and cached[0] == version:
                return cached[1]
            try:
                import tensorflow as tf

                model = tf.keras.models.load_model(path, compile=False)
            except Exception as exc:
                log.exception("Could not load %s", path.name)
                detail = f"{path.name} could not be loaded."
                self._failed[key] = (version, detail)
                raise ModelUnavailableError(key, "load_error", detail) from exc
            log.info("Loaded %s", path.name)
            self._loaded[key] = (version, model)
            return model
