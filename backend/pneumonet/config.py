"""Settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


@dataclass(frozen=True)
class Settings:
    model_dir: Path = BACKEND_DIR / "models"
    threshold: float = 0.5
    max_upload_mb: int = 10
    allowed_origins: tuple[str, ...] = DEFAULT_ORIGINS
    port: int = 5000

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if self.max_upload_mb < 1:
            raise ValueError("max_upload_mb must be at least 1")

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ
        origins = env.get("PNEUMONET_ALLOWED_ORIGINS", ",".join(DEFAULT_ORIGINS))
        return cls(
            model_dir=Path(env.get("PNEUMONET_MODEL_DIR", BACKEND_DIR / "models")),
            threshold=float(env.get("PNEUMONET_THRESHOLD", "0.5")),
            max_upload_mb=int(env.get("PNEUMONET_MAX_UPLOAD_MB", "10")),
            allowed_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            port=int(env.get("PNEUMONET_PORT", "5000")),
        )
