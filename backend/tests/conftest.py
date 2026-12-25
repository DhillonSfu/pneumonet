import io

import numpy as np
import pytest
from PIL import Image

from pneumonet import create_app
from pneumonet.config import Settings

LFS_POINTER = (
    b"version https://git-lfs.github.com/spec/v1\n"
    b"oid sha256:0000000000000000000000000000000000000000000000000000000000000000\nsize 80025240\n"
)


def encode(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    return buffer.getvalue()


@pytest.fixture
def noise_image() -> Image.Image:
    """Random pixels. No patient images are used in the tests."""
    pixels = np.random.default_rng(0).integers(0, 256, (260, 320, 3), dtype="uint8")
    return Image.fromarray(pixels)


@pytest.fixture
def model_dir(tmp_path):
    return tmp_path


@pytest.fixture
def client(model_dir):
    return create_app(Settings(model_dir=model_dir, max_upload_mb=1)).test_client()


@pytest.fixture
def send(client):
    def _send(data: bytes, model: str = "baseline", name: str = "xray.png"):
        form = {"image": (io.BytesIO(data), name), "model": model}
        return client.post("/api/predict", data=form)

    return _send
