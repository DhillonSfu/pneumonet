"""Image validation and preprocessing.

Serving has to repeat exactly what training did. The two models were trained on
differently scaled inputs, so each one has its own function here.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = (224, 224)
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_PIXELS = 50_000_000

# ImageNet channel means in BGR order, as used by Keras' ResNet50 preprocessing.
IMAGENET_BGR_MEANS = np.array([103.939, 116.779, 123.68], dtype="float32")


class UnsupportedImageError(ValueError):
    """The file is a real image, but not a JPEG or PNG."""


class UnreadableImageError(ValueError):
    """The file could not be decoded as an image."""


def load_image(data: bytes) -> Image.Image:
    """Decode upload bytes to RGB. The content is checked, not the file name."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise UnsupportedImageError("Only JPEG and PNG images are supported.")
            if image.width * image.height > MAX_PIXELS:
                raise UnreadableImageError("The image has too many pixels.")
            return image.convert("RGB")
    except (UnsupportedImageError, UnreadableImageError):
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise UnreadableImageError("The file could not be read as an image.") from exc


def _resize(image: Image.Image) -> np.ndarray:
    # Keras' flow_from_directory resizes with nearest-neighbour by default.
    return np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.NEAREST), dtype="float32")


def prepare_baseline(image: Image.Image) -> np.ndarray:
    """RGB scaled to [0, 1]."""
    return (_resize(image) / 255.0)[np.newaxis]


def prepare_resnet(image: Image.Image) -> np.ndarray:
    """BGR with ImageNet means removed. Matches Keras' resnet50.preprocess_input."""
    return (_resize(image)[..., ::-1] - IMAGENET_BGR_MEANS)[np.newaxis]


PREPROCESSORS = {"baseline": prepare_baseline, "resnet": prepare_resnet}
