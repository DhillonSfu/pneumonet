"""Load the Kaggle Chest X-Ray Images (Pneumonia) folders."""

from __future__ import annotations

from pathlib import Path

from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator

CLASSES = ["NORMAL", "PNEUMONIA"]  # index 1 is the positive class
# Small shifts only. No horizontal flip: it would put the heart on the wrong side.
AUGMENTATION = {
    "rotation_range": 10,
    "zoom_range": 0.1,
    "width_shift_range": 0.1,
    "height_shift_range": 0.1,
}


def load_split(data_dir: Path, split: str, model: str, batch_size: int = 32):
    if model == "baseline":
        scaling = {"rescale": 1.0 / 255}
    else:
        scaling = {"preprocessing_function": preprocess_input}
    training = split == "train"
    generator = ImageDataGenerator(**scaling, **(AUGMENTATION if training else {}))
    return generator.flow_from_directory(
        str(Path(data_dir) / split),
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode="binary",
        classes=CLASSES,
        shuffle=training,
    )
