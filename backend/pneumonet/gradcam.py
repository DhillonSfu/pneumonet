"""Grad-CAM (Selvaraju et al., 2017).

Highlights the regions that pushed the model towards the class it predicted.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import tensorflow as tf
from PIL import Image

# Layer whose output has the last spatial feature maps in each model.
TARGET_LAYERS = {"baseline": "conv2d_3", "resnet": "resnet50"}


class GradCamError(RuntimeError):
    pass


def _logit(layer: tf.keras.layers.Dense, features: tf.Tensor) -> tf.Tensor:
    """Output of the final layer before its sigmoid.

    Near 0 or 1 the sigmoid is flat and its gradient vanishes, so confident
    predictions would give an empty map. The logit does not have that problem.
    """
    return (tf.matmul(features, layer.kernel) + layer.bias)[:, 0]


def compute_heatmap(
    model: tf.keras.Model, batch: np.ndarray, layer_name: str, positive: bool
) -> np.ndarray:
    """Return a 2D map in [0, 1]. `positive` is True when pneumonia was predicted."""
    layers = [layer for layer in model.layers if not isinstance(layer, tf.keras.layers.InputLayer)]
    if layer_name not in {layer.name for layer in layers}:
        raise GradCamError(f"Layer '{layer_name}' was not found in this model.")

    with tf.GradientTape() as tape:
        x = tf.convert_to_tensor(batch)
        for layer in layers[:-1]:
            x = layer(x, training=False)
            if layer.name == layer_name:
                feature_maps = x
                tape.watch(feature_maps)
        score = _logit(layers[-1], x)
        if not positive:
            score = -score

    gradients = tape.gradient(score, feature_maps)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(tf.reduce_sum(weights * feature_maps, axis=-1))[0].numpy()

    peak = float(heatmap.max())
    if not np.isfinite(peak) or peak <= 0.0:
        raise GradCamError("No region supported the predicted class.")
    return heatmap / peak


def _colour(values: np.ndarray) -> np.ndarray:
    """Dark blue to teal to yellow."""
    stops = np.array([0.0, 0.5, 1.0])
    palette = np.array([[20, 40, 110], [20, 170, 170], [255, 225, 70]], dtype="float32")
    return np.stack([np.interp(values, stops, palette[:, c]) for c in range(3)], axis=-1)


def heatmap_to_data_url(heatmap: np.ndarray, size: tuple[int, int]) -> str:
    """Encode the map as a transparent PNG that can sit on top of the X-ray."""
    small = Image.fromarray(np.uint8(heatmap * 255), mode="L")
    values = np.asarray(small.resize(size, Image.Resampling.BILINEAR), dtype="float32") / 255.0
    rgba = np.dstack([_colour(values), values * 0.65 * 255]).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
