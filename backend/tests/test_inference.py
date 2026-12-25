"""End-to-end tests with untrained networks.

They prove that loading, inference and Grad-CAM run. They say nothing about accuracy.
"""

import base64
import io

import numpy as np
import pytest
from conftest import encode
from PIL import Image

from pneumonet.config import Settings
from pneumonet.model_store import MODEL_FILES, ModelStore
from pneumonet.preprocessing import PREPROCESSORS

tf = pytest.importorskip("tensorflow")
pytestmark = pytest.mark.tensorflow


@pytest.fixture(scope="module")
def untrained():
    from architectures import build_baseline, build_resnet

    tf.keras.utils.set_random_seed(1)
    return {"baseline": build_baseline(), "resnet": build_resnet(weights=None)[0]}


@pytest.mark.parametrize("key", ["baseline", "resnet"])
@pytest.mark.parametrize("suffix", ["h5", "keras"])
def test_prediction_from_a_saved_model(key, suffix, untrained, model_dir, send, noise_image):
    untrained[key].save(model_dir / f"{key}_model.{suffix}")
    response = send(encode(noise_image), model=key)
    body = response.get_json()
    assert response.status_code == 200, body
    assert set(body) == {
        "model",
        "label",
        "confidence",
        "pneumonia_probability",
        "threshold",
        "heatmap",
        "heatmap_error",
    }
    expected = float(untrained[key](PREPROCESSORS[key](noise_image), training=False)[0][0])
    assert body["pneumonia_probability"] == pytest.approx(expected, abs=1e-5)
    # An untrained network may have no supporting region; then the API must say so.
    if body["heatmap"] is None:
        assert body["heatmap_error"]
    else:
        overlay = Image.open(io.BytesIO(base64.b64decode(body["heatmap"].split(",")[1])))
        assert (overlay.size, overlay.mode) == (noise_image.size, "RGBA")


@pytest.mark.parametrize("key", ["baseline", "resnet"])
def test_gradcam_matches_a_reference_implementation(key, untrained, noise_image):
    from pneumonet.gradcam import TARGET_LAYERS, GradCamError, compute_heatmap

    model, batch = untrained[key], tf.constant(PREPROCESSORS[key](noise_image))
    position = [layer.name for layer in model.layers].index(TARGET_LAYERS[key])
    x = batch
    for layer in model.layers[: position + 1]:
        if not isinstance(layer, tf.keras.layers.InputLayer):
            x = layer(x, training=False)
    maps = tf.Variable(x)
    with tf.GradientTape() as tape:
        out = maps
        for layer in model.layers[position + 1 :]:
            out = layer(out, training=False)
    gradient = tape.gradient(out, maps).numpy()[0]
    cam = np.maximum((maps.numpy()[0] * gradient.mean(axis=(0, 1))).sum(axis=-1), 0)
    if cam.max() <= 0:
        with pytest.raises(GradCamError):
            compute_heatmap(model, batch, TARGET_LAYERS[key], positive=True)
    else:
        result = compute_heatmap(model, batch, TARGET_LAYERS[key], positive=True)
        np.testing.assert_allclose(result, cam / cam.max(), atol=1e-3)


def test_heatmap_survives_a_saturated_sigmoid(noise_image):
    """At probability 1.0 the sigmoid gradient is zero, but the logit gradient is not."""
    from pneumonet.gradcam import compute_heatmap

    layers = tf.keras.layers
    model = tf.keras.Sequential(
        [
            layers.Input((224, 224, 3)),
            layers.Conv2D(2, 3, kernel_initializer="ones", activation="relu", name="conv2d_3"),
            layers.GlobalAveragePooling2D(),
            layers.Dense(
                1,
                kernel_initializer="ones",
                bias_initializer=tf.keras.initializers.Constant(200.0),
                activation="sigmoid",
            ),
        ]
    )
    batch = PREPROCESSORS["baseline"](noise_image)
    assert float(model(batch)[0][0]) == 1.0
    assert compute_heatmap(model, batch, "conv2d_3", positive=True).max() == pytest.approx(1.0)


def test_a_corrupt_model_file_is_reported(send, client, model_dir, noise_image):
    (model_dir / "baseline_model.h5").write_bytes(b"not a model")
    assert send(encode(noise_image)).get_json()["error"]["code"] == "model_load_error"
    assert client.get("/api/health").get_json()["models"]["baseline"]["status"] == "load_error"


def test_parameter_counts(untrained):
    from architectures import build_resnet, unfreeze_top

    def trainable(model):
        return sum(int(np.prod(v.shape)) for v in model.trainable_variables)

    model, base = build_resnet(weights=None)
    assert untrained["baseline"].count_params() == 6_663_873
    assert model.count_params() == 23_850_113
    assert trainable(model) == 262_401
    assert trainable(unfreeze_top(model, base)) == 9_193_729


@pytest.mark.weights
@pytest.mark.parametrize("key", list(MODEL_FILES))
def test_trained_weights_load(key):
    store = ModelStore(Settings.from_env().model_dir)
    if store.status(key).status != "available":
        pytest.skip(f"trained {key} weights are not installed")
    assert store.get(key).output_shape == (None, 1)
