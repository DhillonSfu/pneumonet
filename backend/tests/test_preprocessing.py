import numpy as np
import pytest
from conftest import encode
from PIL import Image

from pneumonet.preprocessing import (
    UnreadableImageError,
    UnsupportedImageError,
    load_image,
    prepare_baseline,
    prepare_resnet,
)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P"])
def test_any_colour_mode_becomes_rgb(mode):
    assert load_image(encode(Image.new(mode, (40, 30)))).mode == "RGB"


def test_content_decides_the_type_not_the_name():
    with pytest.raises(UnsupportedImageError):
        load_image(encode(Image.new("RGB", (10, 10)), "GIF"))


@pytest.mark.parametrize("kind", ["empty", "text", "truncated"])
def test_unreadable_files_are_rejected(kind, noise_image):
    data = {"empty": b"", "text": b"not an image", "truncated": encode(noise_image)[:5000]}[kind]
    with pytest.raises(UnreadableImageError):
        load_image(data)


def test_baseline_input(noise_image):
    batch = prepare_baseline(noise_image)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 1.0


def test_resnet_input_is_not_scaled_to_0_1(noise_image):
    """Regression test: the original app gave ResNet50 the baseline's [0, 1] input."""
    batch = prepare_resnet(noise_image)
    assert batch.min() < -100 and batch.max() > 100


@pytest.mark.tensorflow
@pytest.mark.parametrize("model", ["baseline", "resnet"])
def test_serving_input_matches_the_training_pipeline(model, noise_image, tmp_path):
    data = pytest.importorskip("data")
    from pneumonet.preprocessing import PREPROCESSORS

    for name in ("NORMAL", "PNEUMONIA"):
        (tmp_path / "test" / name).mkdir(parents=True)
        noise_image.save(tmp_path / "test" / name / "image.png")
    trained_on, _ = next(data.load_split(tmp_path, "test", model))
    served = PREPROCESSORS[model](load_image(encode(noise_image)))
    np.testing.assert_allclose(served[0], trained_on[0], atol=1e-4)
