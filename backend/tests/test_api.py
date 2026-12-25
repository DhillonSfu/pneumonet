import pytest
from conftest import LFS_POINTER, encode
from PIL import Image

from pneumonet.api import classify


def code(response) -> str:
    return response.get_json()["error"]["code"]


def test_health_reports_missing_models(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    assert {m["status"] for m in body["models"].values()} == {"missing"}


def test_health_detects_lfs_pointers(client, model_dir):
    (model_dir / "baseline_model.h5").write_bytes(LFS_POINTER)
    models = client.get("/api/health").get_json()["models"]
    assert models["baseline"]["status"] == "lfs_pointer"
    assert models["resnet"]["status"] == "missing"


def test_missing_weights_never_produce_a_prediction(send, noise_image):
    """Regression test: the original app returned a made-up label here."""
    response = send(encode(noise_image))
    assert response.status_code == 503
    assert code(response) == "model_missing"
    assert "label" not in response.get_json()


def test_lfs_pointer_never_produces_a_prediction(send, model_dir, noise_image):
    (model_dir / "resnet_model.h5").write_bytes(LFS_POINTER)
    response = send(encode(noise_image), model="resnet")
    assert (response.status_code, code(response)) == (503, "model_lfs_pointer")


def test_text_file_named_png_is_rejected(send):
    """Regression test: the original app answered this with 'PNEUMONIA, 92%'."""
    response = send(b"hello, this is not an image", name="xray.png")
    assert (response.status_code, code(response)) == (422, "unreadable_image")


def test_unsupported_format(send):
    response = send(encode(Image.new("RGB", (20, 20)), "BMP"), name="xray.png")
    assert (response.status_code, code(response)) == (415, "unsupported_image")


def test_missing_image_field(client):
    response = client.post("/api/predict", data={"model": "baseline"})
    assert (response.status_code, code(response)) == (400, "missing_image")


def test_unknown_model(send, noise_image):
    response = send(encode(noise_image), model="vgg")
    assert (response.status_code, code(response)) == (400, "invalid_model")


def test_upload_limit(send):
    response = send(b"0" * (1024 * 1024 + 1))
    assert (response.status_code, code(response)) == (413, "file_too_large")


def test_unknown_route_returns_json(client):
    assert code(client.get("/api/nope")) == "http_error"


def test_only_configured_origins_are_allowed(client):
    allowed = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    other = client.get("/api/health", headers={"Origin": "https://example.com"})
    assert allowed.headers["Access-Control-Allow-Origin"] == "http://localhost:5173"
    assert "Access-Control-Allow-Origin" not in other.headers


@pytest.mark.parametrize(
    ("probability", "label", "confidence"),
    [
        (0.5, "PNEUMONIA", 0.5),
        (0.49, "NORMAL", 0.51),
        (0.0, "NORMAL", 1.0),
        (1.0, "PNEUMONIA", 1.0),
    ],
)
def test_classification_threshold(probability, label, confidence):
    assert classify(probability, 0.5) == (label, pytest.approx(confidence))
