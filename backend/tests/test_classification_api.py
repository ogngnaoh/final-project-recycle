"""Classification API tests that require neither model weights nor MongoDB."""

import io
from pathlib import Path
import runpy
from unittest.mock import Mock, patch

import numpy as np
import pytest
from flask import Flask
from PIL import Image, PngImagePlugin

from ml import preprocessing
from ml.adjudication import CategoryAdjudicator
from ml.classifier import ImageClassifier
from ml.errors import (
    ImageTooLargeError,
    InvalidImageError,
    ModelUnavailableError,
    UnsupportedImageError,
)
from ml.item_catalog import ITEM_TYPES
from ml.preprocessing import MAX_IMAGE_BYTES
from ml.routes import MAX_REQUEST_BYTES, create_classification_blueprint


@pytest.fixture(name="classifier")
def classifier_fixture():
    """Supply a classifier with explicit, deterministic output."""
    classifier = Mock()
    classifier.classify.return_value = {
        "status": "identified",
        "category": "metal",
        "item": "Metal item",
        "material": "Metal",
        "confidence": 0.87,
    }
    return classifier


@pytest.fixture(name="client")
def client_fixture(classifier):
    """Register only the classification routes in an isolated Flask app."""
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(create_classification_blueprint(classifier))
    return app.test_client()


def upload(client, image_bytes=b"adapter test bytes", filename="photo.jpg"):
    """Send a multipart image without requiring a real inference runtime."""
    return client.post(
        "/classify",
        data={"image": (io.BytesIO(image_bytes), filename)},
        content_type="multipart/form-data",
    )


def test_classification_returns_result_and_passes_original_bytes(client, classifier):
    """The HTTP layer preserves the classifier contract and uploaded bytes."""
    image_bytes = b"\x00\xffsample image bytes"
    response = upload(client, image_bytes)

    assert response.status_code == 200
    assert response.get_json() == classifier.classify.return_value
    classifier.classify.assert_called_once_with(image_bytes)


def test_uncertainty_is_a_successful_inference(client, classifier):
    """An uncertain result must not become a fabricated disposal recommendation."""
    classifier.classify.return_value = {
        "status": "uncertain",
        "category": None,
        "item": "Unknown item",
        "material": None,
        "confidence": 0.24,
    }

    response = upload(client)

    assert response.status_code == 200
    assert response.get_json() == classifier.classify.return_value
    assert "disposal" not in response.get_json()


@pytest.mark.parametrize("data", [{}, {"image": "not a file"}])
def test_missing_image(client, classifier, data):
    """A missing file is rejected before inference."""
    response = client.post("/classify", data=data)

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "missing_image"
    classifier.classify.assert_not_called()


def test_missing_filename(client, classifier):
    """A multipart part without a filename is not an accepted upload."""
    response = upload(client, filename="")

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "missing_image"
    classifier.classify.assert_not_called()


@pytest.mark.parametrize(
    ("error_type", "status", "code"),
    [
        (InvalidImageError, 400, "invalid_image"),
        (ImageTooLargeError, 413, "image_too_large"),
        (UnsupportedImageError, 415, "unsupported_image"),
        (ModelUnavailableError, 503, "model_unavailable"),
    ],
)
def test_classifier_errors_use_safe_json(client, classifier, error_type, status, code):
    """Error categories are stable and internal exception details stay private."""
    private_detail = "/private/model/path: internal failure details"
    classifier.classify.side_effect = error_type(private_detail)

    response = upload(client)

    assert response.status_code == status
    error = response.get_json()["error"]
    assert error["code"] == code
    assert isinstance(error["message"], str)
    assert error["message"]
    assert private_detail not in response.get_data(as_text=True)


def test_empty_file_reaches_image_validation(client, classifier):
    """A named empty upload receives the classifier's invalid-image response."""
    classifier.classify.side_effect = InvalidImageError("Empty image.")

    response = upload(client, b"")

    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "invalid_image"
    classifier.classify.assert_called_once_with(b"")


def test_image_byte_limit_rejects_before_inference(client, classifier):
    """The file limit applies even when the complete request fits its allowance."""
    response = upload(client, b"x" * (MAX_IMAGE_BYTES + 1))

    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "image_too_large"
    classifier.classify.assert_not_called()


def test_image_at_byte_limit_reaches_classifier(client, classifier):
    """The byte boundary is inclusive and permits multipart envelope overhead."""
    image_bytes = b"x" * MAX_IMAGE_BYTES

    response = upload(client, image_bytes)

    assert response.status_code == 200
    classifier.classify.assert_called_once_with(image_bytes)


def test_request_limit_returns_json(client, classifier):
    """Oversized multipart bodies fail with JSON instead of Flask's HTML page."""
    response = upload(client, b"x" * (MAX_REQUEST_BYTES + 1))

    assert response.status_code == 413
    assert response.is_json
    assert response.get_json()["error"]["code"] == "image_too_large"
    classifier.classify.assert_not_called()


def test_default_classifier_is_lazy_and_reused(classifier):
    """App startup is lightweight and repeated requests share one classifier."""
    with patch("ml.routes.ImageClassifier", return_value=classifier) as constructor:
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.register_blueprint(create_classification_blueprint())
        client = app.test_client()
        constructor.assert_not_called()

        assert client.post("/classify").status_code == 400
        constructor.assert_not_called()
        assert upload(client).status_code == 200
        assert upload(client).status_code == 200

    constructor.assert_called_once_with()
    assert classifier.classify.call_count == 2


def test_default_classifier_initialization_error_is_safe():
    """A model configuration failure on first use remains a controlled error."""
    with patch(
        "ml.routes.ImageClassifier",
        side_effect=ModelUnavailableError("Private initialization details"),
    ):
        app = Flask(__name__)
        app.config["TESTING"] = True
        app.register_blueprint(create_classification_blueprint())
        response = upload(app.test_client())

    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "model_unavailable"
    assert "Private initialization details" not in response.get_data(as_text=True)


def encoded_image(image_format="PNG", size=(8, 8), **options):
    """Encode real pixels for tests spanning multipart parsing and decoding."""
    output = io.BytesIO()
    Image.new("RGB", size, (255, 128, 0)).save(output, format=image_format, **options)
    return output.getvalue()


@pytest.fixture(name="predictor")
def predictor_fixture():
    """Replace only inference so the real classifier and decoder are exercised."""
    predictor = Mock()
    predictor.predict.return_value = [[0.9, 0.1, 0, 0, 0, 0, 0]]
    return predictor


@pytest.fixture(name="decoding_client")
def decoding_client_fixture(predictor, baseline_refiner):
    """Build a route with real image validation and probability interpretation."""
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(
        create_classification_blueprint(
            ImageClassifier(predictor, refiner=baseline_refiner)
        )
    )
    return app.test_client()


def item_scores(item_type, similarity):
    """Supply one deterministic item winner without installed model weights."""
    scores = np.full(len(ITEM_TYPES), 0.03)
    index = next(
        index for index, item in enumerate(ITEM_TYPES) if item.key == item_type
    )
    scores[index] = similarity
    return scores


@pytest.mark.parametrize("failure_stage", ["primary", "context"])
def test_required_model_failure_returns_safe_503(predictor, failure_stage):
    """Required adjudication failures cannot escape as baseline HTTP successes."""
    private_detail = "/private/model/path: internal failure details"
    item_predictor = Mock()
    context_predictor = Mock()
    if failure_stage == "primary":
        item_predictor.predict.side_effect = ModelUnavailableError(private_detail)
    else:
        item_predictor.predict.return_value = item_scores("glass_bottle", 0.11)
        context_predictor.side_effect = ModelUnavailableError(private_detail)
    classifier = ImageClassifier(
        predictor,
        refiner=CategoryAdjudicator(
            item_predictor, context_predictor=context_predictor
        ),
    )
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(create_classification_blueprint(classifier))

    response = upload(app.test_client(), encoded_image())

    assert response.status_code == 503
    assert response.is_json
    assert response.get_json() == {
        "error": {
            "code": "model_unavailable",
            "message": (
                "Image classification is temporarily unavailable. Please try again later."
            ),
        }
    }
    assert private_detail not in response.get_data(as_text=True)
    predictor.predict.assert_called_once()
    if failure_stage == "primary":
        item_predictor.predict.assert_called_once()
        context_predictor.assert_not_called()
    else:
        assert item_predictor.predict.call_count == 2
        context_predictor.assert_called_once()


def test_api_returns_required_adjudication_result(predictor):
    """The real classifier exposes the adjudicated category and baseline evidence."""
    item_predictor = Mock()
    item_predictor.predict.return_value = item_scores("plastic_bottle", 0.2)
    context_predictor = Mock()
    classifier = ImageClassifier(
        predictor,
        refiner=CategoryAdjudicator(
            item_predictor, context_predictor=context_predictor
        ),
    )
    app = Flask(__name__)
    app.config["TESTING"] = True
    app.register_blueprint(create_classification_blueprint(classifier))

    response = upload(app.test_client(), encoded_image())

    assert response.status_code == 200
    result = response.get_json()
    assert result["status"] == "identified"
    assert result["category"] == "plastic_bottle"
    assert result["baseline"]["category"] == "metal"
    assert result["decision"]["reason"] == "category_corrected"
    assert item_predictor.predict.call_count == 2
    context_predictor.assert_not_called()


@pytest.mark.parametrize("image_format", ["PNG", "JPEG"])
def test_real_image_flows_from_upload_to_rgb_tensor_and_category(
    decoding_client, predictor, image_format
):
    """Real multipart image bytes become the model's normalized RGB tensor."""
    response = upload(decoding_client, encoded_image(image_format))

    assert response.status_code == 200
    result = response.get_json()
    assert result["status"] == "identified"
    assert result["category"] == "metal"
    assert result["material"] == "Metal"
    assert result["confidence"] == 0.9
    predictor.predict.assert_called_once()
    tensor = predictor.predict.call_args.args[0]
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    np.testing.assert_allclose(tensor[0, 100, 100], [1, 128 / 127.5 - 1, -1], atol=0.02)


def test_compressed_png_metadata_limit_returns_json_without_inference(
    decoding_client, predictor
):
    """Pillow metadata expansion errors must become a safe client error."""
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("comment", "x" * (PngImagePlugin.MAX_TEXT_CHUNK + 1), zip=True)

    response = upload(decoding_client, encoded_image(pnginfo=metadata))

    assert response.status_code == 400
    assert response.is_json
    assert response.get_json()["error"]["code"] == "invalid_image"
    assert "PngImagePlugin" not in response.get_data(as_text=True)
    predictor.predict.assert_not_called()


def test_real_unsupported_format_preserves_415(decoding_client, predictor):
    """Decoder error translation preserves the unsupported-format category."""
    response = upload(decoding_client, encoded_image("BMP"), filename="image.jpg")

    assert response.status_code == 415
    assert response.get_json()["error"]["code"] == "unsupported_image"
    predictor.predict.assert_not_called()


def test_real_pixel_limit_preserves_413(decoding_client, predictor, monkeypatch):
    """Decoder error translation preserves the excessive-dimensions category."""
    monkeypatch.setattr(preprocessing, "MAX_IMAGE_PIXELS", 20)

    response = upload(decoding_client, encoded_image(size=(7, 3)))

    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "image_too_large"
    predictor.predict.assert_not_called()


def test_backend_registers_classifier_without_querying_database(
    predictor, baseline_refiner
):
    """The actual backend app exposes classification independently of MongoDB."""
    backend_file = Path(__file__).resolve().parents[1] / "app.py"
    with (
        patch("dotenv.load_dotenv"),
        patch("pymongo.MongoClient") as mongo,
        patch(
            "ml.routes.ImageClassifier",
            return_value=ImageClassifier(predictor, refiner=baseline_refiner),
        ),
    ):
        namespace = runpy.run_path(
            str(backend_file), run_name="ecosort_classification_registration_test"
        )
        app = namespace["app"]
        app.config["TESTING"] = True

        response = upload(app.test_client(), encoded_image())

    assert response.status_code == 200
    assert response.get_json()["category"] == "metal"
    predictor.predict.assert_called_once()
    mongo.return_value.__getitem__.return_value.command.assert_not_called()
