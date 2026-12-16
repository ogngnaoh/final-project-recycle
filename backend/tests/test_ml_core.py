"""Offline tests of upload validation and the public classification contract."""

from io import BytesIO
import json
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from ml import preprocessing
from ml.catalog import MODEL_ID, MODEL_REVISION
from ml.classifier import ImageClassifier
from ml.errors import (
    ImageTooLargeError,
    InvalidImageError,
    ModelUnavailableError,
    UnsupportedImageError,
)
from ml.preprocessing import preprocess_image


def encode(image, image_format="PNG", **options):
    """Make small, real image files without external fixtures or downloads."""
    output = BytesIO()
    image.save(output, format=image_format, **options)
    return output.getvalue()


@pytest.fixture
def image_bytes():
    return encode(Image.new("RGB", (12, 8), (255, 0, 0)))


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_supported_images_have_correct_tensor_layout_and_normalization(image_format):
    raw = encode(Image.new("RGB", (8, 8), (255, 128, 0)), image_format)
    tensor = preprocess_image(raw)

    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert np.min(tensor) >= -1 and np.max(tensor) <= 1
    np.testing.assert_allclose(tensor[0, 100, 100], [1, 128 / 127.5 - 1, -1], atol=0.02)


@pytest.mark.parametrize("payload", [b"", None, "image.png", bytearray(b"image")])
def test_empty_or_non_bytes_input_is_rejected(payload):
    with pytest.raises(InvalidImageError):
        preprocess_image(payload)


@pytest.mark.parametrize("payload", [b"plain text", b"\xff\xd8broken jpeg"])
def test_arbitrary_data_is_not_accepted_as_an_image(payload):
    with pytest.raises(InvalidImageError):
        preprocess_image(payload)


@pytest.mark.parametrize("image_format", ["GIF", "BMP", "TIFF"])
def test_actual_decoded_format_is_checked(image_format):
    payload = encode(Image.new("RGB", (4, 4)), image_format)
    with pytest.raises(UnsupportedImageError):
        preprocess_image(payload)


@pytest.mark.parametrize("image_format,removed", [("JPEG", 30), ("PNG", 15)])
def test_truncated_files_are_rejected(image_format, removed):
    payload = encode(Image.new("RGB", (16, 16), "red"), image_format)
    with pytest.raises(InvalidImageError):
        preprocess_image(payload[:-removed])


def test_byte_limit_is_inclusive_and_checked_before_decode(monkeypatch, image_bytes):
    monkeypatch.setattr(preprocessing, "MAX_IMAGE_BYTES", len(image_bytes))
    assert preprocess_image(image_bytes).shape == (1, 224, 224, 3)
    with pytest.raises(ImageTooLargeError):
        preprocess_image(image_bytes + b"x")


def test_pixel_limit_is_inclusive(monkeypatch):
    monkeypatch.setattr(preprocessing, "MAX_IMAGE_PIXELS", 20)
    assert preprocess_image(encode(Image.new("RGB", (5, 4)))).shape[0] == 1
    with pytest.raises(ImageTooLargeError):
        preprocess_image(encode(Image.new("RGB", (7, 3))))


@pytest.mark.parametrize("size", [(3, 3), (5, 4)])
def test_pillow_decompression_warning_and_error_become_size_errors(monkeypatch, size):
    payload = encode(Image.new("RGB", size))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 8)
    with pytest.raises(ImageTooLargeError):
        preprocess_image(payload)


def test_center_crop_does_not_squash_or_keep_wide_borders():
    image = Image.new("RGB", (12, 4), "red")
    image.paste((0, 255, 0), (2, 0, 10, 4))

    tensor = preprocess_image(encode(image))

    np.testing.assert_array_equal(tensor[0, 112, 112], [-1, 1, -1])
    np.testing.assert_array_equal(tensor[0, 0, 0], [-1, 1, -1])
    np.testing.assert_array_equal(tensor[0, -1, -1], [-1, 1, -1])


def test_exif_rotation_is_applied_before_crop():
    image = Image.new("RGB", (8, 8), "red")
    image.paste((0, 0, 255), (4, 0, 8, 8))
    orientation = Image.Exif()
    orientation[274] = 6  # Rotate 90 degrees clockwise: left red becomes top red.

    tensor = preprocess_image(encode(image, exif=orientation))

    np.testing.assert_array_equal(tensor[0, 20, 112], [1, -1, -1])
    np.testing.assert_array_equal(tensor[0, 200, 112], [-1, -1, 1])


def test_transparency_is_composited_on_white():
    transparent = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    translucent = Image.new("RGBA", (4, 4), (255, 0, 0, 128))

    np.testing.assert_array_equal(preprocess_image(encode(transparent)), 1)
    np.testing.assert_allclose(
        preprocess_image(encode(translucent))[0, 0, 0],
        [1, 127 / 127.5 - 1, 127 / 127.5 - 1],
        atol=1e-7,
    )


def test_grayscale_is_converted_to_rgb():
    tensor = preprocess_image(encode(Image.new("L", (4, 4), 0)))
    np.testing.assert_array_equal(tensor, -1)


def test_animated_png_is_rejected():
    first = Image.new("RGB", (4, 4), "red")
    second = Image.new("RGB", (4, 4), "blue")
    payload = encode(first, save_all=True, append_images=[second], duration=100)
    with pytest.raises(UnsupportedImageError, match="Animated"):
        preprocess_image(payload)


@pytest.mark.parametrize(
    "index,label,category,item,material",
    [
        (0, "can", "metal", "Metal item", "Metal"),
        (1, "glass", "glass", "Glass item", "Glass"),
        (2, "organic", "organic", "Organic material", "Organic"),
        (3, "other", None, "Unknown item", None),
        (4, "paper", "paper", "Paper or cardboard", "Paper"),
        (5, "plastic_bottle", "plastic_bottle", "Plastic bottle", "Plastic"),
        (6, "plastic_other", "plastic_other", "Other plastic item", "Plastic"),
    ],
)
def test_every_model_label_has_a_conservative_public_mapping(
    image_bytes, baseline_refiner, index, label, category, item, material
):
    probabilities = np.zeros((1, 7))
    probabilities[0, index] = 1
    predictor = Mock()
    predictor.predict.return_value = probabilities

    result = ImageClassifier(predictor, refiner=baseline_refiner).classify(image_bytes)

    assert result["category"] == category
    assert result["item"] == item
    assert result["material"] == material
    assert result["status"] == ("uncertain" if label == "other" else "identified")
    assert result["reason"] == ("unsupported_item" if label == "other" else None)
    assert result["confidence"] == 1
    assert result["candidates"][0] == {"label": label, "score": 1.0}
    assert len(result["candidates"]) == 3
    assert result["model"] == {"id": MODEL_ID, "revision": MODEL_REVISION}
    assert "disposal" not in result and "crafts" not in result
    json.dumps(result, allow_nan=False)
    predictor.predict.assert_called_once()
    tensor = predictor.predict.call_args.args[0]
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32


@pytest.mark.parametrize(
    "scores,thresholds,reason",
    [
        ([0.6, 0.4, 0, 0, 0, 0, 0], {}, "low_confidence"),
        (
            [0.5, 0.45, 0.05, 0, 0, 0, 0],
            {"min_confidence": 0.45, "min_margin": 0.15},
            "ambiguous_prediction",
        ),
        ([0.2, 0.2, 0.2, 0.4, 0, 0, 0], {}, "unsupported_item"),
    ],
)
def test_uncertain_results_hide_recommendation_keys(
    image_bytes, baseline_refiner, scores, thresholds, reason
):
    predictor = Mock()
    predictor.predict.return_value = [scores]
    result = ImageClassifier(
        predictor, refiner=baseline_refiner, **thresholds
    ).classify(image_bytes)

    assert result["status"] == "uncertain"
    assert result["reason"] == reason
    assert result["category"] is None and result["material"] is None
    assert result["item"] == "Unknown item"
    assert result["confidence"] == max(scores)


def test_threshold_boundaries_are_inclusive_and_scores_are_not_softmaxed(
    image_bytes, baseline_refiner
):
    predictor = Mock()
    predictor.predict.return_value = [[0.75, 0.25, 0, 0, 0, 0, 0]]
    classifier = ImageClassifier(
        predictor, min_confidence=0.75, min_margin=0.5, refiner=baseline_refiner
    )

    result = classifier.classify(image_bytes)

    assert result["status"] == "identified"
    assert result["confidence"] == 0.75
    assert result["candidates"][1]["score"] == 0.25


def test_ties_use_stable_order_and_abstain(image_bytes, baseline_refiner):
    predictor = Mock()
    predictor.predict.return_value = [[0.5, 0.5, 0, 0, 0, 0, 0]]
    result = ImageClassifier(
        predictor, min_confidence=0.4, refiner=baseline_refiner
    ).classify(image_bytes)
    assert result["reason"] == "ambiguous_prediction"
    assert [value["label"] for value in result["candidates"]] == [
        "can",
        "glass",
        "organic",
    ]


@pytest.mark.parametrize(
    "probabilities",
    [
        [],
        [1, 0, 0, 0, 0, 0, 0],
        [[1, 0]],
        [[1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        [[float("nan"), 0, 0, 0, 0, 0, 0]],
        [[float("inf"), 0, 0, 0, 0, 0, 0]],
        [[0.9, 0.2, -0.1, 0, 0, 0, 0]],
        [[1.1, 0, 0, 0, 0, 0, 0]],
        [[0.2, 0.2, 0.2, 0, 0, 0, 0]],
        [["not-a-score", 0, 0, 0, 0, 0, 0]],
        [[1, 0], [1]],
        {"scores": [1, 0, 0, 0, 0, 0, 0]},
    ],
)
def test_invalid_model_outputs_fail_closed(
    image_bytes, baseline_refiner, probabilities
):
    predictor = Mock()
    predictor.predict.return_value = probabilities
    with pytest.raises(ModelUnavailableError, match="invalid probabilities"):
        ImageClassifier(predictor, refiner=baseline_refiner).classify(image_bytes)
    baseline_refiner.refine.assert_not_called()


@pytest.mark.parametrize("name", ["min_confidence", "min_margin"])
@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_thresholds_are_rejected(name, value):
    with pytest.raises(ValueError):
        ImageClassifier(Mock(), **{name: value})


def test_invalid_image_never_calls_either_stage(baseline_refiner):
    predictor = Mock()
    with pytest.raises(InvalidImageError):
        ImageClassifier(predictor, refiner=baseline_refiner).classify(b"not an image")
    predictor.predict.assert_not_called()
    baseline_refiner.refine.assert_not_called()
