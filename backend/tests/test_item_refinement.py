"""Offline regression tests for additive item recognition and scan compatibility."""

from copy import deepcopy
from io import BytesIO
import json
from unittest.mock import Mock

from flask import Flask, jsonify
import mongomock
import numpy as np
from PIL import Image
import pytest

from ml.classifier import ImageClassifier
from ml.errors import ModelUnavailableError
from ml.item_catalog import ITEM_TYPES
from ml.refinement import ItemRefiner
from ml.routes import create_classification_blueprint
from scans import save_scan
from seed import seed_recommendations

SUPPORTED_ITEMS = (
    ("beverage_can", "metal"),
    ("food_can", "metal"),
    ("glass_bottle", "glass"),
    ("glass_jar", "glass"),
    ("paper_sheet", "paper"),
    ("newspaper", "paper"),
    ("cardboard_box", "paper"),
    ("cardboard_tube", "paper"),
    ("plastic_bottle", "plastic_bottle"),
    ("plastic_food_container", "plastic_other"),
    ("plastic_cup", "plastic_other"),
    ("food_scraps", "organic"),
    ("leaf", "organic"),
)


@pytest.fixture
def image_bytes():
    """Generate an ordinary image without network or model fixtures."""
    output = BytesIO()
    Image.new("RGB", (12, 8), "red").save(output, format="PNG")
    return output.getvalue()


def base_result(category="metal"):
    """Use the existing broad-category contract, including its model score."""
    material = {
        "metal": "Metal",
        "glass": "Glass",
        "paper": "Paper",
        "plastic_bottle": "Plastic",
        "plastic_other": "Plastic",
        "organic": "Organic",
    }[category]
    return {
        "status": "identified",
        "category": category,
        "item": f"Broad {category} item",
        "material": material,
        "confidence": 0.91,
        "reason": None,
        "candidates": [{"label": category, "score": 0.91}],
        "model": {"id": "original-broad-model", "revision": "pinned-revision"},
    }


def scores_for(key, score=0.4, others=-0.5):
    """Make similarities in the model's catalog order."""
    scores = np.full(len(ITEM_TYPES), others, dtype=np.float64)
    index = next(index for index, item in enumerate(ITEM_TYPES) if item.key == key)
    scores[index] = score
    return scores


def predictor_for(scores):
    predictor = Mock()
    predictor.predict.return_value = scores
    return predictor


def assert_base_preserved(result, original, *, refined=False):
    """Only the display item can change when an item type is accepted."""
    for key, value in original.items():
        if key != "item" or not refined:
            assert result[key] == value
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("key,category", SUPPORTED_ITEMS)
def test_supported_items_refine_without_changing_recommendation_keys(
    image_bytes, key, category
):
    catalog_item = next(item for item in ITEM_TYPES if item.key == key)
    assert catalog_item.category == category
    assert catalog_item.description
    original = base_result(category)
    unchanged = deepcopy(original)
    predictor = predictor_for(scores_for(key))

    result = ItemRefiner(predictor).refine(image_bytes, original)

    assert result["item_type"] == key
    assert result["item"] == catalog_item.item
    assert result["refinement"]["status"] == "identified"
    assert result["refinement"]["reason"] is None
    assert result["refinement"]["model"]
    assert result["refinement"]["candidates"]
    assert_base_preserved(result, unchanged, refined=True)
    assert original == unchanged
    predictor.predict.assert_called_once()
    image = predictor.predict.call_args.args[0]
    assert isinstance(image, Image.Image)
    assert image.mode == "RGB"


def test_detail_score_is_not_reused_as_broad_confidence(image_bytes):
    result = ItemRefiner(predictor_for(scores_for("beverage_can", 0.35))).refine(
        image_bytes, base_result()
    )

    assert result["confidence"] == 0.91
    assert result["model"]["id"] == "original-broad-model"
    assert result["material"] == "Metal"


@pytest.mark.parametrize(
    "key,score,others,reason",
    [
        ("beverage_can", 0.05, -0.5, "low_similarity"),
        ("beverage_can", 0.4, 0.39, "ambiguous_item"),
        ("beverage_can", 0.4, 0.4, "ambiguous_item"),
        ("glass_jar", 0.4, -0.5, "category_conflict"),
    ],
)
def test_unreliable_refinement_keeps_original_broad_result(
    image_bytes, key, score, others, reason
):
    original = base_result()
    result = ItemRefiner(predictor_for(scores_for(key, score, others))).refine(
        image_bytes, original
    )

    assert result["item_type"] is None
    assert result["refinement"]["status"] != "identified"
    assert result["refinement"]["reason"] == reason
    assert_base_preserved(result, original)


def test_strong_negative_class_is_not_forced_into_a_supported_subtype(image_bytes):
    negative = next(item for item in ITEM_TYPES if item.category is None)
    original = base_result()
    result = ItemRefiner(predictor_for(scores_for(negative.key))).refine(
        image_bytes, original
    )

    assert result["item_type"] is None
    assert result["refinement"]["reason"] == "unsupported_item"
    assert_base_preserved(result, original)


def test_uncertain_base_is_not_rescued_or_sent_to_detail_predictor(image_bytes):
    original = base_result()
    original.update(
        status="uncertain",
        category=None,
        material=None,
        item="Unknown item",
        reason="low_confidence",
    )
    predictor = predictor_for(scores_for("beverage_can", 1))

    result = ItemRefiner(predictor).refine(image_bytes, original)

    assert result["item_type"] is None
    assert result["refinement"]["status"] == "skipped"
    assert result["refinement"]["reason"] == "base_uncertain"
    assert_base_preserved(result, original)
    predictor.predict.assert_not_called()


def test_similarity_and_margin_threshold_boundaries_are_inclusive(image_bytes):
    scores = scores_for("beverage_can", 0.25, 0.125)
    result = ItemRefiner(
        predictor_for(scores), min_similarity=0.25, min_margin=0.125
    ).refine(image_bytes, base_result())

    assert result["item_type"] == "beverage_can"


def test_negative_cosine_similarity_is_valid_when_configured(image_bytes):
    result = ItemRefiner(
        predictor_for(scores_for("beverage_can", -0.125)),
        min_similarity=-0.25,
    ).refine(image_bytes, base_result())

    assert result["item_type"] == "beverage_can"


@pytest.mark.parametrize(
    "name,value",
    [
        ("min_similarity", -1.01),
        ("min_similarity", 1.01),
        ("min_similarity", float("nan")),
        ("min_similarity", float("inf")),
        ("min_margin", -0.01),
        ("min_margin", 2.01),
        ("min_margin", float("nan")),
        ("min_margin", float("inf")),
    ],
)
def test_invalid_refinement_thresholds_are_rejected(name, value):
    with pytest.raises(ValueError):
        ItemRefiner(Mock(), **{name: value})


@pytest.mark.parametrize(
    "invalid",
    [
        "empty",
        "wrong_length",
        "batched",
        "nan",
        "infinity",
        "above_one",
        "below_minus_one",
        "text",
        "mapping",
    ],
)
def test_invalid_detail_outputs_fall_back_without_leaking_details(image_bytes, invalid):
    scores = scores_for("beverage_can")
    if invalid == "empty":
        scores = []
    elif invalid == "wrong_length":
        scores = scores[:-1]
    elif invalid == "batched":
        scores = scores[None, :]
    elif invalid == "text":
        scores = ["private model output"] * len(ITEM_TYPES)
    elif invalid == "mapping":
        scores = {"private model output": scores.tolist()}
    else:
        scores[0] = {
            "nan": float("nan"),
            "infinity": float("inf"),
            "above_one": 1.01,
            "below_minus_one": -1.01,
        }[invalid]
    original = base_result()

    result = ItemRefiner(predictor_for(scores)).refine(image_bytes, original)

    assert result["item_type"] is None
    assert result["refinement"]["status"] == "unavailable"
    assert result["refinement"]["reason"] == "model_unavailable"
    assert "private model output" not in json.dumps(result)
    assert_base_preserved(result, original)


@pytest.mark.parametrize(
    "error",
    [
        ModelUnavailableError("private model path or error"),
        RuntimeError("private model path or error"),
    ],
)
def test_predictor_failure_preserves_broad_result(image_bytes, error):
    predictor = Mock()
    predictor.predict.side_effect = error
    original = base_result()

    result = ItemRefiner(predictor).refine(image_bytes, original)

    assert result["item_type"] is None
    assert result["refinement"]["status"] == "unavailable"
    assert result["refinement"]["reason"] == "model_unavailable"
    assert "private model path or error" not in json.dumps(result)
    assert_base_preserved(result, original)


def test_missing_predictor_method_preserves_broad_result(image_bytes):
    original = base_result()
    result = ItemRefiner(object()).refine(image_bytes, original)

    assert result["item_type"] is None
    assert result["refinement"]["status"] == "unavailable"
    assert result["refinement"]["reason"] == "model_unavailable"
    assert_base_preserved(result, original)


def test_explicitly_disabled_refinement_retains_existing_classifier_contract(
    image_bytes,
):
    broad_predictor = predictor_for([[0.9, 0.1, 0, 0, 0, 0, 0]])
    result = ImageClassifier(broad_predictor, refiner=None).classify(image_bytes)

    assert result["status"] == "identified"
    assert result["category"] == "metal"
    assert result["item"] == "Metal item"
    assert result["confidence"] == 0.9
    assert "item_type" not in result
    assert "refinement" not in result


def test_auto_mode_falls_back_when_optional_weights_are_not_installed(
    image_bytes, monkeypatch, tmp_path
):
    monkeypatch.delenv("ML_ITEM_REFINEMENT", raising=False)
    monkeypatch.setenv("ML_ITEM_MODEL_PATH", str(tmp_path / "absent.onnx"))
    broad_predictor = predictor_for([[0.9, 0.1, 0, 0, 0, 0, 0]])
    baseline = ImageClassifier(broad_predictor, refiner=None).classify(image_bytes)
    result = ImageClassifier(broad_predictor).classify(image_bytes)

    assert result["refinement"]["status"] == "unavailable"
    assert result["item_type"] is None
    assert {key: result[key] for key in baseline} == baseline


def test_environment_can_disable_default_refinement(image_bytes, monkeypatch):
    monkeypatch.setenv("ML_ITEM_REFINEMENT", "off")
    result = ImageClassifier(predictor_for([[0.9, 0.1, 0, 0, 0, 0, 0]])).classify(
        image_bytes
    )
    assert result["item"] == "Metal item"
    assert "refinement" not in result


def make_scan_client(broad_scores, detail_scores):
    """Exercise real route/classifier/scan adapters with only inference faked."""
    database = mongomock.MongoClient().ecosort
    seed_recommendations(database)
    detail_predictor = predictor_for(detail_scores)
    classifier = ImageClassifier(
        predictor_for([broad_scores]), refiner=ItemRefiner(detail_predictor)
    )
    application = Flask(__name__)
    application.register_blueprint(
        create_classification_blueprint(
            classifier=classifier,
            scan_handler=lambda result: jsonify(save_scan(database, result)),
        )
    )
    return application.test_client(), database, detail_predictor


def upload(client, image_bytes, path):
    return client.post(path, data={"image": (BytesIO(image_bytes), "item.png")})


def test_subtype_survives_classify_and_scan_with_existing_guidance(image_bytes):
    client, database, _ = make_scan_client(
        [0.9, 0.1, 0, 0, 0, 0, 0], scores_for("beverage_can")
    )
    classified = upload(client, image_bytes, "/classify")
    assert classified.status_code == 200
    classification = classified.get_json()
    assert classification["item_type"] == "beverage_can"
    assert database.scans.count_documents({}) == 0

    scanned = upload(client, image_bytes, "/scan")

    assert scanned.status_code == 200
    response = scanned.get_json()
    for key, value in classification.items():
        assert response[key] == value
    assert response["category"] == "metal"
    assert response["material"] == "Metal"
    assert response["confidence"] == 0.9
    assert response["disposal"]["instructions"]
    assert len(response["crafts"]) == 2
    assert response["scan_id"]
    assert database.scans.count_documents({}) == 1
    assert database.scans.find_one()["item"] == response["item"]


def test_uncertain_base_scan_stays_uncertain_and_does_not_write(image_bytes):
    client, database, detail_predictor = make_scan_client(
        [0.6, 0.4, 0, 0, 0, 0, 0], scores_for("beverage_can", 1)
    )

    response = upload(client, image_bytes, "/scan")

    assert response.status_code == 200
    result = response.get_json()
    assert result["status"] == "uncertain"
    assert result["category"] is None
    assert result["material"] is None
    assert result["item_type"] is None
    assert result["refinement"]["reason"] == "base_uncertain"
    assert "disposal" not in result
    assert "crafts" not in result
    assert "scan_id" not in result
    assert database.scans.count_documents({}) == 0
    detail_predictor.predict.assert_not_called()
