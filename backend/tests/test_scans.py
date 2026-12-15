from datetime import datetime
from copy import deepcopy

import mongomock
import pytest
from bson import ObjectId

from scans import save_scan
from seed import seed_recommendations


def test_save_identified_scan():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    result = {
        "status": "identified",
        "category": "metal",
        "item": "Metal item",
        "material": "Metal",
        "confidence": 0.88,
    }

    response = save_scan(db, result)

    assert response["disposal"]["bin"]
    assert len(response["crafts"]) == 2
    scan = db.scans.find_one({"_id": ObjectId(response["scan_id"])})
    assert scan["category"] == "metal"
    assert scan["action"] is None
    assert isinstance(scan["scanned_at"], datetime)


def test_uncertain_scan_is_not_saved():
    db = mongomock.MongoClient().ecosort
    result = {"status": "uncertain", "category": None}

    assert save_scan(db, result) == result
    assert db.scans.count_documents({}) == 0


def test_corrected_category_keeps_score_origin_in_scan_history():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    result = {
        "status": "identified",
        "category": "metal",
        "item": "Beverage can",
        "material": "Metal",
        "item_type": "beverage_can",
        "confidence": 0.65,
        "confidence_source": "siglip_image_text_match",
        "confidence_type": "image_text_match",
        "model": {"id": "item-model"},
        "baseline": {"category": "plastic_other", "confidence": 0.85},
        "decision": {"reason": "category_corrected"},
    }
    response = save_scan(db, result)
    stored = db.scans.find_one({"_id": ObjectId(response["scan_id"])})
    for field in (
        "category",
        "item_type",
        "confidence",
        "confidence_source",
        "confidence_type",
        "model",
        "baseline",
        "decision",
    ):
        assert stored[field] == result[field]


def test_missing_recommendation_is_not_saved():
    db = mongomock.MongoClient().ecosort
    result = {"status": "identified", "category": "metal"}

    assert save_scan(db, result) is None
    assert db.scans.count_documents({}) == 0


def _plastic_result(**changes):
    result = {
        "status": "identified",
        "category": "plastic_other",
        "item": "Other plastic item",
        "material": "Plastic",
        "confidence": 0.8,
    }
    result.update(changes)
    return result


def test_bag_scan_keeps_broad_category_and_returns_film_guidance():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    response = save_scan(db, _plastic_result(item_type="plastic_bag"))

    assert response["category"] == "plastic_other"
    assert response["item"] == "Other plastic item"
    assert response["item_type"] == "plastic_bag"
    assert response["disposal"]["bin"] == "Store drop-off for accepted bags and film"
    assert "item_overrides" not in response
    stored = db.scans.find_one({"_id": ObjectId(response["scan_id"])})
    assert stored["category"] == "plastic_other"
    assert stored["item_type"] == "plastic_bag"


def test_conflicting_subtype_evidence_does_not_select_bag_guidance():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    result = _plastic_result(
        item_type=None,
        decision={
            "suggested_item_type": "plastic_bag",
            "views": [{"item_type": "plastic_bag"}, {"item_type": "plastic_cup"}],
        },
    )

    response = save_scan(db, result)

    assert response["status"] == "identified"
    assert response["item_type"] is None
    assert (
        response["disposal"]["bin"] == "Check whether the plastic is rigid or flexible"
    )
    assert response["decision"] == result["decision"]


def test_baseline_only_plastic_scan_uses_conditional_guidance():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)

    response = save_scan(db, _plastic_result())

    assert "item_type" not in response
    assert (
        response["disposal"]["bin"] == "Check whether the plastic is rigid or flexible"
    )
    stored = db.scans.find_one({"_id": ObjectId(response["scan_id"])})
    assert "item_type" not in stored


@pytest.mark.parametrize("item_type", ["plastic_bag", "unknown", ["plastic_bag"]])
def test_material_correction_clears_stale_subtype_but_preserves_evidence(item_type):
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    result = {
        "status": "identified",
        "category": "paper",
        "item": "Paper or cardboard",
        "material": "Paper",
        "confidence": 0.8,
        "item_type": item_type,
        "baseline": {"category": "plastic_other", "item_type": "plastic_bag"},
        "decision": {"suggested_item_type": "plastic_bag"},
    }
    unchanged = deepcopy(result)

    response = save_scan(db, result)

    assert result == unchanged
    assert response["item_type"] is None
    assert response["disposal"]["bin"] == "Mixed paper and cardboard"
    stored = db.scans.find_one({"_id": ObjectId(response["scan_id"])})
    assert stored["item_type"] is None
    assert stored["baseline"] == result["baseline"]
    assert stored["decision"] == result["decision"]


def test_missing_bag_guidance_does_not_save_scan():
    db = mongomock.MongoClient().ecosort
    seed_recommendations(db)
    db.recommendations.update_one(
        {"_id": "plastic_other"}, {"$unset": {"item_overrides": ""}}
    )

    assert save_scan(db, _plastic_result(item_type="plastic_bag")) is None
    assert db.scans.count_documents({}) == 0
