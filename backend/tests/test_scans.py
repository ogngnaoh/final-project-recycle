from datetime import datetime

import mongomock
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


def test_missing_recommendation_is_not_saved():
    db = mongomock.MongoClient().ecosort
    result = {"status": "identified", "category": "metal"}

    assert save_scan(db, result) is None
    assert db.scans.count_documents({}) == 0
