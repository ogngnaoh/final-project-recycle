from io import BytesIO
from unittest.mock import patch

import mongomock
import pytest
from pymongo.errors import ConnectionFailure

from app import app
from seed import seed_recommendations


@pytest.fixture
def db(monkeypatch):
    database = mongomock.MongoClient().ecosort
    monkeypatch.setattr("app.db", database)
    return database


def upload(result, path="/scan"):
    with patch("ml.routes.ImageClassifier.classify", return_value=result):
        return app.test_client().post(
            path, data={"image": (BytesIO(b"photo"), "photo.jpg")}
        )


def test_scan_returns_guidance_and_saves_once(db):
    seed_recommendations(db)
    result = {
        "status": "identified",
        "category": "paper",
        "item": "Paper or cardboard",
        "material": "Paper",
        "confidence": 0.92,
    }
    assert upload(result, "/classify").get_json() == result
    response = upload(result)
    assert response.status_code == 200
    data = response.get_json()
    assert data["scan_id"]
    assert data["confidence"] == 0.92
    assert data["disposal"]["instructions"]
    assert len(data["crafts"]) == 2
    assert db.scans.count_documents({}) == 1


def test_uncertain_result_requests_no_write(db):
    result = {"status": "uncertain", "category": None, "reason": "low_confidence"}
    assert upload(result).get_json() == result
    assert db.scans.count_documents({}) == 0


def test_missing_image():
    response = app.test_client().post("/scan")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "missing_image"


def test_unseeded_database(db):
    response = upload({"status": "identified", "category": "paper"})
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "missing_recommendation"


def test_database_unavailable():
    with patch("app.save_scan", side_effect=ConnectionFailure("private details")):
        response = upload({"status": "identified"})
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "database_unavailable"
    assert b"private details" not in response.data
