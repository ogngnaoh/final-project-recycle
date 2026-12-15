from unittest.mock import patch

import mongomock
import pytest
from bson import ObjectId
from pymongo.errors import ConnectionFailure

from app import app


@pytest.fixture
def db(monkeypatch):
    database = mongomock.MongoClient().ecosort
    monkeypatch.setattr("app.db", database)
    return database


@pytest.mark.parametrize("action", ["Recycled", "Repurposed"])
def test_record_action_and_retry(db, action):
    key = db.scans.insert_one({"action": None, "material": "Metal"}).inserted_id
    client = app.test_client()
    for _ in range(2):
        response = client.patch(f"/scans/{key}/action", json={"action": action})
        assert response.status_code == 200
        assert response.get_json() == {"scan_id": str(key), "action": action}

    assert db.scans.count_documents({}) == 1
    assert db.scans.find_one({"_id": key}) == {
        "_id": key,
        "action": action,
        "material": "Metal",
    }


def test_conflicting_action_keeps_original_choice(db):
    key = db.scans.insert_one({"action": "Recycled"}).inserted_id
    response = app.test_client().patch(
        f"/scans/{key}/action", json={"action": "Repurposed"}
    )
    assert response.status_code == 409
    assert db.scans.find_one({"_id": key})["action"] == "Recycled"


@pytest.mark.parametrize("data", [{}, [], {"action": "Trash"}])
def test_invalid_action(db, data):
    key = db.scans.insert_one({"action": None}).inserted_id
    response = app.test_client().patch(f"/scans/{key}/action", json=data)
    assert response.status_code == 400
    assert db.scans.find_one({"_id": key})["action"] is None


def test_invalid_and_missing_scans(db):
    client = app.test_client()
    data = {"action": "Recycled"}
    assert client.patch("/scans/bad-id/action", json=data).status_code == 400
    assert client.patch(f"/scans/{ObjectId()}/action", json=data).status_code == 404
    assert db.scans.count_documents({}) == 0


def test_database_error(db):
    with patch.object(db.scans, "update_one", side_effect=ConnectionFailure()):
        response = app.test_client().patch(
            f"/scans/{ObjectId()}/action", json={"action": "Recycled"}
        )
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "database_unavailable"
