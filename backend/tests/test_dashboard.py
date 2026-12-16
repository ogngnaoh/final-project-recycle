from datetime import datetime, timezone
from unittest.mock import patch

import mongomock
import pytest
from pymongo.errors import ConnectionFailure

from app import app


@pytest.fixture
def db(monkeypatch):
    database = mongomock.MongoClient().ecosort
    monkeypatch.setattr("app.db", database)
    return database


def test_empty_dashboard(db):
    response = app.test_client().get("/stats")
    assert response.status_code == 200
    assert response.get_json() == {
        "scanned": 0,
        "recycled": 0,
        "repurposed": 0,
        "materials": {},
        "history": [],
    }


def test_stats_count_all_scans_and_show_five_most_recent(db):
    for day in [6, 2, 3, 4, 5, 1]:
        db.scans.insert_one(
            {
                "item": f"Item {day}",
                "material": "Glass" if day == 6 else "Metal",
                "action": None,
                "scanned_at": datetime(2026, 12, day, tzinfo=timezone.utc),
            }
        )
    db.scans.update_one({"item": "Item 1"}, {"$set": {"action": "Recycled"}})
    db.scans.update_one({"item": "Item 5"}, {"$set": {"action": "Repurposed"}})

    response = app.test_client().get("/stats")
    assert response.status_code == 200
    stats = response.get_json()
    assert stats["scanned"] == 6
    assert stats["recycled"] == 1
    assert stats["repurposed"] == 1
    assert stats["materials"] == {"Glass": 1, "Metal": 5}
    assert [row["item"] for row in stats["history"]] == [
        "Item 6",
        "Item 5",
        "Item 4",
        "Item 3",
        "Item 2",
    ]
    assert stats["history"][0] == {
        "item": "Item 6",
        "material": "Glass",
        "action": "Scanned",
    }
    assert stats["history"][1]["action"] == "Repurposed"


def test_stats_database_error(db):
    with patch.object(db.scans, "find", side_effect=ConnectionFailure()):
        response = app.test_client().get("/stats")
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "database_unavailable"
