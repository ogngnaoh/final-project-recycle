from unittest.mock import patch

from pymongo.errors import ServerSelectionTimeoutError

from app import app, db


def test_health():
    with patch.object(db, "command") as command:
        response = app.test_client().get("/health")

    command.assert_called_once_with("ping")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_health_when_mongodb_is_unavailable():
    with patch.object(db, "command") as command:
        command.side_effect = ServerSelectionTimeoutError("MongoDB unavailable")
        response = app.test_client().get("/health")

    assert response.status_code == 503
    assert response.get_json() == {"status": "unavailable"}
