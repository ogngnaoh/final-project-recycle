"""Unit tests for the EcoSort frontend."""

import io
from unittest.mock import patch

import requests
from app import app
from mock_data import MOCK_RESULT, MOCK_STATS


def test_home():
    response = app.test_client().get("/")
    assert response.status_code == 200


@patch("app.requests.post")
def test_results(mock_post):
    result = {**MOCK_RESULT, "status": "identified", "scan_id": "123"}
    mock_post.return_value.json.return_value = result
    mock_post.return_value.status_code = 200

    response = app.test_client().post(
        "/results",
        data={"image": (io.BytesIO(b"test image"), "test.jpg")},
    )

    assert response.status_code == 200
    assert response.get_json() == result
    mock_post.assert_called_once()


def test_results_without_image():
    response = app.test_client().post("/results")
    assert response.status_code == 400


@patch("app.requests.post")
def test_uncertain_result(mock_post):
    result = {"status": "uncertain", "category": None}
    mock_post.return_value.json.return_value = result
    mock_post.return_value.status_code = 200

    response = app.test_client().post(
        "/results",
        data={"image": (io.BytesIO(b"test image"), "test.jpg")},
    )

    assert response.status_code == 200
    assert response.get_json() == result


@patch("app.requests.patch")
def test_record_action(mock_patch):
    result = {"scan_id": "123", "action": "Recycled"}
    mock_patch.return_value.json.return_value = result
    mock_patch.return_value.status_code = 200

    response = app.test_client().patch(
        "/scans/123/action", json={"action": "Recycled"}
    )

    assert response.status_code == 200
    assert response.get_json() == result


@patch("app.requests.get")
def test_dashboard(mock_get):
    mock_get.return_value.json.return_value = MOCK_STATS

    response = app.test_client().get("/dashboard")

    assert response.status_code == 200
    assert b"My Impact" in response.data


@patch("app.requests.post")
def test_backend_unavailable(mock_post):
    mock_post.side_effect = requests.ConnectionError()

    response = app.test_client().post(
        "/results",
        data={"image": (io.BytesIO(b"test image"), "test.jpg")},
    )

    assert response.status_code == 503


@patch("app.requests.patch")
def test_action_unavailable(mock_patch):
    mock_patch.side_effect = requests.ConnectionError()

    response = app.test_client().patch(
        "/scans/123/action", json={"action": "Recycled"}
    )

    assert response.status_code == 503


@patch("app.requests.get")
def test_dashboard_unavailable(mock_get):
    mock_get.side_effect = requests.ConnectionError()

    response = app.test_client().get("/dashboard")

    assert response.status_code == 503