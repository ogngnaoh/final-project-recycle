"""Unit tests for the EcoSort frontend."""

import io

from app import app


def test_home():
    client = app.test_client()
    response = client.get("/")

    assert response.status_code == 200
    assert b"Scan an item" in response.data


def test_results():
    client = app.test_client()

    response = client.post(
        "/results",
        data={"image": (io.BytesIO(b"test image"), "test.jpg")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200

    result = response.get_json()

    assert result["item"] == "Soda Can"
    assert result["material"] == "Aluminum"
    assert len(result["crafts"]) == 2


def test_results_without_image():
    client = app.test_client()
    response = client.post("/results")

    assert response.status_code == 400
    assert response.get_json()["error"] == "No image captured"


def test_dashboard():
    client = app.test_client()
    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"My Impact" in response.data
    assert b"Material Breakdown" in response.data
    assert b"Recent Activity" in response.data