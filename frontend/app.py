"""Flask frontend for EcoSort."""

import os
import requests
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:5001")


@app.route("/")
def home():
    """Display the scanning page."""
    return render_template("index.html")


@app.route("/results", methods=["POST"])
def results():
    """Send the captured image to the backend."""
    image = request.files.get("image")

    if not image or not image.filename:
        return jsonify({"error": "No image captured"}), 400

    try:
        response = requests.post(
            f"{BACKEND_URL}/scan",
            files={"image": (image.filename, image.stream, image.mimetype)},
            timeout=60,
        )
        return jsonify(response.json()), response.status_code
    except (requests.RequestException, ValueError):
        return jsonify({"error": "Backend unavailable"}), 503


@app.route("/scans/<scan_id>/action", methods=["PATCH"])
def record_action(scan_id):
    """Send recycling or repurposing actions to the backend."""
    try:
        response = requests.patch(
            f"{BACKEND_URL}/scans/{scan_id}/action",
            json=request.get_json(),
            timeout=10,
        )
        return jsonify(response.json()), response.status_code
    except (requests.RequestException, ValueError):
        return jsonify({"error": "Unable to save action"}), 503


@app.route("/dashboard")
def dashboard():
    """Display actual recycling and upcycling statistics."""
    try:
        response = requests.get(f"{BACKEND_URL}/stats", timeout=10)
        response.raise_for_status()
        return render_template("dashboard.html", stats=response.json())
    except (requests.RequestException, ValueError):
        return "Unable to load dashboard statistics.", 503


if __name__ == "__main__":
    app.run(port=5000)