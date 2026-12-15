"""Flask frontend for EcoSort."""

import os
import requests

from flask import Flask, jsonify, render_template, request
from mock_data import MOCK_STATS

app = Flask(__name__)

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:5001")


@app.route("/")
def home():
    """Display the scanning page."""
    return render_template("index.html")


@app.route("/results", methods=["POST"])
def results():
    """Send a captured image to the backend."""
    image = request.files.get("image")

    if not image or not image.filename:
        return jsonify({"error": "No image captured"}), 400

    try:
        response = requests.post(
            f"{BACKEND_URL}/classify",
            files={
                "image": (
                    image.filename,
                    image.stream,
                    image.content_type
                )
            },
            timeout=30
        )

        return jsonify(response.json()), response.status_code

    except (requests.RequestException, ValueError):
        return jsonify({"error": "Backend unavailable"}), 503


@app.route("/dashboard")
def dashboard():
    """Display recycling and upcycling statistics."""
    return render_template("dashboard.html", stats=MOCK_STATS)


if __name__ == "__main__":
    app.run(port=5000)