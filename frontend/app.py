"""Flask frontend for EcoSort."""

from flask import Flask, jsonify, render_template, request

from mock_data import MOCK_RESULT, MOCK_STATS

app = Flask(__name__)


@app.route("/")
def home():
    """Display the scanning page."""
    return render_template("index.html")


@app.route("/results", methods=["POST"])
def results():
    """Receive an image and return mock classification results."""
    image = request.files.get("image")

    if not image or not image.filename:
        return jsonify({"error": "No image captured"}), 400

    return jsonify(MOCK_RESULT)


@app.route("/dashboard")
def dashboard():
    """Display recycling and upcycling statistics."""
    return render_template("dashboard.html", stats=MOCK_STATS)


if __name__ == "__main__":
    app.run(port=5000)