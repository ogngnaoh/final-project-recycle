"""EcoSort backend: database health and image classification."""

import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from dashboard import get_stats
from ml.routes import create_classification_blueprint
from scans import save_scan

load_dotenv()

app = Flask(__name__)
mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(mongo_uri, timeoutMS=3000)
db = client[os.getenv("MONGO_DB", "ecosort")]


def handle_scan(result):
    try:
        response = save_scan(db, result)
    except PyMongoError:
        return jsonify(
            error={"code": "database_unavailable", "message": "Unable to save scan."}
        ), 503

    if response is None:
        return jsonify(
            error={
                "code": "missing_recommendation",
                "message": "No guidance available for this category.",
            }
        ), 503

    return jsonify(response)


app.register_blueprint(create_classification_blueprint(scan_handler=handle_scan))


@app.get("/stats")
def dashboard_stats():
    try:
        return jsonify(get_stats(db))
    except PyMongoError:
        return jsonify(
            error={"code": "database_unavailable", "message": "Unable to load stats."}
        ), 503


@app.get("/health")
def health():
    """Report MongoDB availability without loading the classification model."""
    try:
        db.command("ping")
    except PyMongoError:
        return jsonify({"status": "unavailable"}), 503

    return jsonify({"status": "ok"})
