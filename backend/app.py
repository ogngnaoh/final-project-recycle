"""EcoSort backend: database health and image classification."""

import os

from dotenv import load_dotenv
from bson import ObjectId
from flask import Flask, jsonify, request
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


def action_error(status, code, message):
    return jsonify(error={"code": code, "message": message}), status


@app.patch("/scans/<scan_id>/action")
def record_action(scan_id):
    if not ObjectId.is_valid(scan_id):
        return action_error(400, "invalid_scan_id", "Invalid scan ID.")

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or data.get("action") not in (
        "Recycled",
        "Repurposed",
    ):
        return action_error(400, "invalid_action", "Choose Recycled or Repurposed.")

    action = data["action"]
    key = ObjectId(scan_id)
    try:
        result = db.scans.update_one(
            {"_id": key, "action": {"$in": [None, action]}},
            {"$set": {"action": action}},
        )
        if result.matched_count:
            return jsonify(scan_id=str(key), action=action)

        if db.scans.find_one({"_id": key}, {"_id": 1}) is None:
            return action_error(404, "scan_not_found", "Scan not found.")
    except PyMongoError:
        return action_error(503, "database_unavailable", "Unable to save action.")

    return action_error(
        409, "action_conflict", "This scan already has a different action."
    )
