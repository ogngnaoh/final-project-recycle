"""EcoSort backend: database health and image classification."""

import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from ml.routes import create_classification_blueprint

load_dotenv()

app = Flask(__name__)
app.register_blueprint(create_classification_blueprint())
mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(mongo_uri, timeoutMS=3000)
db = client[os.getenv("MONGO_DB", "ecosort")]


@app.get("/health")
def health():
    """Report MongoDB availability without loading the classification model."""
    try:
        db.command("ping")
    except PyMongoError:
        return jsonify({"status": "unavailable"}), 503

    return jsonify({"status": "ok"})
