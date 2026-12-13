import os

from dotenv import load_dotenv
from flask import Flask, jsonify
from pymongo import MongoClient
from pymongo.errors import PyMongoError

load_dotenv()

app = Flask(__name__)
mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
client = MongoClient(mongo_uri, timeoutMS=3000)
db = client[os.getenv("MONGO_DB", "ecosort")]


@app.get("/health")
def health():
    try:
        db.command("ping")
    except PyMongoError:
        return jsonify({"status": "unavailable"}), 503

    return jsonify({"status": "ok"})
