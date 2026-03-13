"""
Internet Black Box - Python NLP/Sentiment API
Tilak Maharashtra Vidyapeeth University Project
Author: Deepak Bhandhari & Vijay Waghmode

Run with: python app.py
Node.js calls this via HTTP (axios/fetch) on port 5001
"""

from flask import Flask, jsonify
from flask_cors import CORS
from routes.sentiment import sentiment_bp
from routes.classification import classification_bp
from routes.viral_trend import viral_bp
from routes.misinformation import misinfo_bp
import logging

# ── App Setup ──────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)  # Allow Node.js backend to call this API

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# ── Register Blueprints (route groups) ────────────────────────────────────
app.register_blueprint(sentiment_bp, url_prefix="/api/v1/sentiment")
app.register_blueprint(classification_bp, url_prefix="/api/v1/classify")
app.register_blueprint(viral_bp, url_prefix="/api/v1/viral")
app.register_blueprint(misinfo_bp, url_prefix="/api/v1/misinfo")

# ── Health Check ──────────────────────────────────────────────────────────
@app.route("/api/v1/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "Internet Black Box NLP API",
        "version": "1.0.0"
    }), 200

# ── Error Handlers ────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Route not found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({
        "error": "Internal server error",
        "details": str(e)
    }), 500


# ── Run Server ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)