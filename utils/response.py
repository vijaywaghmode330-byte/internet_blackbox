"""Standard API response format helpers."""

from flask import jsonify
from datetime import datetime, timezone


def success_response(data: dict, status: int = 200):
    """Wrap data in a standard success envelope."""
    return jsonify({
        "success": True,
        "data": data,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }), status


def error_response(message: str, status: int = 400):
    """Wrap error message in a standard error envelope."""
    return jsonify({
        "success": False,
        "error": message,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }), status