"""
Sentiment Analysis Route
POST /api/v1/sentiment/analyze

Uses VADER (best for social media) + TextBlob ensemble for higher accuracy.
Returns: positive / negative / neutral with confidence scores.
"""

from flask import Blueprint, request, jsonify
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
from utils.validators import validate_text_input
from utils.response import success_response, error_response
import logging

sentiment_bp = Blueprint("sentiment", __name__)
vader = SentimentIntensityAnalyzer()

logger = logging.getLogger(__name__)


def ensemble_sentiment(text: str) -> dict:
    """
    Combine VADER + TextBlob for more robust sentiment scoring.
    VADER handles slang, emojis, social media text well.
    TextBlob handles grammatically structured text well.
    Final label is decided by weighted average.
    """
    # ── VADER scores ──────────────────────────────────────────────────────
    vader_scores = vader.polarity_scores(text)
    vader_compound = vader_scores["compound"]  # -1.0 to +1.0

    # ── TextBlob scores ───────────────────────────────────────────────────
    blob = TextBlob(text)
    tb_polarity = blob.sentiment.polarity        # -1.0 to +1.0
    tb_subjectivity = blob.sentiment.subjectivity  # 0 (objective) to 1 (subjective)

    # ── Weighted ensemble (VADER 60%, TextBlob 40%) ───────────────────────
    combined_score = (vader_compound * 0.6) + (tb_polarity * 0.4)

    # ── Label assignment ──────────────────────────────────────────────────
    if combined_score >= 0.05:
        label = "positive"
    elif combined_score <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    # ── Confidence (normalize combined_score to 0-100%) ───────────────────
    confidence = round(min(abs(combined_score) * 100, 100), 2)

    return {
        "label": label,
        "confidence": confidence,
        "scores": {
            "positive": round(vader_scores["pos"] * 100, 2),
            "negative": round(vader_scores["neg"] * 100, 2),
            "neutral":  round(vader_scores["neu"] * 100, 2),
        },
        "compound_score": round(combined_score, 4),
        "subjectivity": round(tb_subjectivity, 4),
        "subjectivity_label": "subjective" if tb_subjectivity > 0.5 else "objective",
        "engines": {
            "vader_compound": round(vader_compound, 4),
            "textblob_polarity": round(tb_polarity, 4)
        }
    }


# ── POST /api/v1/sentiment/analyze ────────────────────────────────────────
@sentiment_bp.route("/analyze", methods=["POST"])
def analyze_sentiment():
    """
    Analyze sentiment of a single text.

    Request body (JSON):
    {
        "text": "This is amazing news for the country!"
    }

    Response:
    {
        "success": true,
        "data": {
            "label": "positive",
            "confidence": 87.5,
            "scores": { "positive": 72.0, "negative": 5.0, "neutral": 23.0 },
            "compound_score": 0.8750,
            "subjectivity": 0.6,
            "subjectivity_label": "subjective",
            "engines": { "vader_compound": 0.89, "textblob_polarity": 0.85 }
        }
    }
    """
    body = request.get_json()
    err = validate_text_input(body, "text")
    if err:
        return error_response(err, 400)

    text = body["text"].strip()
    logger.info(f"Sentiment analysis requested | chars={len(text)}")

    result = ensemble_sentiment(text)
    return success_response(result)


# ── POST /api/v1/sentiment/batch ──────────────────────────────────────────
@sentiment_bp.route("/batch", methods=["POST"])
def batch_sentiment():
    """
    Analyze sentiment for multiple texts at once.

    Request body (JSON):
    {
        "texts": ["Text one here", "Another text", "And more..."]
    }
    Max 50 items per batch.
    """
    body = request.get_json()
    if not body or "texts" not in body:
        return error_response("'texts' array is required", 400)

    texts = body["texts"]
    if not isinstance(texts, list) or len(texts) == 0:
        return error_response("'texts' must be a non-empty array", 400)
    if len(texts) > 50:
        return error_response("Max 50 texts per batch request", 400)

    results = []
    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            results.append({"index": i, "error": "Invalid or empty text"})
            continue
        sentiment = ensemble_sentiment(text.strip())
        results.append({"index": i, "text_preview": text[:60], **sentiment})

    summary = {
        "total": len(results),
        "positive": sum(1 for r in results if r.get("label") == "positive"),
        "negative": sum(1 for r in results if r.get("label") == "negative"),
        "neutral":  sum(1 for r in results if r.get("label") == "neutral"),
    }

    logger.info(f"Batch sentiment | count={len(texts)} | summary={summary}")
    return success_response({"results": results, "summary": summary})