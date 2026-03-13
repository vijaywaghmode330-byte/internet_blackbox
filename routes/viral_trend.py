"""
Viral Trend Detection Route
POST /api/v1/viral/score

Computes a virality score for content based on:
- Engagement velocity (likes, shares, comments growth rate)
- Share-to-like ratio (high sharing = viral signal)
- Comment-to-view ratio (controversy/interest)
- Emotional intensity of text (strong emotions spread faster)
- Content recency (newer = higher weight)
- Keyword trending signals
"""

from flask import Blueprint, request, jsonify
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from utils.response import success_response, error_response
import math
import logging
from datetime import datetime, timezone

viral_bp = Blueprint("viral", __name__)
vader = SentimentIntensityAnalyzer()
logger = logging.getLogger(__name__)


# ── Virality Scoring Logic ─────────────────────────────────────────────────
def compute_virality_score(data: dict) -> dict:
    """
    Score from 0 to 100. Above 60 = trending. Above 80 = highly viral.

    Factors & weights:
      1. Share ratio       (shares/likes)          → 30%
      2. Comment rate      (comments/views)         → 20%
      3. Engagement rate   ((likes+shares)/views)   → 20%
      4. Emotional strength of text                → 15%
      5. Recency bonus     (hours since posted)     → 15%
    """
    likes    = max(int(data.get("likes", 0)), 0)
    shares   = max(int(data.get("shares", 0)), 0)
    comments = max(int(data.get("comments", 0)), 0)
    views    = max(int(data.get("views", 1)), 1)      # prevent division by zero
    text     = data.get("text", "")
    hours_ago = max(float(data.get("hours_ago", 24)), 0.1)

    # ── Factor 1: Share ratio (shares are strongest virality signal) ──────
    share_ratio = shares / max(likes, 1)
    share_score = min(share_ratio * 40, 100)  # cap at 100

    # ── Factor 2: Comment rate ────────────────────────────────────────────
    comment_rate = (comments / views) * 100
    comment_score = min(comment_rate * 5, 100)

    # ── Factor 3: Overall engagement rate ─────────────────────────────────
    engagement_rate = ((likes + shares) / views) * 100
    engagement_score = min(engagement_rate * 3, 100)

    # ── Factor 4: Emotional intensity of text ─────────────────────────────
    if text.strip():
        vader_scores = vader.polarity_scores(text)
        # Strong emotion (positive OR negative) spreads faster
        emotion_intensity = (abs(vader_scores["compound"]) * 100)
    else:
        emotion_intensity = 50.0  # neutral assumption if no text

    # ── Factor 5: Recency (logarithmic decay — older = lower score) ───────
    recency_score = max(100 - (math.log(hours_ago + 1, 2) * 15), 0)

    # ── Weighted composite score ──────────────────────────────────────────
    final_score = (
        share_score      * 0.30 +
        comment_score    * 0.20 +
        engagement_score * 0.20 +
        emotion_intensity * 0.15 +
        recency_score    * 0.15
    )
    final_score = round(min(final_score, 100), 2)

    # ── Trend label ───────────────────────────────────────────────────────
    if final_score >= 80:
        trend_label = "highly_viral"
        trend_emoji = "🔥"
    elif final_score >= 60:
        trend_label = "trending"
        trend_emoji = "📈"
    elif final_score >= 35:
        trend_label = "moderate"
        trend_emoji = "📊"
    else:
        trend_label = "low"
        trend_emoji = "📉"

    return {
        "virality_score": final_score,
        "trend_label": trend_label,
        "trend_indicator": trend_emoji,
        "breakdown": {
            "share_ratio_score":  round(share_score, 2),
            "comment_rate_score": round(comment_score, 2),
            "engagement_score":   round(engagement_score, 2),
            "emotion_intensity":  round(emotion_intensity, 2),
            "recency_score":      round(recency_score, 2),
        },
        "raw_metrics": {
            "likes": likes,
            "shares": shares,
            "comments": comments,
            "views": views,
            "hours_since_posted": hours_ago,
            "engagement_rate_pct": round(((likes + shares) / views) * 100, 4),
            "share_to_like_ratio": round(share_ratio, 4),
        }
    }


# ── POST /api/v1/viral/score ───────────────────────────────────────────────
@viral_bp.route("/score", methods=["POST"])
def viral_score():
    """
    Compute virality score for a piece of content.

    Request body (JSON):
    {
        "text": "Breaking: Scientists discover water on Mars!",
        "likes": 12000,
        "shares": 8500,
        "comments": 3200,
        "views": 250000,
        "hours_ago": 3
    }

    Response:
    {
        "success": true,
        "data": {
            "virality_score": 76.4,
            "trend_label": "trending",
            "trend_indicator": "📈",
            "breakdown": { ... },
            "raw_metrics": { ... }
        }
    }
    """
    body = request.get_json()
    if not body:
        return error_response("Request body is required", 400)

    if "views" not in body and "likes" not in body and "shares" not in body:
        return error_response(
            "At least one engagement metric (views, likes, shares, comments) is required", 400
        )

    logger.info(f"Viral score requested | views={body.get('views')} shares={body.get('shares')}")
    result = compute_virality_score(body)
    return success_response(result)


# ── POST /api/v1/viral/compare ────────────────────────────────────────────
@viral_bp.route("/compare", methods=["POST"])
def compare_content():
    """
    Compare virality of multiple content items and rank them.

    Request body:
    {
        "items": [
            { "id": "post_1", "text": "...", "likes": 500, "shares": 200, "views": 10000, "hours_ago": 5 },
            { "id": "post_2", "text": "...", "likes": 300, "shares": 800, "views": 5000,  "hours_ago": 2 }
        ]
    }
    """
    body = request.get_json()
    if not body or "items" not in body:
        return error_response("'items' array is required", 400)

    items = body["items"]
    if not isinstance(items, list) or len(items) == 0:
        return error_response("'items' must be a non-empty array", 400)
    if len(items) > 20:
        return error_response("Max 20 items per compare request", 400)

    results = []
    for item in items:
        score_data = compute_virality_score(item)
        results.append({
            "id": item.get("id", "unknown"),
            **score_data
        })

    # Sort by virality score descending
    results.sort(key=lambda x: x["virality_score"], reverse=True)
    for rank, item in enumerate(results, start=1):
        item["rank"] = rank

    return success_response({"ranked_items": results, "total": len(results)})