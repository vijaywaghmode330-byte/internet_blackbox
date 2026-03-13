"""
Content Category Classification Route
POST /api/v1/classify/content

Classifies text into: Politics, Health, Technology, Entertainment, Education,
Sports, Business, Science, Crime, Environment, Other.

Uses keyword-based TF-IDF + cosine similarity (no large model download needed).
Can be upgraded to a HuggingFace zero-shot classifier later.
"""

from flask import Blueprint, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from utils.validators import validate_text_input
from utils.response import success_response, error_response
import logging

classification_bp = Blueprint("classification", __name__)
logger = logging.getLogger(__name__)

# ── Category Seed Corpus ──────────────────────────────────────────────────
# Each category is described by representative keyword sentences.
# The classifier finds which category's profile best matches the input.
CATEGORY_PROFILES = {
    "politics": (
        "government election president prime minister parliament senate congress "
        "policy vote democracy party law legislation bill tax foreign affairs "
        "constitution cabinet minister governor diplomat treaty war peace"
    ),
    "health": (
        "hospital doctor medicine treatment disease virus vaccine pandemic "
        "health medical surgery patient drug pharmacy clinic symptoms diagnosis "
        "mental health fitness nutrition diet exercise wellness outbreak epidemic"
    ),
    "technology": (
        "software hardware computer internet artificial intelligence machine learning "
        "smartphone app coding programming data cloud cybersecurity robot automation "
        "startup silicon valley tech company gadget innovation digital network"
    ),
    "entertainment": (
        "movie film actor actress music song singer album concert celebrity "
        "Hollywood Bollywood television show series award oscar grammy box office "
        "streaming netflix youtube drama comedy thriller dance performance art"
    ),
    "education": (
        "school college university student teacher professor exam result degree "
        "scholarship curriculum syllabus research thesis academic board education "
        "literacy training skill learning knowledge classroom online course"
    ),
    "sports": (
        "cricket football soccer basketball tennis match tournament championship "
        "player team stadium score goal wicket medal olympic athlete coach league "
        "IPL FIFA World Cup batting bowling bowling pitch referee umpire"
    ),
    "business": (
        "company stock market economy profit revenue investment trade industry "
        "CEO startup merger acquisition bank loan finance quarterly earnings "
        "GDP inflation rupee dollar export import supply chain commerce"
    ),
    "science": (
        "research experiment discovery space NASA ISRO planet star galaxy climate "
        "physics chemistry biology evolution DNA genome fossil quantum nuclear "
        "mathematics formula theorem laboratory nature environment species"
    ),
    "crime": (
        "police crime murder theft robbery fraud arrest court judge lawyer "
        "prison jail sentence accusation witness investigation FIR complaint "
        "cybercrime scam drug trafficking kidnapping violence assault"
    ),
    "environment": (
        "climate change global warming pollution carbon emission deforestation "
        "wildlife conservation river ocean plastic waste recycling green energy "
        "solar wind renewable flood drought earthquake natural disaster ecosystem"
    ),
}

# ── Build TF-IDF matrix from category profiles ────────────────────────────
_categories = list(CATEGORY_PROFILES.keys())
_profile_docs = [CATEGORY_PROFILES[c] for c in _categories]

_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
_profile_matrix = _vectorizer.fit_transform(_profile_docs)


def classify_text(text: str, top_n: int = 3) -> dict:
    """Return top N matching categories with confidence scores."""
    text_vec = _vectorizer.transform([text])
    similarities = cosine_similarity(text_vec, _profile_matrix).flatten()

    # Convert to percentage scores
    total = similarities.sum()
    if total == 0:
        percentages = [0.0] * len(_categories)
    else:
        percentages = (similarities / total * 100).tolist()

    # Sort by score descending
    ranked = sorted(
        zip(_categories, percentages),
        key=lambda x: x[1],
        reverse=True
    )

    primary_category, primary_confidence = ranked[0]
    top_matches = [
        {"category": cat, "confidence": round(score, 2)}
        for cat, score in ranked[:top_n]
    ]

    return {
        "primary_category": primary_category,
        "primary_confidence": round(primary_confidence, 2),
        "top_matches": top_matches,
        "all_scores": {cat: round(score, 2) for cat, score in ranked}
    }


# ── POST /api/v1/classify/content ─────────────────────────────────────────
@classification_bp.route("/content", methods=["POST"])
def classify_content():
    """
    Classify text into a content category.

    Request body (JSON):
    {
        "text": "The prime minister announced a new healthcare reform bill today.",
        "top_n": 3   (optional, default 3)
    }

    Response:
    {
        "success": true,
        "data": {
            "primary_category": "politics",
            "primary_confidence": 45.23,
            "top_matches": [
                { "category": "politics",  "confidence": 45.23 },
                { "category": "health",    "confidence": 31.10 },
                { "category": "business",  "confidence": 12.05 }
            ]
        }
    }
    """
    body = request.get_json()
    err = validate_text_input(body, "text")
    if err:
        return error_response(err, 400)

    text = body["text"].strip()
    top_n = int(body.get("top_n", 3))
    top_n = max(1, min(top_n, len(_categories)))

    logger.info(f"Classification requested | chars={len(text)}")
    result = classify_text(text, top_n)
    return success_response(result)


# ── POST /api/v1/classify/batch ───────────────────────────────────────────
@classification_bp.route("/batch", methods=["POST"])
def batch_classify():
    """
    Classify multiple texts at once (max 50).

    Request body: { "texts": ["text1", "text2", ...] }
    """
    body = request.get_json()
    if not body or "texts" not in body:
        return error_response("'texts' array is required", 400)

    texts = body["texts"]
    if not isinstance(texts, list) or len(texts) == 0:
        return error_response("'texts' must be a non-empty array", 400)
    if len(texts) > 50:
        return error_response("Max 50 texts per batch", 400)

    results = []
    category_counts = {}

    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            results.append({"index": i, "error": "Invalid or empty text"})
            continue
        classification = classify_text(text.strip())
        cat = classification["primary_category"]
        category_counts[cat] = category_counts.get(cat, 0) + 1
        results.append({"index": i, "text_preview": text[:60], **classification})

    return success_response({
        "results": results,
        "category_distribution": category_counts,
        "total": len(results)
    })


# ── GET /api/v1/classify/categories ──────────────────────────────────────
@classification_bp.route("/categories", methods=["GET"])
def list_categories():
    """Return all supported content categories."""
    return success_response({"categories": _categories, "total": len(_categories)})