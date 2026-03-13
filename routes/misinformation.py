"""
Misinformation / Fake News Flagging Route
POST /api/v1/misinfo/check

Detects signals commonly associated with misinformation:
- Sensationalist / clickbait language patterns
- Emotionally manipulative phrases
- Unverified absolute claims ("100% proven", "doctors don't want you to know")
- Conspiracy language patterns
- Excessive capitalization & punctuation
- Urgency/fear-mongering keywords

NOTE: This is a heuristic NLP-based signal detector, NOT a fact-checking service.
For production, integrate with fact-checking APIs (e.g., Google Fact Check API).
"""

from flask import Blueprint, request, jsonify
import re
from utils.validators import validate_text_input
from utils.response import success_response, error_response
import logging

misinfo_bp = Blueprint("misinfo", __name__)
logger = logging.getLogger(__name__)


# ── Signal Pattern Dictionaries ────────────────────────────────────────────
PATTERNS = {

    "clickbait": [
        r"\byou won'?t believe\b",
        r"\bshocking(ly)?\b",
        r"\bmind[- ]?blowing\b",
        r"\bwhat (they|doctors|experts|government) (don'?t|won'?t) (want|tell)\b",
        r"\bthe (truth|secret) (about|behind|they|the government)\b",
        r"\bthis (one|simple) (trick|secret|hack)\b",
        r"\bbreaking:?\b",
        r"\burgent:?\b",
        r"\bexclusive:?\b",
        r"\bnumber \d+ will (shock|surprise|amaze) you\b",
        r"\bwhat happened next\b",
    ],

    "absolute_claims": [
        r"\b100%\s*(proven|confirmed|true|guaranteed|effective|safe|cure)\b",
        r"\bscientifically (proven|confirmed) to\b",
        r"\bcures? (cancer|diabetes|covid|aids|everything)\b",
        r"\b(doctors|scientists|government|mainstream media) (don'?t want|are hiding|suppressed)\b",
        r"\bthe only (cure|solution|way|treatment)\b",
        r"\bguaranteed (to|results?)\b",
        r"\bnever (fails?|wrong|lies?)\b",
    ],

    "conspiracy": [
        r"\bdeep state\b",
        r"\bnew world order\b",
        r"\bplandemic\b",
        r"\bgreat reset\b",
        r"\bbill gates (is|wants|planned|created)\b",
        r"\bchip(s)? in (the )?(vaccine|body|blood)\b",
        r"\b5g (causes?|spreads?|is responsible)\b",
        r"\bshadow (government|ban)\b",
        r"\bfalse flag\b",
        r"\bpopulation (control|reduction|agenda)\b",
        r"\bthey (are|want to|plan to) (control|replace|eliminate)\b",
        r"\bwake up (sheeple|people|world)\b",
        r"\bdo (your own )?research\b",
    ],

    "fear_urgency": [
        r"\bact now or\b",
        r"\b(before it'?s too late|while you still can)\b",
        r"\bthey are (coming|watching|listening)\b",
        r"\bthe end (is near|of the world|of civilization)\b",
        r"\bmass (genocide|extinction|poisoning|surveillance)\b",
        r"\byour (life|family|freedom|rights) (is|are) (at risk|in danger|threatened)\b",
        r"\bthis (will|could) (kill|destroy|end)\b",
        r"\beveryone (will|is going to) (die|suffer)\b",
    ],

    "unverified_sources": [
        r"\bsources say\b",
        r"\bpeople are saying\b",
        r"\beveryone knows\b",
        r"\bi heard that\b",
        r"\bapparently\b.{0,30}\b(fact|true|proven)\b",
        r"\baccording to (a|an) (unnamed|anonymous|secret|insider)\b",
        r"\btrust me\b",
        r"\bbelieve me\b",
    ],
}

# Compiled patterns for performance
COMPILED_PATTERNS = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in PATTERNS.items()
}


def analyze_text_quality(text: str) -> dict:
    """Check for typographic red flags."""
    words = text.split()
    if not words:
        return {}

    caps_ratio = sum(1 for w in words if w.isupper() and len(w) > 2) / len(words)
    exclaim_count = text.count("!")
    question_count = text.count("?")
    ellipsis_count = text.count("...")

    return {
        "all_caps_word_ratio": round(caps_ratio, 4),
        "exclamation_marks": exclaim_count,
        "question_marks": question_count,
        "ellipsis_count": ellipsis_count,
        "typographic_red_flags": (
            caps_ratio > 0.2 or
            exclaim_count > 3 or
            (exclaim_count + question_count) > 5
        )
    }


def check_misinformation(text: str) -> dict:
    """
    Run all pattern checks and compute a misinformation risk score.
    Score 0–100: 0 = clean, 100 = high risk.
    """
    matched_signals = {}
    total_matches = 0

    for category, compiled in COMPILED_PATTERNS.items():
        hits = []
        for pattern in compiled:
            matches = pattern.findall(text)
            if matches:
                hits.extend(matches)
        if hits:
            matched_signals[category] = {
                "count": len(hits),
                "matches": list(set(m if isinstance(m, str) else m[0] for m in hits))[:5]
            }
            total_matches += len(hits)

    text_quality = analyze_text_quality(text)

    # ── Risk score calculation ─────────────────────────────────────────────
    category_weights = {
        "conspiracy":        25,
        "absolute_claims":   20,
        "clickbait":         15,
        "fear_urgency":      20,
        "unverified_sources": 20,
    }

    score = 0
    for cat, info in matched_signals.items():
        weight = category_weights.get(cat, 10)
        score += min(info["count"] * weight, weight * 2)  # cap per category

    if text_quality.get("typographic_red_flags"):
        score += 10

    risk_score = round(min(score, 100), 2)

    # ── Risk label ─────────────────────────────────────────────────────────
    if risk_score >= 70:
        risk_label = "high_risk"
        recommendation = "Flag for manual review. Multiple strong misinformation signals detected."
    elif risk_score >= 40:
        risk_label = "moderate_risk"
        recommendation = "Treat with caution. Some misleading language patterns found."
    elif risk_score >= 15:
        risk_label = "low_risk"
        recommendation = "Minor signals found. Content seems mostly reliable."
    else:
        risk_label = "clean"
        recommendation = "No significant misinformation signals detected."

    return {
        "risk_score": risk_score,
        "risk_label": risk_label,
        "recommendation": recommendation,
        "signals_detected": matched_signals,
        "signal_categories_count": len(matched_signals),
        "total_signal_hits": total_matches,
        "text_quality": text_quality,
    }


# ── POST /api/v1/misinfo/check ────────────────────────────────────────────
@misinfo_bp.route("/check", methods=["POST"])
def check_content():
    """
    Check text for misinformation signals.

    Request body (JSON):
    {
        "text": "SHOCKING: Doctors don't want you to know this 100% proven cure for cancer!!"
    }

    Response:
    {
        "success": true,
        "data": {
            "risk_score": 85.0,
            "risk_label": "high_risk",
            "recommendation": "Flag for manual review...",
            "signals_detected": {
                "clickbait": { "count": 2, "matches": ["SHOCKING", "don't want you to know"] },
                "absolute_claims": { "count": 1, "matches": ["100% proven cure for cancer"] }
            },
            "total_signal_hits": 3,
            "text_quality": { "exclamation_marks": 2, "typographic_red_flags": true }
        }
    }
    """
    body = request.get_json()
    err = validate_text_input(body, "text")
    if err:
        return error_response(err, 400)

    text = body["text"].strip()
    logger.info(f"Misinfo check requested | chars={len(text)}")
    result = check_misinformation(text)
    return success_response(result)


# ── POST /api/v1/misinfo/batch ────────────────────────────────────────────
@misinfo_bp.route("/batch", methods=["POST"])
def batch_check():
    """
    Check multiple texts for misinformation (max 50).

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
    risk_counts = {"clean": 0, "low_risk": 0, "moderate_risk": 0, "high_risk": 0}

    for i, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            results.append({"index": i, "error": "Invalid or empty text"})
            continue
        check = check_misinformation(text.strip())
        risk_counts[check["risk_label"]] = risk_counts.get(check["risk_label"], 0) + 1
        results.append({"index": i, "text_preview": text[:60], **check})

    return success_response({
        "results": results,
        "risk_summary": risk_counts,
        "total": len(results),
        "high_risk_count": risk_counts.get("high_risk", 0)
    })