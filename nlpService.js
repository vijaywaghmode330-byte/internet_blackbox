const axios = require('axios');

const NLP_API_BASE = process.env.NLP_API_URL || 'http://localhost:5001/api/v1';

// Shared axios instance with timeout
const nlpClient = axios.create({
    baseURL: NLP_API_BASE,
    timeout: 10000, // 10 seconds
    headers: { 'Content-Type': 'application/json' }
});

// ── Sentiment Analysis ─────────────────────────────────────────────────────
/**
 * Analyze sentiment of a single text.
 * @param {string} text
 * @returns {Promise<object>} { label, confidence, scores, compound_score, ... }
 */
async function analyzeSentiment(text) {
    const { data } = await nlpClient.post('/sentiment/analyze', { text });
    return data.data;
}

/**
 * Analyze sentiment for multiple texts at once.
 * @param {string[]} texts - Array of strings (max 50)
 * @returns {Promise<object>} { results, summary }
 */
async function batchSentiment(texts) {
    const { data } = await nlpClient.post('/sentiment/batch', { texts });
    return data.data;
}

// ── Content Classification ─────────────────────────────────────────────────
/**
 * Classify text into a content category.
 * @param {string} text
 * @param {number} topN - Number of top categories to return (default 3)
 * @returns {Promise<object>} { primary_category, primary_confidence, top_matches }
 */
async function classifyContent(text, topN = 3) {
    const { data } = await nlpClient.post('/classify/content', { text, top_n: topN });
    return data.data;
}

// ── Viral Trend Detection ─────────────────────────────────────────────────
/**
 * Compute virality score for a content item.
 * @param {object} contentData - { text, likes, shares, comments, views, hours_ago }
 * @returns {Promise<object>} { virality_score, trend_label, breakdown, raw_metrics }
 */
async function getViralScore(contentData) {
    const { data } = await nlpClient.post('/viral/score', contentData);
    return data.data;
}

/**
 * Compare and rank multiple content items by virality.
 * @param {Array} items - Array of content objects with id, text, metrics
 * @returns {Promise<object>} { ranked_items }
 */
async function compareVirality(items) {
    const { data } = await nlpClient.post('/viral/compare', { items });
    return data.data;
}

// ── Misinformation Check ──────────────────────────────────────────────────
/**
 * Check text for misinformation signals.
 * @param {string} text
 * @returns {Promise<object>} { risk_score, risk_label, signals_detected, ... }
 */
async function checkMisinformation(text) {
    const { data } = await nlpClient.post('/misinfo/check', { text });
    return data.data;
}

// ── Health Check ──────────────────────────────────────────────────────────
async function healthCheck() {
    const { data } = await nlpClient.get('/health');
    return data;
}

// ── Full Analysis (all-in-one) ─────────────────────────────────────────────
/**
 * Run all NLP analyses on a single piece of content.
 * Useful for the Content Analysis Module in your project.
 *
 * @param {object} params
 * @param {string} params.text
 * @param {number} [params.likes]
 * @param {number} [params.shares]
 * @param {number} [params.comments]
 * @param {number} [params.views]
 * @param {number} [params.hours_ago]
 * @returns {Promise<object>}
 */
async function fullAnalysis({ text, likes = 0, shares = 0, comments = 0, views = 0, hours_ago = 24 }) {
    const [sentiment, category, viral, misinfo] = await Promise.all([
        analyzeSentiment(text),
        classifyContent(text),
        getViralScore({ text, likes, shares, comments, views, hours_ago }),
        checkMisinformation(text)
    ]);

    return {
        sentiment,
        category,
        viral,
        misinfo,
        summary: {
            sentiment_label: sentiment.label,
            category: category.primary_category,
            virality_score: viral.virality_score,
            trend_label: viral.trend_label,
            misinfo_risk: misinfo.risk_label,
            misinfo_score: misinfo.risk_score,
            needs_review: misinfo.risk_label === 'high_risk' || misinfo.risk_label === 'moderate_risk'
        }
    };
}

module.exports = {
    analyzeSentiment,
    batchSentiment,
    classifyContent,
    getViralScore,
    compareVirality,
    checkMisinformation,
    fullAnalysis,
    healthCheck
};