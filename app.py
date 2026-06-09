"""
app.py
======
Flask REST API for the BERT News Classifier.

Endpoints
---------
  GET  /                  → serve the frontend
  POST /predict           → classify a single headline
  POST /predict/batch     → classify multiple headlines
  GET  /history           → return prediction history
  DELETE /clear-history   → clear prediction history
  GET  /health            → health check
  GET  /model-info        → model metadata
  GET  /static/*          → static assets
"""

import os
import json
import uuid
import logging
from datetime import datetime
from pathlib import Path
from functools import lru_cache

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from utils.helpers import setup_logging, ensure_dirs
from utils.inference import NewsClassifier, DEFAULT_MODEL_DIR, LABEL_MAP, CATEGORY_COLORS

# ── App initialisation ────────────────────────────────────────────────────────

setup_logging(log_dir="logs")
logger = logging.getLogger(__name__)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)  # Enable Cross-Origin Resource Sharing for frontend calls

# ── In-memory prediction history ─────────────────────────────────────────────
# In production you would persist this to a database.
MAX_HISTORY = 50
prediction_history = []

# ── Lazy model loading ────────────────────────────────────────────────────────
_classifier: NewsClassifier = None


def get_classifier() -> NewsClassifier:
    """Return (or create) the module-level singleton classifier."""
    global _classifier
    if _classifier is None:
        model_dir = os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)
        _classifier = NewsClassifier(model_dir=model_dir)
    return _classifier


def model_available() -> bool:
    """Return True if the model directory exists."""
    model_dir = os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)
    return Path(model_dir).exists()


# ── Helper ────────────────────────────────────────────────────────────────────

def _add_to_history(result: dict):
    """Prepend a result to the in-memory history (most recent first)."""
    entry = {
        "id":        str(uuid.uuid4())[:8],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **result,
    }
    prediction_history.insert(0, entry)
    if len(prediction_history) > MAX_HISTORY:
        prediction_history.pop()
    return entry


# ── Example headlines (for frontend "Try Examples" button) ────────────────────

EXAMPLE_HEADLINES = [
    "Tesla unveils new electric car model with 500-mile range",
    "Manchester United beats Liverpool 3-2 in Premier League",
    "Federal Reserve raises interest rates by 0.25 percent",
    "NASA discovers signs of ancient water on Mars",
    "Global leaders gather for climate summit in Paris",
    "Apple reports record quarterly earnings driven by iPhone sales",
    "Olympic gold medallist breaks 100m world record",
    "SpaceX successfully launches Starship rocket into orbit",
    "Stock markets tumble amid fears of banking crisis",
    "Scientists develop new mRNA vaccine for cancer treatment",
]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main frontend page."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({
        "status":          "ok",
        "model_available": model_available(),
        "history_count":   len(prediction_history),
    })


@app.route("/model-info")
def model_info():
    """Return model metadata."""
    return jsonify({
        "model_name":  "bert-base-uncased (fine-tuned)",
        "task":        "Multi-class News Classification",
        "dataset":     "AG News",
        "num_classes": 4,
        "classes":     list(LABEL_MAP.values()),
        "colors":      CATEGORY_COLORS,
        "model_ready": model_available(),
    })


@app.route("/examples")
def examples():
    """Return example headlines for the UI."""
    return jsonify({"examples": EXAMPLE_HEADLINES})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Classify a single news headline.

    Request body (JSON):
        { "text": "your news headline here" }

    Response (JSON):
        {
          "success": true,
          "text": "...",
          "category": "Sci/Tech",
          "confidence": 96.4,
          "probabilities": { "World": 1.2, "Sports": 0.8, ... },
          "top_k_predictions": [ ... ],
          "inference_time_ms": 45.2
        }
    """
    if not model_available():
        return jsonify({
            "success": False,
            "error":   "Model not trained yet. Please run: python train.py",
        }), 503

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if not text:
        return jsonify({"success": False, "error": "No text provided."}), 400
    if len(text) > 2048:
        return jsonify({"success": False, "error": "Text too long (max 2048 chars)."}), 400

    try:
        clf    = get_classifier()
        result = clf.predict(text, top_k=4)
        entry  = _add_to_history(result)
        return jsonify({
            "success": True,
            "id":      entry["id"],
            **result,
        })
    except FileNotFoundError as e:
        logger.error("Model load error: %s", e)
        return jsonify({"success": False, "error": str(e)}), 503
    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"success": False, "error": f"Inference error: {e}"}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Classify multiple headlines at once.

    Request body (JSON):
        { "texts": ["headline 1", "headline 2", ...] }

    Response (JSON):
        { "success": true, "results": [ ... ] }
    """
    if not model_available():
        return jsonify({"success": False, "error": "Model not trained yet."}), 503

    data  = request.get_json(silent=True) or {}
    texts = data.get("texts") or []

    if not isinstance(texts, list) or not texts:
        return jsonify({"success": False, "error": "Provide a non-empty 'texts' list."}), 400
    if len(texts) > 100:
        return jsonify({"success": False, "error": "Max 100 texts per batch."}), 400

    texts = [str(t).strip() for t in texts if str(t).strip()]

    try:
        clf     = get_classifier()
        results = clf.predict_batch(texts)
        for r in results:
            _add_to_history(r)
        return jsonify({"success": True, "results": results})
    except Exception as e:
        logger.exception("Batch prediction error")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/history", methods=["GET"])
def history():
    """Return prediction history (most recent first)."""
    limit = request.args.get("limit", 20, type=int)
    return jsonify({
        "success": True,
        "count":   len(prediction_history),
        "history": prediction_history[:limit],
    })


@app.route("/clear-history", methods=["DELETE"])
def clear_history():
    """Clear all prediction history."""
    global prediction_history
    count = len(prediction_history)
    prediction_history = []
    return jsonify({"success": True, "cleared": count})


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"success": False, "error": "Method not allowed."}), 405


@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ensure_dirs("logs", "outputs")
    logger.info("Starting Flask app…")
    logger.info("Model available: %s", model_available())
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true",
    )
