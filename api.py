"""
api.py — Flask REST API for the health monitoring system.

Loads classifier, regressor, and scaler ONCE on startup.
All predictions use predict_full_pipeline().

Endpoints:
    POST /predict  -- Accepts feature JSON, returns prediction JSON
    GET  /health   -- Returns system health status
"""

import os
import time
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS

from config import API_HOST, API_PORT, API_DEBUG, FEATURE_NAMES, BEST_CLASSIFIER_PATH
from utils import validate_input, predict_full_pipeline

logger = logging.getLogger("health_monitor")

app = Flask(__name__)
CORS(app)

# Global state — loaded ONCE on startup
_regressor = None
_scaler = None
_classifier = None  # Optional, evaluation only
_metadata = None
_start_time = None


def _load_models():
    """Load artifacts once on startup. Regressor + scaler are the main path."""
    global _regressor, _scaler, _classifier, _metadata, _start_time
    if _regressor is None:
        try:
            from models import load_all_models
            _regressor, _scaler, _classifier, _metadata = load_all_models()
            _start_time = time.time()
            logger.info(
                "Models loaded: regressor=%s",
                _metadata.get("regressor_name", "?"),
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                "No trained models found. Run 'python main.py train' first."
            ) from e


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict — predict BP and risk from patient features.

    Uses predict_full_pipeline() with pre-loaded models and scaler.
    """
    try:
        data = request.get_json()
        if data is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        is_valid, errors = validate_input(data)
        if not is_valid:
            return jsonify({"error": "Invalid input", "details": errors}), 400

        _load_models()
        prediction = predict_full_pipeline(data, _regressor, _scaler, _metadata)
        return jsonify(prediction), 200

    except RuntimeError as e:
        return jsonify({"error": str(e)}), 503
    except Exception as e:
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/health", methods=["GET"])
def health():
    """GET /health — system health status."""
    model_loaded = _regressor is not None
    uptime = time.time() - _start_time if _start_time else 0

    return jsonify({
        "status": "healthy" if model_loaded else "no_model",
        "model_loaded": model_loaded,
        "regressor_name": (_metadata or {}).get("regressor_name", "Not loaded"),
        "classifier_name": (_metadata or {}).get("classifier_name", "Not loaded (eval only)"),
        "prediction_path": "regression -> raw_bp -> scaler -> scaled_bp -> classify_risk",
        "model_exists": os.path.exists(BEST_CLASSIFIER_PATH),
        "uptime_seconds": round(uptime, 2),
        "features_required": FEATURE_NAMES,
        "version": "2.1.0",
    }), 200


@app.route("/", methods=["GET"])
def index():
    """Root endpoint with API documentation."""
    return jsonify({
        "name": "Health Monitoring & BP Prediction API",
        "version": "2.0.0",
        "endpoints": {
            "POST /predict": "Predict blood pressure and risk from patient features",
            "GET /health": "System health status",
        },
        "required_features": FEATURE_NAMES,
        "example_request": {
            "age": 45, "bmi": 28.5, "heart_rate": 75,
            "sodium": 138, "potassium": 4.2,
            "stress_level": 6, "activity_level": 4,
        },
    }), 200


def start_api():
    """Start the Flask API server."""
    try:
        _load_models()
    except RuntimeError:
        print("  [WARNING] No trained models found. Train first: python main.py train")

    print(f"\n  Starting API server on http://{API_HOST}:{API_PORT}")
    app.run(host=API_HOST, port=API_PORT, debug=API_DEBUG)


if __name__ == "__main__":
    start_api()
