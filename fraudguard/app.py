"""FraudGuard inference API. No model is silently fabricated at startup."""
from __future__ import annotations

import json
import hashlib
import logging
import math
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory

import train_model

ROOT = Path(__file__).resolve().parent
banksim_default = ROOT / "model" / "fraud_model_banksim.joblib"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(banksim_default if banksim_default.is_file() else train_model.OUT)))
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("fraudguard")
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 1_000_000
_lock = Lock()
_stats = {"requests": 0, "fraud_predictions": 0, "errors": 0, "latency_ms": [], "probabilities": [], "inputs": []}
_feedback_path = Path(os.getenv("FEEDBACK_PATH", str(ROOT / "monitoring" / "feedback.jsonl")))
_banksim_history: dict[str, dict[str, Any]] = {}


def load_bundle():
    if not MODEL_PATH.is_file():
        return None
    try:
        bundle = joblib.load(MODEL_PATH)
        if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
            raise ValueError("Expected pipeline and metadata")
        meta = bundle["metadata"]
        if meta.get("schema_version") == "banksim-v1":
            import train_banksim
            schema_matches = meta.get("features") == train_banksim.FEATURES
        else:
            schema_matches = meta.get("features") == train_model.FEATURES
        if not schema_matches or not hasattr(bundle["pipeline"], "predict_proba"):
            raise ValueError("Model feature schema or interface does not match this API")
        return bundle
    except Exception as exc:
        logger.exception("Model load failed")
        return {"load_error": type(exc).__name__}


BUNDLE = load_bundle()
THRESHOLD = float(os.getenv("FRAUD_THRESHOLD", str(
    BUNDLE.get("metadata", {}).get("threshold", .5) if BUNDLE and "load_error" not in BUNDLE else .5)))
if not 0 < THRESHOLD < 1:
    raise ValueError("FRAUD_THRESHOLD must be between zero and one")


def error(message: str, status: int):
    with _lock:
        _stats["errors"] += 1
    return jsonify(error={"code": "invalid_request" if status < 500 else "service_unavailable",
                         "message": message}), status


def parse_transaction(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object")
    features = data.get("features")
    amount = data.get("amount")
    if not isinstance(features, list) or len(features) != 28:
        raise ValueError("features must contain exactly 28 numeric values (V1–V28)")
    values = [*features, amount]
    if any(isinstance(v, bool) for v in values):
        raise ValueError("All feature values and amount must be finite numbers")
    try:
        nums = [float(v) for v in values]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("All feature values and amount must be finite numbers") from None
    if not all(math.isfinite(v) for v in nums):
        raise ValueError("NaN and infinity are not allowed")
    if nums[-1] < 0:
        raise ValueError("amount must be zero or greater")
    return nums


def parse_banksim_transaction(data):
    """Create named transaction and prior-account features without retaining raw keys."""
    import re
    from datetime import datetime, timezone

    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object")
    amount = data.get("amount")
    if isinstance(amount, bool):
        raise ValueError("amount must be a finite number")
    try:
        amount = float(amount)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("amount must be a finite number") from None
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount must be finite and zero or greater")
    category = data.get("category")
    if not isinstance(category, str) or not re.fullmatch(r"[A-Za-z0-9 _-]{1,80}", category.strip()):
        raise ValueError("category must be a short merchant-category name")
    customer_key = data.get("customer_key")
    if not isinstance(customer_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", customer_key):
        raise ValueError("customer_key must be a pseudonymous token of 8–128 letters, digits, _ or -")
    raw_time = data.get("transaction_time")
    try:
        when = datetime.fromisoformat(raw_time.replace("Z", "+00:00")) if isinstance(raw_time, str) else datetime.now(timezone.utc)
    except ValueError:
        raise ValueError("transaction_time must be an ISO 8601 timestamp") from None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    when = when.astimezone(timezone.utc)

    key_hash = hashlib.sha256(customer_key.encode("utf-8")).hexdigest()
    with _lock:
        prior = _banksim_history.get(key_hash)
    if prior and when < prior["last_time"]:
        raise ValueError("transaction_time cannot be earlier than this account's last scored transaction")
    hours_since_last = max(0.0, (when - prior["last_time"]).total_seconds() / 3600) if prior else 0.0
    row = {"amount": amount, "category": category.strip().lower(),
           "history_count": float(prior["count"] if prior else 0),
           "history_avg_amount": float(prior["amount_sum"] / prior["count"] if prior else 0),
           "hours_since_last": hours_since_last}
    return row, (key_hash, amount, when)


def record_banksim_history(update):
    key_hash, amount, when = update
    with _lock:
        prior = _banksim_history.get(key_hash)
        _banksim_history[key_hash] = {"count": (prior["count"] if prior else 0) + 1,
                                      "amount_sum": (prior["amount_sum"] if prior else 0.0) + amount,
                                      "last_time": when}
        if len(_banksim_history) > 10_000:
            _banksim_history.pop(next(iter(_banksim_history)))


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_ready=BUNDLE is not None and "load_error" not in BUNDLE,
                   model_source=(BUNDLE.get("metadata", {}).get("source") if BUNDLE and "load_error" not in BUNDLE else None))


@app.get("/api/ready")
def ready():
    ok = BUNDLE is not None and "load_error" not in BUNDLE
    return jsonify(ready=ok, model_ready=ok), 200 if ok else 503


@app.get("/api/model-info")
def model_info():
    if BUNDLE is None:
        return jsonify(available=False, source="unavailable", message="Train a model with the original labeled dataset."), 503
    if "load_error" in BUNDLE:
        return jsonify(available=False, source="unavailable", message="Model artifact is invalid."), 503
    info = dict(BUNDLE["metadata"])
    info["threshold"] = THRESHOLD
    return jsonify(available=True, **info)


@app.get("/api/metrics")
def metrics():
    with _lock:
        data = {"requests": _stats["requests"], "fraud_predictions": _stats["fraud_predictions"],
                "errors": _stats["errors"], "mean_latency_ms": round(float(np.mean(_stats["latency_ms"])), 2) if _stats["latency_ms"] else None,
                "recent_probability_mean": round(float(np.mean(_stats["probabilities"])), 5) if _stats["probabilities"] else None}
        recent_inputs = list(_stats["inputs"])
    if BUNDLE and "metadata" in BUNDLE and BUNDLE["metadata"].get("schema_version") != "banksim-v1":
        data["evaluation"] = BUNDLE["metadata"].get("test")
        reference = BUNDLE["metadata"].get("reference")
        if reference and len(recent_inputs) >= 30:
            matrix = np.asarray(recent_inputs, dtype=float)
            means = np.asarray([reference["mean"].get(name, 0) for name in train_model.FEATURES])
            stds = np.maximum(np.asarray([reference["std"].get(name, 1) for name in train_model.FEATURES]), 1e-9)
            shifts = np.abs((matrix.mean(axis=0) - means) / stds)
            data["feature_drift"] = {"available": True, "window_size": len(recent_inputs),
                                     "features_over_3_std": [name for name, shift in zip(train_model.FEATURES, shifts) if shift > 3],
                                     "max_standardized_mean_shift": round(float(shifts.max()), 4)}
        else:
            data["feature_drift"] = {"available": False, "reason": "Requires a trained reference and 30 recent predictions"}
    elif BUNDLE and BUNDLE.get("metadata", {}).get("schema_version") == "banksim-v1":
        data["feature_drift"] = {"available": False, "reason": "Behavior-history demo model does not expose raw customer features"}
    else:
        data["feature_drift"] = {"available": False, "reason": "No trained reference model is installed"}
    return jsonify(data)


def predict_one(data, include_internal=False):
    if BUNDLE is None or "load_error" in BUNDLE:
        raise RuntimeError("Model is not available")
    banksim = BUNDLE["metadata"].get("schema_version") == "banksim-v1"
    if banksim:
        row, history_update = parse_banksim_transaction(data)
        features = BUNDLE["metadata"]["features"]
        values = None
    else:
        values = parse_transaction(data)
        features = train_model.FEATURES
        row = {name: value for name, value in zip(features, values)}
        history_update = None
    prob = float(BUNDLE["pipeline"].predict_proba(__import__("pandas").DataFrame([row], columns=features))[0, 1])
    if history_update:
        record_banksim_history(history_update)
    fraud = prob >= THRESHOLD
    result = {"prediction_id": str(uuid.uuid4()), "fraud": fraud, "label": "fraud" if fraud else "legitimate",
            "probability": prob, "threshold": THRESHOLD, "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": BUNDLE["metadata"].get("model_version", "unknown"),
            "model_source": BUNDLE["metadata"].get("source", "unknown")}
    if include_internal:
        result["_input_values"] = values
        result["_track_drift"] = not banksim
    return result


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return error("Request body must be valid JSON", 400)
    start = time.perf_counter()
    try:
        result = predict_one(data, include_internal=True)
    except ValueError as exc:
        return error(str(exc), 400)
    except RuntimeError:
        return error("Model is unavailable; train or configure a valid artifact", 503)
    except Exception:
        logger.exception("Prediction failed")
        return error("Prediction could not be completed", 503)
    elapsed = (time.perf_counter() - start) * 1000
    with _lock:
        _stats["requests"] += 1
        _stats["fraud_predictions"] += int(result["fraud"])
        _stats["latency_ms"].append(elapsed)
        _stats["probabilities"].append(result["probability"])
        track_drift = result.pop("_track_drift", True)
        input_values = result.pop("_input_values", None)
        if track_drift and input_values is not None:
            _stats["inputs"].append(input_values)
        _stats["latency_ms"] = _stats["latency_ms"][-1000:]
        _stats["probabilities"] = _stats["probabilities"][-1000:]
        _stats["inputs"] = _stats["inputs"][-1000:]
    logger.info("prediction id=%s model=%s fraud=%s probability=%.5f latency_ms=%.2f",
                result["prediction_id"], result["model_version"], result["fraud"], result["probability"], elapsed)
    return jsonify(result)


@app.post("/api/predict/batch")
def predict_batch():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("transactions"), list) or not data["transactions"]:
        return error("transactions must be a non-empty array", 400)
    if len(data["transactions"]) > 500:
        return error("A batch may contain at most 500 transactions", 400)
    try:
        return jsonify(predictions=[predict_one(item) for item in data["transactions"]])
    except ValueError as exc:
        return error(str(exc), 400)
    except RuntimeError:
        return error("Model is unavailable; train or configure a valid artifact", 503)


@app.post("/api/feedback")
def feedback():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not data.get("prediction_id") or data.get("actual_label") not in (0, 1, "fraud", "legitimate"):
        return error("prediction_id and actual_label (0, 1, fraud, legitimate) are required", 400)
    label = int(data["actual_label"] in (1, "fraud"))
    _feedback_path.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"prediction_id": str(data["prediction_id"]), "actual_label": label,
                            "received_at": datetime.now(timezone.utc).isoformat()}) + "\n")
    return jsonify(accepted=True, actual_label=label), 202


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
