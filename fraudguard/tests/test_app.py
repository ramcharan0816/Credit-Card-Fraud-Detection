import math

import pytest

import app as api
import train_model


@pytest.fixture
def client():
    return api.app.test_client()


def test_health_reports_missing_model_without_creating_demo(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json["model_ready"] is False


@pytest.mark.parametrize("body", [None, {}, {"features": [0] * 27, "amount": 1},
                                   {"features": [0] * 28, "amount": -1},
                                   {"features": [0] * 27 + ["bad"], "amount": 1},
                                   {"features": [0] * 27 + [math.inf], "amount": 1},
                                   {"features": [0] * 28, "amount": float("nan")}])
def test_invalid_requests_are_rejected(client, body):
    response = client.post("/api/predict", json=body)
    assert response.status_code in (400, 503)


def test_prediction_fails_closed_without_model(client):
    response = client.post("/api/predict", json={"features": [0] * 28, "amount": 2})
    assert response.status_code == 503
    assert "model" in response.json["error"]["message"].lower()


def test_feedback_requires_verified_label(client, tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_feedback_path", tmp_path / "feedback.jsonl")
    response = client.post("/api/feedback", json={"prediction_id": "abc", "actual_label": "fraud"})
    assert response.status_code == 202
    assert '"actual_label": 1' in (tmp_path / "feedback.jsonl").read_text()


def test_batch_requires_nonempty_transactions(client):
    assert client.post("/api/predict/batch", json={"transactions": []}).status_code == 400


def test_compatible_pipeline_serves_prediction_without_internal_fields(client, monkeypatch):
    from sklearn.dummy import DummyClassifier
    import pandas as pd

    values = pd.DataFrame([[0.0] * 29, [1.0] * 29], columns=train_model.FEATURES)
    model = DummyClassifier(strategy="prior").fit(values, [0, 1])
    monkeypatch.setattr(api, "BUNDLE", {"pipeline": model, "metadata": {
        "features": train_model.FEATURES, "model_version": "test", "source": "test",
        "reference": {"mean": {f: 0 for f in train_model.FEATURES},
                      "std": {f: 1 for f in train_model.FEATURES}},
        "test": {"precision": 0.5}}})
    response = client.post("/api/predict", json={"amount": 1, "features": [0] * 28})
    assert response.status_code == 200
    assert "_input_values" not in response.json
    assert response.json["model_version"] == "test"
    assert client.get("/api/metrics").json["requests"] >= 1
