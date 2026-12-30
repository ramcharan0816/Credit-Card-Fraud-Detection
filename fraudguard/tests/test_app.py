import math

import pytest

import app as api
import train_model
import train_banksim


@pytest.fixture
def client():
    return api.app.test_client()


def test_health_reports_missing_model_without_creating_demo(client, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE", None)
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


def test_prediction_fails_closed_without_model(client, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE", None)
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


def test_model_info_uses_runtime_threshold(client, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE", {"pipeline": object(), "metadata": {
        "features": train_model.FEATURES, "threshold": .4, "model_version": "test", "source": "test"}})
    response = client.get("/api/model-info")
    assert response.status_code == 200
    assert response.json["threshold"] == api.THRESHOLD


def test_banksim_history_features_use_only_prior_transactions():
    frame = train_banksim.pd.DataFrame({
        "step": [0, 2, 3], "customer": ["c1", "c1", "c2"],
        "category": ["food", "food", "travel"], "amount": [10.0, 30.0, 20.0],
    })
    features = train_banksim.make_features(frame)
    assert features.loc[0, "history_count"] == 0
    assert features.loc[1, "history_count"] == 1
    assert features.loc[1, "history_avg_amount"] == 10
    assert features.loc[1, "hours_since_last"] == 2
    assert features.loc[2, "history_count"] == 0


def test_banksim_api_accepts_named_inputs_and_tracks_pseudonymous_history(client, monkeypatch):
    from sklearn.dummy import DummyClassifier
    import pandas as pd

    rows = pd.DataFrame([
        [10.0, "food", 0.0, 0.0, 0.0], [30.0, "travel", 1.0, 10.0, 2.0],
    ], columns=train_banksim.FEATURES)
    model = DummyClassifier(strategy="prior").fit(rows, [0, 1])
    monkeypatch.setattr(api, "BUNDLE", {"pipeline": model, "metadata": {
        "schema_version": train_banksim.SCHEMA_VERSION, "features": train_banksim.FEATURES,
        "model_version": "banksim-test", "source": "synthetic_banksim"}})
    monkeypatch.setattr(api, "THRESHOLD", .5)
    monkeypatch.setattr(api, "_banksim_history", {})
    body = {"amount": 25, "category": "food", "customer_key": "demo-user-1234",
            "transaction_time": "2026-12-30T10:00:00Z"}
    first = client.post("/api/predict", json=body)
    assert first.status_code == 200
    assert "customer_key" not in first.json
    body["amount"] = 50
    body["transaction_time"] = "2026-12-30T12:00:00Z"
    second = client.post("/api/predict", json=body)
    assert second.status_code == 200
    assert len(api._banksim_history) == 1
    assert next(iter(api._banksim_history.values()))["count"] == 2


def test_banksim_api_rejects_personal_key_shapes(client, monkeypatch):
    monkeypatch.setattr(api, "BUNDLE", {"pipeline": object(), "metadata": {
        "schema_version": train_banksim.SCHEMA_VERSION, "features": train_banksim.FEATURES}})
    response = client.post("/api/predict", json={"amount": 10, "category": "food",
                                                  "customer_key": "12", "transaction_time": "2026-12-30T10:00:00Z"})
    assert response.status_code == 400
