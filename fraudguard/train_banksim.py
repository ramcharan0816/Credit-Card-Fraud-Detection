"""Train a transaction-context FraudGuard model on the synthetic BankSim data."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from train_model import score

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "raw" / "bs140513_032310.csv"
OUT = ROOT / "model" / "fraud_model_banksim.joblib"
METRICS = ROOT / "model" / "banksim_evaluation.json"
SCHEMA_VERSION = "banksim-v1"
TARGET = "fraud"
FEATURES = ["amount", "category", "history_count", "history_avg_amount", "hours_since_last"]
NUMERIC = ["amount", "history_count", "history_avg_amount", "hours_since_last"]
SEED = 42


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Validate the BankSim schema and return chronologically ordered rows."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    required = {"step", "customer", "category", "amount", TARGET}
    frame = pd.read_csv(path)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    frame = frame[list(required)].copy()
    frame["step"] = pd.to_numeric(frame["step"], errors="coerce")
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["step", "customer", "category", "amount", TARGET])
    frame = frame.drop_duplicates()
    if (frame["amount"] < 0).any():
        raise ValueError("amount cannot be negative")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("fraud must contain both binary labels 0 and 1")
    frame[TARGET] = frame[TARGET].astype("int8")
    frame["category"] = frame["category"].astype(str).str.strip().str.strip("'").str.lower()
    if frame["category"].eq("").any():
        raise ValueError("category cannot be empty")
    frame["customer"] = frame["customer"].astype(str)
    frame["_row_order"] = np.arange(len(frame))
    return frame.sort_values(["step", "_row_order"], kind="mergesort").reset_index(drop=True)


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build prior-only customer history fields in transaction arrival order."""
    grouped = frame.groupby("customer", sort=False)
    result = pd.DataFrame(index=frame.index)
    result["amount"] = frame["amount"].astype(float)
    result["category"] = frame["category"].astype(str)
    result["history_count"] = grouped.cumcount().astype(float)
    result["history_avg_amount"] = grouped["amount"].transform(
        lambda values: values.shift().expanding().mean()).fillna(0.0).astype(float)
    result["hours_since_last"] = grouped["step"].diff().fillna(0.0).clip(lower=0).astype(float)
    return result[FEATURES]


def build_pipeline(kind: str) -> Pipeline:
    preprocess = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["category"]),
    ], sparse_threshold=0, verbose_feature_names_out=False)
    if kind == "forest":
        classifier = RandomForestClassifier(n_estimators=120, max_depth=18, min_samples_leaf=8,
                                            max_features="sqrt", class_weight="balanced_subsample",
                                            n_jobs=-1, random_state=SEED)
    elif kind == "hist_gradient":
        classifier = HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=31,
                                                     learning_rate=.08, l2_regularization=1.0,
                                                     random_state=SEED)
    else:
        raise ValueError(f"Unknown candidate: {kind}")
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def choose_threshold(y: np.ndarray, probabilities: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if len(thresholds) == 0:
        return .5
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1_values))])


def train(csv: str | Path = DEFAULT_DATA, output: str | Path = OUT,
          tracking: bool = True) -> dict[str, Any]:
    frame = load_dataset(csv)
    features = make_features(frame)
    labels = frame[TARGET].to_numpy()
    # Keep the last simulation period untouched for evaluation. Customer history
    # features are prior-only and are computed in arrival order before this split.
    step_values = frame["step"].to_numpy()
    train_mask = step_values <= np.quantile(step_values, .70)
    valid_mask = (step_values > np.quantile(step_values, .70)) & (step_values <= np.quantile(step_values, .85))
    test_mask = step_values > np.quantile(step_values, .85)
    if min(labels[train_mask].sum(), labels[valid_mask].sum(), labels[test_mask].sum()) < 5:
        raise ValueError("Temporal train, validation, and test periods must each contain at least five fraud cases")
    x_train, y_train = features.loc[train_mask], labels[train_mask]
    x_valid, y_valid = features.loc[valid_mask], labels[valid_mask]
    x_test, y_test = features.loc[test_mask], labels[test_mask]

    started = time.perf_counter()
    candidates: dict[str, tuple[Pipeline, float, np.ndarray]] = {}
    for name in ("forest", "hist_gradient"):
        pipeline = build_pipeline(name)
        if name == "hist_gradient":
            weights = np.where(y_train == 1, len(y_train) / (2 * max(1, int(y_train.sum()))),
                               len(y_train) / (2 * max(1, int((y_train == 0).sum()))))
            pipeline.fit(x_train, y_train, classifier__sample_weight=weights)
        else:
            pipeline.fit(x_train, y_train)
        valid_probabilities = pipeline.predict_proba(x_valid)[:, 1]
        candidates[name] = (pipeline, float(average_precision_score(y_valid, valid_probabilities)), valid_probabilities)
    best_name, (model, validation_pr_auc, valid_probabilities) = max(candidates.items(), key=lambda item: item[1][1])
    threshold = choose_threshold(y_valid, valid_probabilities)
    validation_metrics = score(y_valid, valid_probabilities, threshold)
    test_probabilities = model.predict_proba(x_test)[:, 1]
    test_metrics = score(y_test, test_probabilities, threshold)
    passed = test_metrics["recall"] > 0 and test_metrics["pr_auc"] > float(np.mean(y_test))

    output = Path(output)
    baseline = None
    if output.is_file():
        try:
            approved = joblib.load(output)
            meta = approved.get("metadata", {}) if isinstance(approved, dict) else {}
            if meta.get("schema_version") == SCHEMA_VERSION:
                baseline = score(y_test, approved["pipeline"].predict_proba(x_test)[:, 1], threshold)
                passed = passed and test_metrics["pr_auc"] >= baseline["pr_auc"]
        except Exception:
            passed = False

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model_name": best_name,
        "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "source": "synthetic_banksim",
        "dataset": Path(csv).name,
        "dataset_rows": int(len(frame)),
        "fraud_rows": int(labels.sum()),
        "features": FEATURES,
        "categories": sorted(frame["category"].unique().tolist()),
        "target": TARGET,
        "threshold": threshold,
        "validation_candidates_pr_auc": {name: value[1] for name, value in candidates.items()},
        "validation": validation_metrics,
        "test": test_metrics,
        "approved_model_comparison": baseline,
        "training_seconds": time.perf_counter() - started,
        "random_seed": SEED,
        "promotion_gate_passed": passed,
        "privacy_note": "Customer IDs are used only to derive prior-transaction aggregates and are excluded from model features.",
        "dataset_note": "BankSim is simulated payment data; metrics are research-demo results, not real-world banking performance.",
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate_path = output.with_name(output.stem + ".candidate" + output.suffix)
    joblib.dump({"pipeline": model, "metadata": metadata}, candidate_path)
    if passed:
        os.replace(candidate_path, output)
    else:
        candidate_path.unlink(missing_ok=True)
    METRICS.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if tracking:
        try:
            import mlflow
            mlflow.set_experiment("FraudGuard-BankSim")
            with mlflow.start_run():
                mlflow.log_params({"algorithm": best_name, "schema_version": SCHEMA_VERSION,
                                   "threshold": threshold, "seed": SEED, "dataset": Path(csv).name,
                                   "rows": len(frame)})
                mlflow.log_metrics({f"validation_{k}": v for k, v in validation_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_artifact(str(METRICS))
                mlflow.sklearn.log_model(model, artifact_path="model")
        except ImportError:
            pass
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=os.getenv("BANKSIM_DATA", str(DEFAULT_DATA)))
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()
    print(json.dumps(train(args.csv, args.output), indent=2))


if __name__ == "__main__":
    main()
