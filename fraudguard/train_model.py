"""Reproducible, leakage-safe training for the Kaggle credit card dataset."""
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
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
OUT = ROOT / "model" / "fraud_model.joblib"
METRICS = ROOT / "model" / "evaluation.json"
SEED = 42


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load and strictly validate the original labeled CSV."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    expected = FEATURES + [TARGET]
    missing = sorted(set(expected) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    df = df[expected].copy()
    for col in expected:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET])
    df = df.drop_duplicates()
    if df[FEATURES].isna().all(axis=1).any():
        df = df.loc[~df[FEATURES].isna().all(axis=1)]
    # Invalid features are imputed inside the training-only pipeline.
    labels = set(df[TARGET].unique())
    if not labels <= {0, 1} or labels != {0, 1}:
        raise ValueError("Class must contain both binary labels 0 and 1")
    df[TARGET] = df[TARGET].astype("int8")
    if (df["Amount"].dropna() < 0).any():
        raise ValueError("Amount cannot be negative")
    if df[TARGET].value_counts().min() < 5:
        raise ValueError("At least five rows per class are required for stratified splits")
    return df


def build_pipeline(model_name: str, max_depth=None, min_samples_leaf=2, n_estimators=200) -> Pipeline:
    estimator = {
        "tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED,
                                        max_depth=max_depth or 12, min_samples_leaf=min_samples_leaf),
        "forest": RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED,
                                          n_estimators=n_estimators, max_depth=max_depth,
                                          min_samples_leaf=min_samples_leaf, n_jobs=-1),
    }[model_name]
    prep = ColumnTransformer([
        ("components", SimpleImputer(strategy="median", keep_empty_features=True), FEATURES[:-1]),
        ("amount", Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), ["Amount"]),
    ], verbose_feature_names_out=False)
    return Pipeline([("preprocess", prep), ("classifier", estimator)])


def score(y: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, prob)),
            "pr_auc": float(average_precision_score(y, prob)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
            "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
            "threshold": threshold}


def train(csv: str | Path, output: str | Path = OUT, threshold: float = .5,
          tracking: bool = True) -> dict[str, Any]:
    df = load_dataset(csv)
    X, y = df[FEATURES], df[TARGET].to_numpy()
    x_train, x_hold, y_train, y_hold = train_test_split(
        X, y, test_size=.30, random_state=SEED, stratify=y)
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_hold, y_hold, test_size=.5, random_state=SEED, stratify=y_hold)
    started = time.perf_counter()
    candidates = {}
    for name, depth, leaf in (("tree", 8, 2), ("tree", 12, 2),
                              ("forest", 12, 2), ("forest", None, 2)):
        candidate_name = f"{name}_depth_{depth or 'unbounded'}_leaf_{leaf}"
        pipe = build_pipeline(name, max_depth=depth, min_samples_leaf=leaf).fit(x_train, y_train)
        candidates[candidate_name] = (pipe, score(y_valid, pipe.predict_proba(x_valid)[:, 1], threshold))
    best_name, (model, validation) = max(candidates.items(), key=lambda p: p[1][1]["pr_auc"])
    test_metrics = score(y_test, model.predict_proba(x_test)[:, 1], threshold)
    # Minimum operational gate: the candidate must catch some fraud and beat random PR baseline.
    passed = test_metrics["recall"] > 0 and test_metrics["pr_auc"] > float(np.mean(y_test))
    baseline = None
    if Path(output).is_file():
        try:
            approved = joblib.load(output)
            if (isinstance(approved, dict) and approved.get("metadata", {}).get("features") == FEATURES
                    and hasattr(approved.get("pipeline"), "predict_proba")):
                baseline = score(y_test, approved["pipeline"].predict_proba(x_test)[:, 1], threshold)
                passed = passed and test_metrics["pr_auc"] >= baseline["pr_auc"] and test_metrics["recall"] >= baseline["recall"]
        except Exception:
            # An unreadable artifact is not overwritten automatically; operator must resolve it first.
            passed = False
    metadata = {"model_name": best_name, "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                "source": "trained", "dataset": Path(csv).name, "dataset_rows": int(len(df)),
                "features": FEATURES, "target": TARGET, "threshold": threshold,
                "hyperparameters": model.named_steps["classifier"].get_params(deep=False),
                "reference": {"mean": x_train[FEATURES].mean().fillna(0).to_dict(),
                              "std": x_train[FEATURES].std().replace(0, 1).fillna(1).to_dict()},
                "random_seed": SEED, "training_seconds": time.perf_counter() - started,
                "validation": validation, "test": test_metrics, "approved_model_comparison": baseline,
                "promotion_gate_passed": passed,
                "trained_at": datetime.now(timezone.utc).isoformat()}
    # Model saving is deliberately gated; an existing production file remains available on failure.
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate_path = output.with_name(output.stem + ".candidate" + output.suffix)
    joblib.dump({"pipeline": model, "metadata": metadata}, candidate_path)
    if passed:
        os.replace(candidate_path, output)
    else:
        candidate_path.unlink(missing_ok=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if tracking:
        try:
            import mlflow
            mlflow.set_experiment("FraudGuard")
            with mlflow.start_run():
                mlflow.log_params({"algorithm": best_name, "threshold": threshold, "seed": SEED,
                                   "dataset": Path(csv).name, "rows": len(df),
                                   **{f"model_{k}": v for k, v in metadata["hyperparameters"].items()
                                      if isinstance(v, (str, int, float, bool, type(None)))}})
                mlflow.log_metrics({f"validation_{k}": v for k, v in validation.items() if isinstance(v, (int, float))})
                mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))})
                mlflow.log_artifact(str(METRICS))
                mlflow.sklearn.log_model(model, artifact_path="model")
        except ImportError:
            pass
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.getenv("FRAUD_DATA", "data/raw/creditcard.csv"))
    parser.add_argument("--threshold", type=float, default=float(os.getenv("FRAUD_THRESHOLD", ".5")))
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between zero and one")
    print(json.dumps(train(args.csv, threshold=args.threshold), indent=2))


if __name__ == "__main__":
    main()
