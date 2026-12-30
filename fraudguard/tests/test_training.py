import numpy as np
import pandas as pd
import pytest

import train_model as training


def sample_df(n=60):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(n, 29)), columns=training.FEATURES)
    df["Amount"] = np.abs(df["Amount"])
    df["Class"] = [0] * (n - 10) + [1] * 10
    return df


def test_schema_and_stratification(tmp_path):
    path = tmp_path / "valid.csv"
    sample_df().to_csv(path, index=False)
    loaded = training.load_dataset(path)
    assert loaded.columns.tolist() == training.FEATURES + ["Class"]
    assert loaded.Class.value_counts().to_dict() == {0: 50, 1: 10}


def test_missing_dataset_and_columns_fail(tmp_path):
    with pytest.raises(FileNotFoundError):
        training.load_dataset(tmp_path / "absent.csv")
    path = tmp_path / "bad.csv"
    pd.DataFrame({"V1": [1], "Class": [0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        training.load_dataset(path)


def test_pipeline_is_fitted_only_on_supplied_training_rows():
    pipe = training.build_pipeline("tree")
    data = sample_df()
    pipe.fit(data[training.FEATURES], data.Class)
    scaler = pipe.named_steps["preprocess"].named_transformers_["amount"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(data.Amount.mean())
    assert pipe.predict_proba(data[training.FEATURES][:2]).shape == (2, 2)


def test_metrics_include_imbalance_metrics():
    result = training.score(np.array([0, 0, 1, 1]), np.array([.1, .4, .7, .9]), .5)
    assert result["recall"] == 1
    assert result["pr_auc"] == 1
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]
