"""Unit tests for modeling pipeline, profit calculation, and saved final model."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from retainiq.config import MODEL_DIR, RANDOM_SEED
from retainiq.data import split_data
from retainiq.modeling import build_pipeline, compute_expected_profit


def test_pipeline_accepts_raw_19_columns_including_zero_tenure():
    X_train, _, y_train, _ = split_data()
    pipe = build_pipeline(LogisticRegression(max_iter=500, random_state=RANDOM_SEED))
    pipe.fit(X_train.iloc[:300], y_train.iloc[:300])

    sample = X_train.iloc[:3].copy()
    sample.iloc[0, sample.columns.get_loc("tenure")] = 0
    sample.iloc[0, sample.columns.get_loc("TotalCharges")] = 0.0
    probs = pipe.predict_proba(sample)[:, 1]
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_final_model_artifact_scores_raw_inputs():
    model_path = MODEL_DIR / "final_model.pkl"
    assert model_path.is_file()
    model = joblib.load(model_path)

    X_train, _, _, _ = split_data()
    sample = X_train.iloc[:5].copy()
    sample.iloc[0, sample.columns.get_loc("tenure")] = 0
    sample.iloc[0, sample.columns.get_loc("TotalCharges")] = 0.0
    probs = model.predict_proba(sample)[:, 1]
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_compute_expected_profit_matches_formula():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.8, 0.6, 0.2, 0.1])
    assumptions = {"retained_value": 600, "offer_cost": 50, "offer_success": 0.30}
    df = compute_expected_profit(y_true, y_prob, np.array([0.5]), assumptions)
    row = df.iloc[0]
    # 1 TP (+130) + 1 FP (-50) + 2 not contacted (0) = +80
    assert row["tp"] == 1
    assert row["fp"] == 1
    assert row["total_profit"] == 80.0
    assert row["profit_per_customer"] == 20.0
