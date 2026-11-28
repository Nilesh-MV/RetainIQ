"""Unit tests for input schema validation, priority tier cutoffs, and customer scoring."""
import joblib
import numpy as np
import pandas as pd
import pytest

from retainiq.config import FINAL_MODEL_PATH, get_frozen_threshold
from retainiq.data import split_data
from retainiq.schema import REQUIRED_FEATURES, validate_input
from retainiq.scoring import assign_priority_tier, compute_tier_cutoffs, score_customers


def _valid_row() -> dict:
    return {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 1020.0,
    }


def test_validate_input_missing_column():
    df = pd.DataFrame([_valid_row()]).drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Missing required column"):
        validate_input(df)


def test_validate_input_blank_and_non_numeric_total_charges():
    df_blank = pd.DataFrame([_valid_row(), {**_valid_row(), "TotalCharges": "   "}])
    with pytest.raises(ValueError, match="TotalCharges.*2"):
        validate_input(df_blank)

    cleaned, warnings = validate_input(df_blank, drop_blank_total_charges=True)
    assert len(cleaned) == 1
    assert any("Excluded 1 row" in w for w in warnings)

    df_bad_num = pd.DataFrame([{**_valid_row(), "MonthlyCharges": "abc"}])
    with pytest.raises(ValueError, match="Non-numeric.*MonthlyCharges"):
        validate_input(df_bad_num)


def test_validate_input_out_of_range_and_bad_category():
    df_range = pd.DataFrame([{**_valid_row(), "MonthlyCharges": -5.0}])
    with pytest.raises(ValueError, match="Out-of-range.*MonthlyCharges"):
        validate_input(df_range)

    df_cat = pd.DataFrame([{**_valid_row(), "Contract": "Quarterly"}])
    with pytest.raises(ValueError, match="Unexpected category.*Contract"):
        validate_input(df_cat)


def test_validate_input_churn_labels_and_zero_tenure_warning():
    df_bad_churn = pd.DataFrame([{**_valid_row(), "Churn": "1"}])
    with pytest.raises(ValueError, match="Churn"):
        validate_input(df_bad_churn)

    df_zero = pd.DataFrame([{**_valid_row(), "tenure": 0, "TotalCharges": 0.0, "Churn": "No"}])
    features_df, warnings = validate_input(df_zero)
    assert list(features_df.columns) == list(REQUIRED_FEATURES)
    assert "Churn" not in features_df.columns
    assert any("tenure == 0" in w for w in warnings)


def test_tier_cutoffs_and_score_customers(tmp_path):
    cutoffs = compute_tier_cutoffs(out_path=tmp_path / "tier_cutoffs.json")
    assert 0.0 < cutoffs["medium_min"] < cutoffs["high_min"] < 1.0
    tiers = assign_priority_tier(np.array([0.05, 0.25, 0.70]), tier_cutoffs=cutoffs)
    assert tiers == ["Low", "Medium", "High"]

    model = joblib.load(FINAL_MODEL_PATH)
    X_train, _, _, _ = split_data()
    scored = score_customers(model, X_train.iloc[:5], threshold=get_frozen_threshold(), tier_cutoffs=cutoffs)
    assert list(scored.columns) == ["churn_probability", "decision", "priority_tier"]
    assert scored["decision"].dtype == bool
    assert set(scored["priority_tier"]).issubset({"Low", "Medium", "High"})
