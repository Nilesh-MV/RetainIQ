"""Tests for batch portfolio scoring logic and the Streamlit Customer Portfolio page."""
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from retainiq.config import DATA_PATH, FINAL_MODEL_PATH, PROJECT_ROOT, get_frozen_threshold
from retainiq.scoring import compute_retrospective_metrics, score_batch


def _valid_batch_rows() -> list[dict]:
    return [
        {
            "customerID": "CUST-001",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 85.0,
            "TotalCharges": 170.0,
            "Churn": "Yes",
        },
        {
            "customerID": "CUST-002",
            "gender": "Male",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "Yes",
            "tenure": 60,
            "PhoneService": "Yes",
            "MultipleLines": "Yes",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "Yes",
            "DeviceProtection": "Yes",
            "TechSupport": "Yes",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Two year",
            "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)",
            "MonthlyCharges": 58.0,
            "TotalCharges": 3480.0,
            "Churn": "No",
        },
    ]


def test_score_batch_missing_column_and_bad_category():
    model = joblib.load(FINAL_MODEL_PATH)
    df_missing = pd.DataFrame(_valid_batch_rows()).drop(columns=["PaymentMethod"])
    with pytest.raises(ValueError, match="Missing required column"):
        score_batch(model, df_missing, threshold=0.25)

    bad_rows = _valid_batch_rows()
    bad_rows[0]["Contract"] = "Three year"
    with pytest.raises(ValueError, match="Unexpected category"):
        score_batch(model, pd.DataFrame(bad_rows), threshold=0.25)


def test_score_batch_blank_total_charges_consent_and_zero_tenure_warning():
    model = joblib.load(FINAL_MODEL_PATH)
    rows = _valid_batch_rows()
    rows.append({**rows[0], "customerID": "CUST-BLANK", "tenure": 0, "TotalCharges": " "})
    rows.append({**rows[1], "customerID": "CUST-ZERO", "tenure": 0, "TotalCharges": 0.0})
    df = pd.DataFrame(rows)

    # Without consent, blank TotalCharges raises ValueError
    with pytest.raises(ValueError, match="Blank or missing values in 'TotalCharges'"):
        score_batch(model, df, threshold=0.25, drop_blank_total_charges=False)

    # With consent, blank row is excluded and tenure-0 warning is emitted
    res = score_batch(model, df, threshold=0.25, drop_blank_total_charges=True)
    scored = res["scored_df"]
    assert len(scored) == 3
    assert "CUST-BLANK" not in scored["customerID"].tolist()
    assert any("Excluded 1 row" in w for w in res["warnings"])
    assert any("tenure == 0" in w for w in res["warnings"])


def test_score_batch_export_columns_ranking_and_retrospective():
    model = joblib.load(FINAL_MODEL_PATH)
    df = pd.DataFrame(_valid_batch_rows())
    thresh = get_frozen_threshold()
    res = score_batch(model, df, threshold=thresh)
    scored = res["scored_df"]

    for col in (
        "customerID",
        "churn_probability",
        "decision",
        "priority_tier",
        "expected_net_value",
        "actual_churn",
    ):
        assert col in scored.columns
    # Sorted highest probability first
    assert scored["churn_probability"].iloc[0] >= scored["churn_probability"].iloc[1]
    assert scored["customerID"].iloc[0] == "CUST-001"

    retro = compute_retrospective_metrics(
        scored["actual_churn"].to_numpy(),
        scored["churn_probability"].to_numpy(),
        threshold=thresh,
    )
    assert retro["rows"] == 2
    assert retro["roc_auc"] == 1.0


def test_customer_portfolio_page_loads_and_scores_bundled_sample():
    page_path = str(PROJECT_ROOT / "app" / "pages" / "1_Customer_Portfolio.py")
    at = AppTest.from_file(page_path, default_timeout=90).run()
    assert not at.exception and not at.error

    # Check bundled Telco CSV with blank TotalCharges without consent -> shows error cleanly
    at.checkbox(key="portfolio_use_sample").check().run()
    assert len(at.error) >= 1
    assert not at.exception

    # Enable blank-TotalCharges exclusion consent -> scores all 7,032 rows cleanly with warnings
    at.checkbox(key="portfolio_drop_blank_tc").check().run()
    assert not at.exception and not at.error
    assert len(at.warning) >= 2  # blank exclusion + retrospective label warning
    assert "7,032" in " ".join(m.value for m in at.metric)
    assert DATA_PATH.is_file()
