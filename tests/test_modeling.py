"""Unit tests for modeling pipeline, profit calculation, and saved final model."""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from retainiq.config import MODEL_DIR, PROJECT_ROOT, RANDOM_SEED
from retainiq.data import split_data
from retainiq.modeling import (
    build_pipeline,
    check_model_metadata,
    compute_decile_table,
    compute_expected_profit,
    compute_ranked_profit_curve,
    write_model_metadata,
)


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


def test_compute_ranked_profit_curve_tiny_example():
    # 4 customers: probs [0.9, 0.6, 0.4, 0.1], labels [1, 0, 1, 0]
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.6, 0.4, 0.1])
    assumptions = {"retained_value": 600, "offer_cost": 50, "offer_success": 0.30}
    curve, summary = compute_ranked_profit_curve(y_true, y_prob, assumptions)
    # Contact 0 -> 0; top 1 (TP) -> +130; top 2 (1 TP, 1 FP) -> +80;
    # top 3 (2 TP, 1 FP) -> +210; all 4 (2 TP, 2 FP) -> +160
    assert curve["total_profit"].tolist() == [0.0, 130.0, 80.0, 210.0, 160.0]
    assert summary["contact_none_profit"] == 0.0
    assert summary["contact_all_profit"] == 160.0
    assert summary["oracle_profit"] == 260.0


def test_decile_table_and_business_impact_match_metrics():
    import json

    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    y_prob = np.linspace(0.95, 0.05, 10)
    dec = compute_decile_table(y_true, y_prob)
    assert len(dec) == 10
    assert dec["customers"].sum() == 10
    assert dec["churners"].sum() == 3
    assert dec["cum_share_churners"].iloc[-1] == 1.0

    impact_path = PROJECT_ROOT / "reports" / "business_impact.json"
    metrics_path = PROJECT_ROOT / "reports" / "metrics.json"
    if impact_path.is_file() and metrics_path.is_file():
        impact = json.loads(impact_path.read_text())
        metrics = json.loads(metrics_path.read_text())
        tn, fp = metrics["at_frozen_threshold"]["confusion_matrix"][0]
        fn, tp = metrics["at_frozen_threshold"]["confusion_matrix"][1]
        expected = tp * 130 - fp * 50
        assert expected == 23890
        assert impact["test"]["model_profit_at_frozen_threshold"] == expected


def test_model_metadata_check_detects_mismatch(tmp_path):
    meta_file = tmp_path / "model_meta.json"
    base_meta = write_model_metadata(meta_path=meta_file)
    assert "python" in base_meta["versions"]
    assert "numpy" in base_meta["versions"]
    assert check_model_metadata(meta_path=meta_file) == []

    # Different Python (or pandas) version alone must NOT trigger a warning
    py_only_meta = json.loads(json.dumps(base_meta))
    py_only_meta["versions"]["python"] = "3.11.0"
    py_only_meta["versions"]["pandas"] = "0.0.0"
    meta_file.write_text(json.dumps(py_only_meta))
    assert check_model_metadata(meta_path=meta_file) == []

    # Checked ML libraries must each trigger a warning when mismatched
    for pkg in ("scikit-learn", "xgboost", "numpy", "shap"):
        bad_meta = json.loads(json.dumps(base_meta))
        bad_meta["versions"][pkg] = "0.0.0"
        meta_file.write_text(json.dumps(bad_meta))
        warnings = check_model_metadata(meta_path=meta_file)
        assert any(pkg in w for w in warnings), f"Expected warning for {pkg}"
