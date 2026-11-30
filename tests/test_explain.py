"""Unit tests for SHAP aggregation and local customer explanations."""
import joblib
import numpy as np

from retainiq.config import MODEL_DIR
from retainiq.data import split_data
from retainiq.explain import compute_aggregated_shap, explain_customer


def test_aggregated_shap_additivity_and_shapes():
    model = joblib.load(MODEL_DIR / "final_model.pkl")
    X_train, _, _, _ = split_data()
    sample = X_train.iloc[:6].copy()
    sample.iloc[0, sample.columns.get_loc("tenure")] = 0
    sample.iloc[0, sample.columns.get_loc("TotalCharges")] = 0.0

    res = compute_aggregated_shap(model, sample)
    shap_df = res["shap_values"]

    assert res["unit"] == "log-odds"
    assert shap_df.shape == (6, 19)
    assert list(shap_df.columns) == list(sample.columns)

    # Additivity check against raw pipeline margin and predict_proba
    X_trans = model[:-1].transform(sample)
    raw_margins = model.named_steps["model"].predict(X_trans, output_margin=True)
    reconstructed_margins = res["base_value"] + shap_df.sum(axis=1).to_numpy()
    assert np.allclose(reconstructed_margins, raw_margins, atol=1e-4)

    model_probs = model.predict_proba(sample)[:, 1]
    assert np.allclose(res["probabilities"], model_probs, atol=1e-5)


def test_explain_customer_top_k_drivers():
    model = joblib.load(MODEL_DIR / "final_model.pkl")
    X_train, _, _, _ = split_data()
    row = X_train.iloc[[0]]

    explanation = explain_customer(model, row, top_k=5)
    assert explanation["unit"] == "log-odds"
    assert 0.0 <= explanation["probability"] <= 1.0
    assert len(explanation["top_drivers"]) == 5

    required_keys = {"feature", "value", "contribution", "direction"}
    for driver in explanation["top_drivers"]:
        assert required_keys.issubset(driver.keys())
        assert driver["feature"] in row.columns
        assert driver["direction"] in {
            "increases churn risk",
            "decreases churn risk",
            "neutral",
        }

    abs_vals = [abs(d["contribution"]) for d in explanation["top_drivers"]]
    assert abs_vals == sorted(abs_vals, reverse=True)
