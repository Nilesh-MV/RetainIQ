"""Reusable SHAP explainability utilities aggregated to original raw features.

XGBoost TreeExplainer values are computed in log-odds (margin) units.
Predicted churn probability relates to the additive margin via:
    probability = 1 / (1 + exp(-(base_value + sum(shap_values))))
"""
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def _map_transformed_to_original(
    preprocessor,
    transformed_names: list[str],
    original_columns: list[str],
) -> list[str]:
    """Map each transformed ColumnTransformer output column back to its original feature."""
    # Sort candidate original names longest-first to avoid prefix collisions.
    candidates = sorted(original_columns, key=len, reverse=True)
    prefix_names = [name for name, _, _ in preprocessor.transformers_ if name != "remainder"]

    mapped: list[str] = []
    for feat_name in transformed_names:
        stripped = feat_name
        for pfx in prefix_names:
            token = f"{pfx}__"
            if stripped.startswith(token):
                stripped = stripped[len(token) :]
                break

        matched = None
        for orig in candidates:
            if stripped == orig or stripped.startswith(f"{orig}_"):
                matched = orig
                break
        if matched is None:
            raise ValueError(f"Could not map transformed feature {feat_name!r} to original columns.")
        mapped.append(matched)
    return mapped


def compute_aggregated_shap(
    pipeline: Pipeline,
    raw_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    explainer=None,
) -> dict:
    """Compute SHAP values on transformed features and sum one-hot columns back to raw columns.

    Values are returned in log-odds (margin) units alongside predicted probabilities.
    """
    if len(raw_df) == 0:
        raise ValueError("raw_df must contain at least one row.")

    feature_transformer = pipeline[:-1]
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    X_trans = feature_transformer.transform(raw_df)
    if hasattr(X_trans, "toarray"):
        X_trans_dense = X_trans.toarray()
    else:
        X_trans_dense = np.asarray(X_trans)

    transformed_names = list(preprocessor.get_feature_names_out())
    original_cols = list(raw_df.columns)
    mapped_cols = _map_transformed_to_original(preprocessor, transformed_names, original_cols)

    if hasattr(model, "coef_"):
        if background_df is None:
            raise ValueError("background_df is required when explaining a linear pipeline.")
        bg_trans = feature_transformer.transform(background_df)
        if hasattr(bg_trans, "toarray"):
            bg_trans = bg_trans.toarray()
        explainer = shap.LinearExplainer(model, bg_trans)
        raw_shap = np.asarray(explainer.shap_values(X_trans_dense))
        base_value = float(np.asarray(explainer.expected_value).ravel()[0])
    else:
        tree_explainer = shap.TreeExplainer(model) if explainer is None else explainer
        raw_shap = np.asarray(tree_explainer.shap_values(X_trans_dense))
        if raw_shap.ndim == 3:
            raw_shap = raw_shap[:, :, 1]
        ev_arr = np.asarray(tree_explainer.expected_value).ravel()
        base_value = float(ev_arr[-1])

    agg_df = pd.DataFrame(0.0, index=raw_df.index, columns=original_cols)
    for col_idx, orig_col in enumerate(mapped_cols):
        agg_df[orig_col] += raw_shap[:, col_idx]

    margins = base_value + agg_df.sum(axis=1).to_numpy()
    probabilities = 1.0 / (1.0 + np.exp(-margins))
    return {
        "shap_values": agg_df,
        "base_value": base_value,
        "margins": margins,
        "probabilities": probabilities,
        "unit": "log-odds",
    }


def explain_customer(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    top_k: int = 5,
    background_df: pd.DataFrame | None = None,
    explainer=None,
) -> dict:
    """Return top-k aggregated SHAP drivers (log-odds) and predicted probability for one customer."""
    if len(row_df) != 1:
        raise ValueError(f"explain_customer expects exactly 1 row, got {len(row_df)}.")

    res = compute_aggregated_shap(
        pipeline, row_df, background_df=background_df, explainer=explainer
    )
    shap_row = res["shap_values"].iloc[0]
    raw_row = row_df.iloc[0]

    ordered = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index)
    drivers = []
    for feat, contrib in ordered.iloc[:top_k].items():
        val = raw_row[feat]
        if hasattr(val, "item"):
            val = val.item()
        c_float = float(contrib)
        direction = (
            "increases churn risk"
            if c_float > 0
            else ("decreases churn risk" if c_float < 0 else "neutral")
        )
        drivers.append(
            {
                "feature": feat,
                "value": val,
                "contribution": c_float,
                "direction": direction,
            }
        )

    return {
        "probability": float(res["probabilities"][0]),
        "base_value": float(res["base_value"]),
        "margin": float(res["margins"][0]),
        "unit": res["unit"],
        "top_drivers": drivers,
    }
