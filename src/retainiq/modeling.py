"""Shared CV, preprocessing, pipeline, and evaluation utilities for RetainIQ."""
from typing import Iterable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BUSINESS_ASSUMPTIONS, RANDOM_SEED
from .features import make_feature_transformer

CV_SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "neg_brier": "neg_brier_score",
    "accuracy": "accuracy",
}


def get_cv(n_splits: int = 5, n_repeats: int = 3, random_state: int = RANDOM_SEED) -> RepeatedStratifiedKFold:
    """Return the project's standard repeated stratified cross-validator."""
    return RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )


def make_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer that adapts dynamically to engineered columns."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                make_column_selector(dtype_exclude=np.number),
            ),
            (
                "numerical",
                StandardScaler(),
                make_column_selector(dtype_include=np.number),
            ),
        ]
    )


def build_pipeline(
    model,
    feature_names: Iterable[str] = (),
    use_smote: bool = False,
    random_state: int = RANDOM_SEED,
):
    """Build a leak-free pipeline accepting the 19 raw input columns."""
    steps = [
        ("features", make_feature_transformer(feature_names)),
        ("preprocessor", make_preprocessor()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("model", model))
        return ImbPipeline(steps=steps)
    steps.append(("model", model))
    return Pipeline(steps=steps)


def evaluate_cv(name: str, estimator, X: pd.DataFrame, y: pd.Series, cv=None) -> dict:
    """Run repeated CV and summarize mean/std metrics."""
    splitter = get_cv() if cv is None else cv
    res = cross_validate(estimator, X, y, cv=splitter, scoring=CV_SCORING, n_jobs=-1)
    brier = -res["test_neg_brier"]
    return {
        "model": name,
        "pr_auc_mean": float(res["test_pr_auc"].mean()),
        "pr_auc_std": float(res["test_pr_auc"].std()),
        "roc_auc_mean": float(res["test_roc_auc"].mean()),
        "roc_auc_std": float(res["test_roc_auc"].std()),
        "recall_mean": float(res["test_recall"].mean()),
        "recall_std": float(res["test_recall"].std()),
        "precision_mean": float(res["test_precision"].mean()),
        "precision_std": float(res["test_precision"].std()),
        "f1_mean": float(res["test_f1"].mean()),
        "f1_std": float(res["test_f1"].std()),
        "brier_mean": float(brier.mean()),
        "brier_std": float(brier.std()),
        "accuracy_mean": float(res["test_accuracy"].mean()),
        "accuracy_std": float(res["test_accuracy"].std()),
    }


def compute_expected_profit(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    assumptions: dict | None = None,
) -> pd.DataFrame:
    """Compute expected profit across probability thresholds under stated assumptions."""
    cfg = BUSINESS_ASSUMPTIONS if assumptions is None else assumptions
    retained_value = float(cfg["retained_value"])
    offer_cost = float(cfg["offer_cost"])
    offer_success = float(cfg["offer_success"])

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    n = len(y_arr)
    rows = []
    for t in thresholds:
        targeted = p_arr >= t
        n_targeted = int(targeted.sum())
        tp = int((targeted & (y_arr == 1)).sum())
        fp = int((targeted & (y_arr == 0)).sum())
        fn = int((~targeted & (y_arr == 1)).sum())
        total_profit = tp * (offer_success * retained_value - offer_cost) - fp * offer_cost
        precision = tp / n_targeted if n_targeted > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "threshold": float(t),
                "n_targeted": n_targeted,
                "share_targeted": n_targeted / n,
                "tp": tp,
                "fp": fp,
                "precision": precision,
                "recall": recall,
                "total_profit": float(total_profit),
                "profit_per_customer": float(total_profit / n),
            }
        )
    return pd.DataFrame(rows)
