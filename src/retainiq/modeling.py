"""Shared CV, preprocessing, pipeline, and evaluation utilities for RetainIQ."""
from datetime import date
import hashlib
import json
import platform
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import BUSINESS_ASSUMPTIONS, FROZEN_PATH, MODEL_META_PATH, RANDOM_SEED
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


def compute_ranked_profit_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    assumptions: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute profit vs share of customers contacted (highest predicted risk first)."""
    cfg = BUSINESS_ASSUMPTIONS if assumptions is None else assumptions
    retained_value = float(cfg["retained_value"])
    offer_cost = float(cfg["offer_cost"])
    offer_success = float(cfg["offer_success"])
    net_tp = offer_success * retained_value - offer_cost

    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    order = np.argsort(-p_arr, kind="mergesort")
    y_sorted = y_arr[order]
    p_sorted = p_arr[order]

    n = len(y_arr)
    tp_cum = np.concatenate(([0], np.cumsum(y_sorted)))
    k = np.arange(0, n + 1)
    fp_cum = k - tp_cum
    profits = tp_cum * net_tp - fp_cum * offer_cost

    curve = pd.DataFrame(
        {
            "n_contacted": k,
            "share_contacted": k / n,
            "min_prob_in_group": np.concatenate(([1.0], p_sorted)),
            "tp": tp_cum,
            "fp": fp_cum,
            "total_profit": profits,
            "profit_per_customer": profits / n,
        }
    )

    total_pos = int(y_arr.sum())
    total_neg = int(n - total_pos)
    contact_all_profit = float(total_pos * net_tp - total_neg * offer_cost)
    oracle_profit = float(total_pos * net_tp)
    summary = {
        "n_customers": int(n),
        "n_churners": total_pos,
        "contact_none_profit": 0.0,
        "contact_all_profit": contact_all_profit,
        "oracle_profit": oracle_profit,
        "oracle_share_contacted": total_pos / n,
    }
    return curve, summary


def compute_decile_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Split ranked predictions into 10 risk deciles (1 = highest predicted risk)."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    n = len(y_arr)
    total_churners = int(y_arr.sum())
    base_rate = total_churners / n

    order = np.argsort(-p_arr, kind="mergesort")
    y_sorted = y_arr[order]
    p_sorted = p_arr[order]
    decile_idx = np.array_split(np.arange(n), 10)

    rows = []
    cum_customers = 0
    cum_churners = 0
    for d_num, idx in enumerate(decile_idx, start=1):
        d_y = y_sorted[idx]
        d_p = p_sorted[idx]
        cust = len(idx)
        churners = int(d_y.sum())
        cum_customers += cust
        cum_churners += churners
        churn_rate = churners / cust
        cum_capture = cum_churners / total_churners
        lift = churn_rate / base_rate
        cum_lift = (cum_churners / cum_customers) / base_rate
        rows.append(
            {
                "decile": d_num,
                "customers": cust,
                "churners": churners,
                "churn_rate": round(churn_rate, 4),
                "min_prob": round(float(d_p.min()), 4),
                "max_prob": round(float(d_p.max()), 4),
                "cum_share_customers": round(cum_customers / n, 4),
                "cum_share_churners": round(cum_capture, 4),
                "lift": round(lift, 4),
                "cum_lift": round(cum_lift, 4),
            }
        )
    return pd.DataFrame(rows)


METADATA_CHECKED_PACKAGES = ("scikit-learn", "xgboost", "numpy", "shap")


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "shap": shap.__version__,
        "pandas": pd.__version__,
    }


def write_model_metadata(
    meta_path: str | Path = MODEL_META_PATH,
    frozen_path: str | Path = FROZEN_PATH,
) -> dict:
    """Write runtime package versions, training date, and frozen.json SHA-256."""
    frozen_bytes = Path(frozen_path).read_bytes()
    meta = {
        "training_date": str(date.today()),
        "frozen_json_sha256": hashlib.sha256(frozen_bytes).hexdigest(),
        "versions": _runtime_versions(),
    }
    out_p = Path(meta_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def check_model_metadata(
    meta_path: str | Path = MODEL_META_PATH,
    frozen_path: str | Path = FROZEN_PATH,
) -> list[str]:
    """Compare checked ML package versions and frozen.json hash against model_meta.json."""
    mp = Path(meta_path)
    if not mp.is_file():
        return ["Model metadata file `models/model_meta.json` is missing; run `python scripts/train.py`."]
    meta = json.loads(mp.read_text())
    warnings: list[str] = []
    current = _runtime_versions()
    saved = meta.get("versions", {})
    for pkg in METADATA_CHECKED_PACKAGES:
        cur_ver = current.get(pkg)
        sav_ver = saved.get(pkg)
        if sav_ver and cur_ver and sav_ver != cur_ver:
            warnings.append(f"{pkg} version mismatch: trained with {sav_ver}, running {cur_ver}.")
    fp = Path(frozen_path)
    if fp.is_file() and meta.get("frozen_json_sha256"):
        cur_hash = hashlib.sha256(fp.read_bytes()).hexdigest()
        if cur_hash != meta["frozen_json_sha256"]:
            warnings.append(
                "`reports/frozen.json` hash differs from the config used to build `models/final_model.pkl`."
            )
    return warnings
