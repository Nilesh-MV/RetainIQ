"""Final one-time test-set evaluation from frozen modelling choices."""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from retainiq.config import BUSINESS_ASSUMPTIONS, MODEL_DIR, PROJECT_ROOT
from retainiq.data import split_data
from retainiq.modeling import build_pipeline, compute_expected_profit


def _build_base_estimator(model_family: str, hyperparameters: dict, imbalance_method: str, seed: int):
    params = dict(hyperparameters)
    if model_family == "logistic_regression":
        if imbalance_method == "class_weight":
            params.setdefault("class_weight", "balanced")
        return LogisticRegression(**params)
    if model_family == "random_forest":
        if imbalance_method == "class_weight":
            params.setdefault("class_weight", "balanced")
        return RandomForestClassifier(**params)
    if model_family == "xgboost":
        return XGBClassifier(**params)
    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_aucs, roc_aucs, recalls = [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if yt.min() == yt.max():
            continue
        pr_aucs.append(average_precision_score(yt, yp))
        roc_aucs.append(roc_auc_score(yt, yp))
        recalls.append(recall_score(yt, (yp >= threshold).astype(int)))
    return {
        "pr_auc_95ci": [round(float(np.percentile(pr_aucs, 2.5)), 4), round(float(np.percentile(pr_aucs, 97.5)), 4)],
        "roc_auc_95ci": [round(float(np.percentile(roc_aucs, 2.5)), 4), round(float(np.percentile(roc_aucs, 97.5)), 4)],
        "recall_95ci": [round(float(np.percentile(recalls, 2.5)), 4), round(float(np.percentile(recalls, 97.5)), 4)],
    }


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    frozen = json.loads((reports_dir / "frozen.json").read_text())
    seed = int(frozen["seed"])
    threshold = float(frozen["threshold"])
    calibration_method = frozen["calibration_method"]
    imbalance_method = frozen["imbalance_method"]

    X_train, X_test, y_train, y_test = split_data(random_state=seed)

    base_clf = _build_base_estimator(
        frozen["model_family"],
        frozen["hyperparameters"],
        imbalance_method,
        seed,
    )
    pipeline = build_pipeline(
        base_clf,
        feature_names=frozen["features"],
        use_smote=(imbalance_method == "smote"),
        random_state=seed,
    )

    if calibration_method in ("sigmoid", "isotonic"):
        final_model = CalibratedClassifierCV(pipeline, method=calibration_method, cv=5)
    elif calibration_method == "none":
        final_model = pipeline
    else:
        raise ValueError(f"Unsupported calibration_method: {calibration_method!r}")

    final_model.fit(X_train, y_train)

    y_prob = final_model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    y_pred_05 = (y_prob >= 0.5).astype(int)
    y_test_arr = y_test.to_numpy()

    cm = confusion_matrix(y_test_arr, y_pred).tolist()
    cis = _bootstrap_ci(y_test_arr, y_prob, threshold=threshold, n_resamples=1000, seed=seed)
    profit_row = compute_expected_profit(
        y_test_arr, y_prob, np.array([threshold]), BUSINESS_ASSUMPTIONS
    ).iloc[0]

    metrics = {
        "frozen_date": frozen["date"],
        "model_family": frozen["model_family"],
        "calibration_method": calibration_method,
        "threshold": threshold,
        "test_rows": int(len(y_test_arr)),
        "test_churn_rate": round(float(y_test_arr.mean()), 4),
        "majority_class_accuracy": round(float(1.0 - y_test_arr.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_test_arr, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_test_arr, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_test_arr, y_prob)), 5),
        "at_frozen_threshold": {
            "threshold": threshold,
            "recall": round(float(recall_score(y_test_arr, y_pred)), 4),
            "precision": round(float(precision_score(y_test_arr, y_pred)), 4),
            "f1": round(float(f1_score(y_test_arr, y_pred)), 4),
            "accuracy": round(float(accuracy_score(y_test_arr, y_pred)), 4),
            "confusion_matrix": cm,
            "share_targeted": round(float(profit_row["share_targeted"]), 4),
            "expected_profit_illustrative": round(float(profit_row["total_profit"]), 2),
            "expected_profit_per_customer_illustrative": round(float(profit_row["profit_per_customer"]), 2),
        },
        "at_default_0.5_threshold": {
            "threshold": 0.5,
            "recall": round(float(recall_score(y_test_arr, y_pred_05)), 4),
            "precision": round(float(precision_score(y_test_arr, y_pred_05)), 4),
            "f1": round(float(f1_score(y_test_arr, y_pred_05)), 4),
            "accuracy": round(float(accuracy_score(y_test_arr, y_pred_05)), 4),
            "confusion_matrix": confusion_matrix(y_test_arr, y_pred_05).tolist(),
        },
        "bootstrap_95ci_1000": cis,
        "business_assumptions_illustrative": BUSINESS_ASSUMPTIONS,
    }

    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # Final calibration assessment plot on held-out test split
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    CalibrationDisplay.from_predictions(
        y_test_arr,
        y_prob,
        n_bins=10,
        name=f"Final {frozen['model_family']} ({calibration_method} cal, Brier={metrics['brier_score']:.4f})",
        ax=ax,
    )
    ax.set(
        title="Final Held-Out Test Calibration Assessment (Reliability Curve)",
        xlabel="Mean predicted probability",
        ylabel="Observed churn fraction",
    )
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(figures_dir / "calibration_test_reliability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    model_path = MODEL_DIR / "final_model.pkl"
    joblib.dump(final_model, model_path)
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"Saved {model_path} ({size_mb:.3f} MB)")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
