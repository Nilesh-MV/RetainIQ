"""One-command reproducible model training from frozen choices in reports/frozen.json.

Rebuilds models/final_model.pkl, models/model_meta.json, and reports/tier_cutoffs.json
using ONLY the frozen hyperparameters and training split from split_data().
Never modifies reports/frozen.json or reports/metrics.json.

Use --check to verify the rebuilt model matches reports/metrics.json on the locked
test split within numeric tolerance (1e-4 for rates/AUCs/Brier, exact confusion matrix).
"""
import argparse
import json
import sys

import joblib
from sklearn.calibration import CalibratedClassifierCV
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

from retainiq.config import (
    FINAL_MODEL_PATH,
    FROZEN_PATH,
    METRICS_PATH,
    MODEL_DIR,
    MODEL_META_PATH,
    TIER_CUTOFFS_PATH,
)
from retainiq.data import split_data
from retainiq.modeling import build_pipeline, write_model_metadata
from retainiq.scoring import compute_tier_cutoffs

METRIC_TOLERANCE = 1e-4


def _build_base_estimator(model_family: str, hyperparameters: dict, imbalance_method: str):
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


def train_frozen_model(check: bool = False) -> None:
    frozen = json.loads(FROZEN_PATH.read_text())
    seed = int(frozen["seed"])
    calibration_method = frozen["calibration_method"]
    imbalance_method = frozen["imbalance_method"]

    X_train, X_test, y_train, y_test = split_data(random_state=seed)

    base_clf = _build_base_estimator(
        frozen["model_family"],
        frozen["hyperparameters"],
        imbalance_method,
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

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, FINAL_MODEL_PATH)
    meta = write_model_metadata(meta_path=MODEL_META_PATH, frozen_path=FROZEN_PATH)
    cutoffs = compute_tier_cutoffs(out_path=TIER_CUTOFFS_PATH)

    print(f"Rebuilt {FINAL_MODEL_PATH} ({FINAL_MODEL_PATH.stat().st_size / (1024 * 1024):.3f} MB)")
    print(f"Updated {MODEL_META_PATH} (hash={meta['frozen_json_sha256'][:12]}...)")
    print(f"Updated {TIER_CUTOFFS_PATH} (medium>={cutoffs['medium_min']}, high>={cutoffs['high_min']})")

    if check:
        expected = json.loads(METRICS_PATH.read_text())
        threshold = float(frozen["threshold"])
        y_prob = final_model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        y_arr = y_test.to_numpy()

        observed = {
            "pr_auc": float(average_precision_score(y_arr, y_prob)),
            "roc_auc": float(roc_auc_score(y_arr, y_prob)),
            "brier_score": float(brier_score_loss(y_arr, y_prob)),
            "recall": float(recall_score(y_arr, y_pred)),
            "precision": float(precision_score(y_arr, y_pred)),
            "f1": float(f1_score(y_arr, y_pred)),
            "accuracy": float(accuracy_score(y_arr, y_pred)),
        }
        targets = {
            "pr_auc": float(expected["pr_auc"]),
            "roc_auc": float(expected["roc_auc"]),
            "brier_score": float(expected["brier_score"]),
            "recall": float(expected["at_frozen_threshold"]["recall"]),
            "precision": float(expected["at_frozen_threshold"]["precision"]),
            "f1": float(expected["at_frozen_threshold"]["f1"]),
            "accuracy": float(expected["at_frozen_threshold"]["accuracy"]),
        }

        failures = []
        for k, obs_val in observed.items():
            diff = abs(obs_val - targets[k])
            if diff > METRIC_TOLERANCE:
                failures.append(
                    f"{k}: observed={obs_val:.6f} vs expected={targets[k]:.6f} "
                    f"(diff={diff:.6f} > tol={METRIC_TOLERANCE})"
                )

        obs_cm = confusion_matrix(y_arr, y_pred).tolist()
        exp_cm = expected["at_frozen_threshold"]["confusion_matrix"]
        if obs_cm != exp_cm:
            failures.append(f"confusion_matrix: observed={obs_cm} vs expected={exp_cm}")

        if failures:
            print("REPRODUCIBILITY CHECK FAILED:", file=sys.stderr)
            for msg in failures:
                print(" -", msg, file=sys.stderr)
            sys.exit(1)

        print(
            f"--check PASSED (tolerance={METRIC_TOLERANCE}): "
            f"PR-AUC={observed['pr_auc']:.4f}, ROC-AUC={observed['roc_auc']:.4f}, "
            f"Recall@{threshold:.2f}={observed['recall']:.4f}, Brier={observed['brier_score']:.5f}, CM={obs_cm}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild frozen RetainIQ model artifacts.")
    parser.add_argument(
        "--check",
        action="store_true",
        help=f"Verify reproduced test metrics match reports/metrics.json within {METRIC_TOLERANCE}.",
    )
    args = parser.parse_args()
    train_frozen_model(check=args.check)


if __name__ == "__main__":
    main()
