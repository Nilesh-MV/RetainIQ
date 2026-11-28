"""Shared project settings, paths, and illustrative business assumptions."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = PROJECT_ROOT / "models"
FINAL_MODEL_PATH = MODEL_DIR / "final_model.pkl"
MODEL_META_PATH = MODEL_DIR / "model_meta.json"
LOGISTIC_REGRESSION_MODEL_PATH = MODEL_DIR / "logistic_regression.pkl"
RANDOM_FOREST_MODEL_PATH = MODEL_DIR / "random_forest.pkl"
XGBOOST_MODEL_PATH = MODEL_DIR / "xgboost.pkl"

REPORTS_DIR = PROJECT_ROOT / "reports"
FROZEN_PATH = REPORTS_DIR / "frozen.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
OOF_PREDICTIONS_PATH = REPORTS_DIR / "oof_predictions.csv"
TIER_CUTOFFS_PATH = REPORTS_DIR / "tier_cutoffs.json"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
TEST_SIZE = 0.20

# Illustrative assumptions only; the public dataset contains no offer economics.
BUSINESS_ASSUMPTIONS = {
    "retained_value": 600,
    "offer_cost": 50,
    "offer_success": 0.30,
}


def get_frozen_threshold(path: str | Path = FROZEN_PATH) -> float:
    """Read the frozen operating probability threshold from reports/frozen.json."""
    data = json.loads(Path(path).read_text())
    return float(data["threshold"])


def compute_break_even_threshold(
    offer_cost: float = BUSINESS_ASSUMPTIONS["offer_cost"],
    offer_success: float = BUSINESS_ASSUMPTIONS["offer_success"],
    retained_value: float = BUSINESS_ASSUMPTIONS["retained_value"],
) -> float:
    """Compute theoretical break-even churn probability = cost / (success * retained_value)."""
    denom = float(offer_success) * float(retained_value)
    if denom <= 0:
        raise ValueError("offer_success * retained_value must be positive.")
    return float(offer_cost) / denom
