"""Shared project settings and illustrative business assumptions."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MODEL_DIR = PROJECT_ROOT / "models"
LOGISTIC_REGRESSION_MODEL_PATH = MODEL_DIR / "logistic_regression.pkl"
RANDOM_FOREST_MODEL_PATH = MODEL_DIR / "random_forest.pkl"
XGBOOST_MODEL_PATH = MODEL_DIR / "xgboost.pkl"
RANDOM_SEED = 42
TEST_SIZE = 0.20

# Illustrative assumptions only; the public dataset contains no offer economics.
BUSINESS_ASSUMPTIONS = {
    "retained_value": 600,
    "offer_cost": 50,
    "offer_success": 0.30,
}
