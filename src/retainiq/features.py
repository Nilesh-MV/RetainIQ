"""Row-wise RetainIQ feature transformations."""
from functools import partial
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

ADDON_COLUMNS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def _require_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def add_average_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Add average spend, using MonthlyCharges for customers with zero tenure."""
    _require_columns(df, ("TotalCharges", "tenure", "MonthlyCharges"))
    result = df.copy()
    tenure = result["tenure"]
    average = result["TotalCharges"].div(tenure.where(tenure.ne(0), 1))
    result["AverageMonthlySpend"] = average.where(tenure.ne(0), result["MonthlyCharges"])
    return result


def add_tenure_band(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket customer tenure into coarse lifecycle bands (handles tenure == 0)."""
    _require_columns(df, ("tenure",))
    result = df.copy()
    tenure = result["tenure"]
    conditions = [
        tenure <= 12,
        (tenure > 12) & (tenure <= 24),
        (tenure > 24) & (tenure <= 48),
    ]
    choices = ["0-12", "13-24", "25-48"]
    result["TenureBand"] = np.select(conditions, choices, default="49+")
    return result


def add_addon_count(df: pd.DataFrame) -> pd.DataFrame:
    """Count active optional add-on services ('Yes') across the 6 add-on columns."""
    _require_columns(df, ADDON_COLUMNS)
    result = df.copy()
    result["AddonServiceCount"] = (result[list(ADDON_COLUMNS)] == "Yes").sum(axis=1).astype(int)
    return result


def add_internet_without_security_support(df: pd.DataFrame) -> pd.DataFrame:
    """Flag customers with internet service but neither OnlineSecurity nor TechSupport."""
    _require_columns(df, ("InternetService", "OnlineSecurity", "TechSupport"))
    result = df.copy()
    flag = (
        (result["InternetService"] != "No")
        & (result["OnlineSecurity"] == "No")
        & (result["TechSupport"] == "No")
    )
    result["InternetWithoutSecuritySupport"] = flag.astype(int)
    return result


def add_contract_payment_interaction(df: pd.DataFrame) -> pd.DataFrame:
    """Combine Contract and PaymentMethod into an explicit interaction category."""
    _require_columns(df, ("Contract", "PaymentMethod"))
    result = df.copy()
    result["Contract_PaymentMethod"] = (
        result["Contract"].astype(str) + "__" + result["PaymentMethod"].astype(str)
    )
    return result


FEATURE_REGISTRY = {
    "tenure_band": add_tenure_band,
    "addon_count": add_addon_count,
    "average_monthly_spend": add_average_monthly_spend,
    "internet_without_security_support": add_internet_without_security_support,
    "contract_payment_interaction": add_contract_payment_interaction,
}


def apply_features(df: pd.DataFrame, feature_names: tuple[str, ...] = ()) -> pd.DataFrame:
    """Apply a sequence of registered row-wise feature functions."""
    result = df.copy()
    for name in feature_names:
        if name not in FEATURE_REGISTRY:
            raise KeyError(f"Unknown feature name: {name!r}. Valid: {sorted(FEATURE_REGISTRY)}")
        result = FEATURE_REGISTRY[name](result)
    return result


def make_feature_transformer(feature_names: Iterable[str] = ()) -> FunctionTransformer:
    """Build a picklable sklearn FunctionTransformer for the requested features."""
    names = tuple(feature_names)
    return FunctionTransformer(partial(apply_features, feature_names=names), validate=False)
