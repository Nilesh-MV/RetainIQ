"""Load, clean, and split the public Telco Customer Churn data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_PATH, RANDOM_SEED, TEST_SIZE


def load_and_clean(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and apply the project's canonical cleaning steps."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).drop_duplicates().copy()
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def split_data(
    df: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return a single stratified train/test split using project defaults."""
    data = load_and_clean() if df is None else df
    X = data.drop(columns=["Churn"])
    y = data["Churn"]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
