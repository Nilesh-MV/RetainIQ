"""Load and clean the public Telco Customer Churn data."""
from pathlib import Path

import pandas as pd

from .config import DATA_PATH


def load_and_clean(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and apply the project's canonical cleaning steps."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["TotalCharges"]).drop_duplicates().copy()
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df
