"""Row-wise RetainIQ feature transformations."""
import pandas as pd


def add_average_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Add average spend, using MonthlyCharges for customers with zero tenure."""
    required = {"TotalCharges", "tenure", "MonthlyCharges"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    tenure = result["tenure"]
    average = result["TotalCharges"].div(tenure.where(tenure.ne(0), 1))
    result["AverageMonthlySpend"] = average.where(tenure.ne(0), result["MonthlyCharges"])
    return result
