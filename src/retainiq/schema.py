"""Canonical input schema and validation for RetainIQ scoring and batch uploads."""
import numpy as np
import pandas as pd

REQUIRED_FEATURES = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)

NUMERIC_FEATURES = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")

NUMERIC_RANGES = {
    "SeniorCitizen": (0.0, 1.0),
    "tenure": (0.0, 120.0),
    "MonthlyCharges": (0.0, 500.0),
    "TotalCharges": (0.0, 50000.0),
}

ALLOWED_CATEGORIES = {
    "gender": ("Female", "Male"),
    "Partner": ("No", "Yes"),
    "Dependents": ("No", "Yes"),
    "PhoneService": ("No", "Yes"),
    "MultipleLines": ("No", "No phone service", "Yes"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": ("No", "No internet service", "Yes"),
    "OnlineBackup": ("No", "No internet service", "Yes"),
    "DeviceProtection": ("No", "No internet service", "Yes"),
    "TechSupport": ("No", "No internet service", "Yes"),
    "StreamingTV": ("No", "No internet service", "Yes"),
    "StreamingMovies": ("No", "No internet service", "Yes"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": ("No", "Yes"),
    "PaymentMethod": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}

ALLOWED_CHURN_LABELS = ("No", "Yes")


def _format_rows(positions: list[int], limit: int = 10) -> str:
    """Format 1-based data row numbers concisely for readable error messages."""
    one_based = [p + 1 for p in positions]
    shown = ", ".join(str(r) for r in one_based[:limit])
    if len(one_based) > limit:
        shown += f", ... (+{len(one_based) - limit} more)"
    return f"[{shown}] (1 = first data row)"


def _is_blank_series(series: pd.Series) -> pd.Series:
    return series.isna() | series.astype(str).str.strip().eq("")


def validate_input(
    df: pd.DataFrame,
    drop_blank_total_charges: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate raw customer rows against the canonical 19-feature schema.

    - Raises ValueError for missing columns, blank/non-numeric values, out-of-range
      numbers, unexpected categories, or invalid Churn labels (must be Yes/No if present).
    - If drop_blank_total_charges is True, rows with blank/NaN TotalCharges are dropped
      with a warning instead of raising.
    - tenure == 0 is allowed and emits a warning because the training split excludes
      tenure-0 customers.
    Returns (validated_19_feature_df, warnings).
    """
    if len(df) == 0:
        raise ValueError("Input dataset contains 0 rows.")

    missing_cols = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required column(s): {', '.join(missing_cols)}")

    warnings: list[str] = []
    work = df.copy()

    # Validate optional Churn column if present (never passed to model).
    if "Churn" in work.columns:
        churn_raw = work["Churn"]
        invalid_churn = churn_raw.isna() | ~churn_raw.astype(str).isin(ALLOWED_CHURN_LABELS)
        if invalid_churn.any():
            bad_pos = np.where(invalid_churn.to_numpy())[0].tolist()
            bad_vals = sorted(set(churn_raw[invalid_churn].astype(str).tolist()))
            raise ValueError(
                f"Invalid values in 'Churn' (must be 'Yes' or 'No'): {bad_vals} "
                f"at row(s) {_format_rows(bad_pos)}."
            )

    # Handle blank TotalCharges before strict numeric coercion.
    tc_blank = _is_blank_series(work["TotalCharges"])
    if tc_blank.any():
        blank_pos = np.where(tc_blank.to_numpy())[0].tolist()
        if drop_blank_total_charges:
            n_dropped = int(tc_blank.sum())
            work = work.loc[~tc_blank].copy()
            warnings.append(
                f"Excluded {n_dropped} row(s) with blank TotalCharges "
                f"(row(s) {_format_rows(blank_pos)})."
            )
            if len(work) == 0:
                raise ValueError("All rows were excluded due to blank TotalCharges.")
        else:
            raise ValueError(
                f"Blank or missing values in 'TotalCharges' at row(s) {_format_rows(blank_pos)}."
            )

    # Validate all numeric columns (blanks, non-numeric text, range checks).
    for col in NUMERIC_FEATURES:
        raw = work[col]
        blank_mask = _is_blank_series(raw)
        if blank_mask.any():
            bad_pos = np.where(blank_mask.to_numpy())[0].tolist()
            raise ValueError(
                f"Blank or missing values in numeric column '{col}' at row(s) {_format_rows(bad_pos)}."
            )

        numeric_vals = pd.to_numeric(raw, errors="coerce")
        non_num = numeric_vals.isna() | ~np.isfinite(numeric_vals.to_numpy(dtype=float))
        if non_num.any():
            bad_pos = np.where(non_num.to_numpy())[0].tolist()
            raise ValueError(
                f"Non-numeric value(s) in '{col}' at row(s) {_format_rows(bad_pos)}."
            )

        lo, hi = NUMERIC_RANGES[col]
        out_of_range = (numeric_vals < lo) | (numeric_vals > hi)
        if out_of_range.any():
            bad_pos = np.where(out_of_range.to_numpy())[0].tolist()
            raise ValueError(
                f"Out-of-range value(s) in '{col}' (allowed [{lo}, {hi}]) "
                f"at row(s) {_format_rows(bad_pos)}."
            )

        if col == "SeniorCitizen":
            not_binary = ~numeric_vals.isin([0, 1])
            if not_binary.any():
                bad_pos = np.where(not_binary.to_numpy())[0].tolist()
                raise ValueError(
                    f"'SeniorCitizen' must be 0 or 1; invalid value(s) at row(s) {_format_rows(bad_pos)}."
                )
            work[col] = numeric_vals.astype(int)
        elif col == "tenure":
            not_int = (numeric_vals % 1) != 0
            if not_int.any():
                bad_pos = np.where(not_int.to_numpy())[0].tolist()
                raise ValueError(
                    f"'tenure' must be a whole number of months; invalid value(s) at row(s) {_format_rows(bad_pos)}."
                )
            work[col] = numeric_vals.astype(int)
        else:
            work[col] = numeric_vals.astype(float)

    # Validate categorical columns against allowed categories.
    for col, allowed in ALLOWED_CATEGORIES.items():
        raw = work[col]
        missing_val = raw.isna()
        str_vals = raw.astype(str)
        bad = missing_val | ~str_vals.isin(allowed)
        if bad.any():
            bad_pos = np.where(bad.to_numpy())[0].tolist()
            bad_vals = sorted(set(str_vals[bad].tolist()))
            raise ValueError(
                f"Unexpected category value(s) in '{col}': {bad_vals} "
                f"(allowed: {list(allowed)}) at row(s) {_format_rows(bad_pos)}."
            )
        work[col] = str_vals

    # Warn (do not reject) on tenure == 0 rows.
    zero_tenure = work["tenure"] == 0
    if zero_tenure.any():
        n_zero = int(zero_tenure.sum())
        warnings.append(
            f"{n_zero} row(s) have tenure == 0. The training set contains no tenure-0 customers "
            "(blank TotalCharges rows were excluded during cleaning), so predictions for these rows extrapolate."
        )

    return work[list(REQUIRED_FEATURES)].copy(), warnings
