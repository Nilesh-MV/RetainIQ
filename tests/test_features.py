"""Unit tests for row-wise feature transformations."""
import pandas as pd
import pytest

from retainiq.features import (
    add_addon_count,
    add_average_monthly_spend,
    add_contract_payment_interaction,
    add_internet_without_security_support,
    add_tenure_band,
    apply_features,
    make_feature_transformer,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tenure": 0,
                "MonthlyCharges": 55.0,
                "TotalCharges": 0.0,
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaymentMethod": "Electronic check",
            },
            {
                "tenure": 24,
                "MonthlyCharges": 80.0,
                "TotalCharges": 1920.0,
                "InternetService": "Fiber optic",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "Yes",
                "TechSupport": "Yes",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "One year",
                "PaymentMethod": "Credit card (automatic)",
            },
            {
                "tenure": 60,
                "MonthlyCharges": 20.0,
                "TotalCharges": 1200.0,
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaymentMethod": "Bank transfer (automatic)",
            },
        ]
    )


def test_add_average_monthly_spend_zero_tenure():
    out = add_average_monthly_spend(_sample_df())
    assert out["AverageMonthlySpend"].tolist() == pytest.approx([55.0, 80.0, 20.0])


def test_add_tenure_band():
    out = add_tenure_band(_sample_df())
    assert out["TenureBand"].tolist() == ["0-12", "13-24", "49+"]

    df_mid = pd.DataFrame({"tenure": [12, 13, 36, 48, 49]})
    assert add_tenure_band(df_mid)["TenureBand"].tolist() == [
        "0-12",
        "13-24",
        "25-48",
        "25-48",
        "49+",
    ]


def test_add_addon_count():
    out = add_addon_count(_sample_df())
    assert out["AddonServiceCount"].tolist() == [2, 6, 0]


def test_add_internet_without_security_support():
    out = add_internet_without_security_support(_sample_df())
    assert out["InternetWithoutSecuritySupport"].tolist() == [1, 0, 0]


def test_add_contract_payment_interaction():
    out = add_contract_payment_interaction(_sample_df())
    assert out["Contract_PaymentMethod"].tolist() == [
        "Month-to-month__Electronic check",
        "One year__Credit card (automatic)",
        "Two year__Bank transfer (automatic)",
    ]


def test_feature_transformer_roundtrip():
    df = _sample_df()
    ft = make_feature_transformer(
        ("tenure_band", "addon_count", "average_monthly_spend")
    )
    transformed = ft.transform(df)
    assert "TenureBand" in transformed.columns
    assert "AddonServiceCount" in transformed.columns
    assert "AverageMonthlySpend" in transformed.columns
    assert apply_features(df, ()).equals(df)
