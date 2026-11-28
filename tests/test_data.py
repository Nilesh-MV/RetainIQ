"""Unit tests for data loading and splitting."""
import numpy as np

from retainiq.config import RANDOM_SEED, TEST_SIZE
from retainiq.data import load_and_clean, split_data


def test_split_data_reproducible_and_stratified():
    df = load_and_clean()
    X_train_1, X_test_1, y_train_1, y_test_1 = split_data(df)
    X_train_2, X_test_2, y_train_2, y_test_2 = split_data(df)

    # Reproducibility
    assert X_train_1.index.equals(X_train_2.index)
    assert X_test_1.index.equals(X_test_2.index)
    assert y_train_1.equals(y_train_2)
    assert y_test_1.equals(y_test_2)

    # Disjointness and completeness
    assert set(X_train_1.index).isdisjoint(set(X_test_1.index))
    assert len(X_train_1) + len(X_test_1) == len(df)
    assert np.isclose(len(X_test_1) / len(df), TEST_SIZE, atol=0.002)

    # Stratification
    full_rate = df["Churn"].mean()
    assert np.isclose(y_train_1.mean(), full_rate, atol=0.002)
    assert np.isclose(y_test_1.mean(), full_rate, atol=0.002)
    assert RANDOM_SEED == 42
