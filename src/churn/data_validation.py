
"""Perform basic data quality checks on the churn dataset."""

import pandas as pd

from src.churn.config import ID_COLUMN, TARGET_COLUMN
from src.churn.data_loader import load_training_data


def validate_training_data(df: pd.DataFrame) -> None:
    """Display basic data quality statistics."""

    print("\n========== MISSING VALUES ==========")

    print(df.isna().sum())

    print("\n========== DUPLICATE RECORDS ==========")

    print("Duplicate rows:", df.duplicated().sum())

    print(
        "Duplicate customer IDs:",
        df[ID_COLUMN].duplicated().sum(),
    )

    print("\n========== UNIQUE CUSTOMERS ==========")

    print(df[ID_COLUMN].nunique())

    print("\n========== CHURN DISTRIBUTION ==========")

    print(df[TARGET_COLUMN].value_counts())

    print("\n========== CHURN PERCENTAGES ==========")

    percentages = (
        df[TARGET_COLUMN].value_counts(normalize=True) * 100
    )

    print(percentages.round(2))


if __name__ == "__main__":

    training_data = load_training_data()

    validate_training_data(training_data)
