
"""Handle missing and invalid customer charge values."""

import pandas as pd

from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset


def clean_total_charges(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Apply conditional missing-value treatment."""

    df = df.copy()

    required_columns = ["tenure", "TotalCharges"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce",
    )

    zero_tenure_mask = (
        (df["tenure"] == 0)
        & (df["TotalCharges"].isna())
    )

    df.loc[
        zero_tenure_mask,
        "TotalCharges"
    ] = 0.0

    return df


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\n========== BEFORE CLEANING ==========")

    print(
        "Missing training TotalCharges:",
        X_train["TotalCharges"].isna().sum(),
    )

    X_train_clean = clean_total_charges(X_train)

    print("\n========== AFTER CLEANING ==========")

    print(
        "Missing training TotalCharges:",
        X_train_clean["TotalCharges"].isna().sum(),
    )

    print("\n========== VALIDATION ==========")

    print(
        "Original training shape:",
        X_train.shape,
    )

    print(
        "Cleaned training shape:",
        X_train_clean.shape,
    )

    print(
        "Row indices preserved:",
        X_train.index.equals(X_train_clean.index),
    )

    print(
        "Feature columns preserved:",
        X_train.columns.equals(X_train_clean.columns),
    )

    print(
        "Original missing values preserved:",
        X_train["TotalCharges"].isna().sum(),
    )

    print(
        "TotalCharges data type:",
        X_train_clean["TotalCharges"].dtype,
    )

    print("\nMissing-value treatment completed successfully.")
