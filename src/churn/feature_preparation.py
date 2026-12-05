
"""Prepare input features and target labels for machine learning."""

import pandas as pd

from src.churn.config import ID_COLUMN, TARGET_COLUMN
from src.churn.data_loader import load_training_data


def separate_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate customer features from the churn target."""

    required_columns = [ID_COLUMN, TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    X = df.drop(
        columns=[ID_COLUMN, TARGET_COLUMN]
    )

    y = df[TARGET_COLUMN].map({
        "No": 0,
        "Yes": 1,
    })

    if y.isna().any():
        raise ValueError(
            "Target contains missing or unexpected values."
        )

    y = y.astype(int)

    return X, y


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    print("\n========== FEATURE INFORMATION ==========")

    print("Feature shape:", X.shape)
    print("Number of features:", X.shape[1])

    print("\nFeature names:")
    print(X.columns.tolist())

    print("\n========== TARGET INFORMATION ==========")

    print("Target shape:", y.shape)
    print("Target data type:", y.dtype)

    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    print("\n========== VALIDATION ==========")

    print("Customer ID excluded:", ID_COLUMN not in X.columns)
    print("Target excluded:", TARGET_COLUMN not in X.columns)
    print("Matching row counts:", len(X) == len(y))
    print("Missing target values:", y.isna().sum())

    print("\nFeature preparation completed successfully.")
