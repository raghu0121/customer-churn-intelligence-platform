
"""Reusable dataset loading functions for the churn platform."""

import pandas as pd

from src.churn.config import (
    TRAIN_DATA_PATH,
    PREDICTION_DATA_PATH,
)


def load_training_data() -> pd.DataFrame:
    """Load and return the labelled training dataset."""

    if not TRAIN_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_DATA_PATH}"
        )

    df = pd.read_csv(TRAIN_DATA_PATH)

    return df


def load_prediction_data() -> pd.DataFrame:
    """Load and return the unlabelled prediction dataset."""

    if not PREDICTION_DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Prediction dataset not found: {PREDICTION_DATA_PATH}"
        )

    df = pd.read_excel(
        PREDICTION_DATA_PATH,
        sheet_name="Sheet1",
        engine="openpyxl",
    )

    return df


if __name__ == "__main__":

    training_data = load_training_data()

    prediction_data = load_prediction_data()

    print("Training dataset shape:", training_data.shape)

    print("Prediction dataset shape:", prediction_data.shape)
