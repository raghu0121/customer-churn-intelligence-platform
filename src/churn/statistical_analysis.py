
"""Perform statistical analysis of the customer churn dataset."""

import pandas as pd

from src.churn.config import TARGET_COLUMN
from src.churn.data_loader import load_training_data


def analyse_statistics(df: pd.DataFrame) -> None:
    """Display descriptive statistics and churn-based comparisons."""

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    print(df[numerical_columns].describe().round(2))

    print("\n========== MISSING TOTAL CHARGES ==========")

    missing_charges = df[df["TotalCharges"].isna()]

    print(
        missing_charges[
            ["tenure", "MonthlyCharges", "TotalCharges", "Churn"]
        ]
    )

    print("\n========== AVERAGE VALUES BY CHURN ==========")

    churn_summary = (
        df.groupby(TARGET_COLUMN)[numerical_columns]
        .mean()
        .round(2)
    )

    print(churn_summary)

    print("\n========== ZERO TENURE CUSTOMERS ==========")

    zero_tenure = df[df["tenure"] == 0]

    print("Number of customers:", len(zero_tenure))

    print(
        "Missing TotalCharges:",
        zero_tenure["TotalCharges"].isna().sum(),
    )


if __name__ == "__main__":

    training_data = load_training_data()

    analyse_statistics(training_data)
