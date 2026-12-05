
"""Scale numerical customer features for machine learning."""

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset
from src.churn.missing_values import clean_total_charges


NUMERICAL_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]


def create_numerical_scaler() -> StandardScaler:
    """Create an unfitted numerical scaler."""

    return StandardScaler()


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    X_train_clean = clean_total_charges(X_train)

    numerical_train = X_train_clean[NUMERICAL_FEATURES]

    print("\n========== ORIGINAL NUMERICAL FEATURES ==========")

    print(numerical_train.describe().round(4))

    scaler = create_numerical_scaler()

    scaled_train = scaler.fit_transform(numerical_train)

    scaled_df = pd.DataFrame(
        scaled_train,
        columns=NUMERICAL_FEATURES,
        index=X_train.index,
    )

    print("\n========== LEARNED SCALER PARAMETERS ==========")

    scaler_parameters = pd.DataFrame({
        "Feature": NUMERICAL_FEATURES,
        "Mean": scaler.mean_,
        "Variance": scaler.var_,
        "StandardDeviation": scaler.scale_,
    })

    print(scaler_parameters.round(4))

    print("\n========== SCALED NUMERICAL FEATURES ==========")

    print(scaled_df.describe().round(4))

    print("\nFirst five scaled records:")

    print(scaled_df.head().round(4))

    print("\n========== VALIDATION ==========")

    print("Original shape:", numerical_train.shape)

    print("Scaled shape:", scaled_df.shape)

    print(
        "Row indices preserved:",
        scaled_df.index.equals(X_train.index),
    )

    print(
        "Missing scaled values:",
        scaled_df.isna().sum().sum(),
    )

    print(
        "Means approximately zero:",
        np.allclose(scaled_df.mean(), 0),
    )

    print(
        "Population standard deviations approximately one:",
        np.allclose(scaled_df.std(ddof=0), 1),
    )

    print("\nNumerical scaling completed successfully.")
