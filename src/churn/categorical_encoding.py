
"""Encode categorical customer features for machine learning."""

import pandas as pd

from sklearn.preprocessing import OneHotEncoder

from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset


CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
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
]


def create_categorical_encoder() -> OneHotEncoder:
    """Create an unfitted categorical encoder."""

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    return encoder


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\n========== CATEGORICAL FEATURES ==========")

    print("Number of categorical features:",
          len(CATEGORICAL_FEATURES))

    print("\nOriginal categorical feature shape:")

    print(X_train[CATEGORICAL_FEATURES].shape)

    encoder = create_categorical_encoder()

    encoded_train = encoder.fit_transform(
        X_train[CATEGORICAL_FEATURES]
    )

    encoded_feature_names = encoder.get_feature_names_out(
        CATEGORICAL_FEATURES
    )

    encoded_df = pd.DataFrame(
        encoded_train,
        columns=encoded_feature_names,
        index=X_train.index,
    )

    print("\n========== ENCODING RESULTS ==========")

    print("Encoded training shape:", encoded_df.shape)

    print("\nEncoded feature names:")

    print(encoded_feature_names.tolist())

    print("\nFirst five encoded records:")

    print(encoded_df.head())

    print("\n========== VALIDATION ==========")

    print(
        "Row count preserved:",
        len(encoded_df) == len(X_train),
    )

    print(
        "Row indices preserved:",
        encoded_df.index.equals(X_train.index),
    )

    print(
        "Missing encoded values:",
        encoded_df.isna().sum().sum(),
    )

    print(
        "All encoded values are binary:",
        encoded_df.isin([0, 1]).all().all(),
    )

    print("\nCategorical encoding completed successfully.")

