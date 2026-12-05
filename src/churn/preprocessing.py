
"""Build a reusable column-based preprocessing transformer."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset
from src.churn.missing_values import clean_total_charges

from src.churn.categorical_encoding import (
    CATEGORICAL_FEATURES,
    create_categorical_encoder,
)

from src.churn.numerical_scaling import (
    NUMERICAL_FEATURES,
    create_numerical_scaler,
)


def create_preprocessor() -> ColumnTransformer:
    """Create an unfitted preprocessing transformer."""

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                create_numerical_scaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                create_categorical_encoder(),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    X_train_clean = clean_total_charges(X_train)

    print("\n========== ORIGINAL TRAINING DATA ==========")

    print("Training shape:", X_train_clean.shape)

    print("Numerical features:", len(NUMERICAL_FEATURES))

    print("Categorical features:", len(CATEGORICAL_FEATURES))

    preprocessor = create_preprocessor()

    transformed_train = preprocessor.fit_transform(
        X_train_clean
    )

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_train,
        columns=feature_names,
        index=X_train.index,
    )

    print("\n========== PREPROCESSING RESULTS ==========")

    print("Transformed shape:", transformed_df.shape)

    print("Total transformed features:", len(feature_names))

    print("\nTransformed feature names:")

    for name in feature_names:
        print(name)

    print("\nFirst five transformed records:")

    print(transformed_df.head().round(4))

    print("\n========== VALIDATION ==========")

    print(
        "Row count preserved:",
        len(transformed_df) == len(X_train),
    )

    print(
        "Row indices preserved:",
        transformed_df.index.equals(X_train.index),
    )

    print(
        "Missing transformed values:",
        transformed_df.isna().sum().sum(),
    )

    print(
        "All values finite:",
        np.isfinite(transformed_df.to_numpy()).all(),
    )

    print(
        "Feature names unique:",
        transformed_df.columns.is_unique,
    )

    print(
        "All output features numerical:",
        all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in transformed_df.dtypes
        ),
    )

    print("\nColumnTransformer completed successfully.")
