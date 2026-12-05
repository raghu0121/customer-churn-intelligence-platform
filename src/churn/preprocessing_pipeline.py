
"""Build the unified customer churn preprocessing pipeline."""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset
from src.churn.missing_values import clean_total_charges
from src.churn.preprocessing import create_preprocessor


def create_preprocessing_pipeline() -> Pipeline:
    """Create a complete unfitted preprocessing pipeline."""

    cleaning_transformer = FunctionTransformer(
        func=clean_total_charges,
        validate=False,
        feature_names_out="one-to-one",
    )

    preprocessing_pipeline = Pipeline(
        steps=[
            (
                "cleaning",
                cleaning_transformer,
            ),
            (
                "preprocessing",
                create_preprocessor(),
            ),
        ]
    )

    return preprocessing_pipeline


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    original_train = X_train.copy(deep=True)

    pipeline = create_preprocessing_pipeline()

    print("\n========== PIPELINE STRUCTURE ==========")

    for step_name, transformer in pipeline.steps:
        print(
            step_name,
            "->",
            type(transformer).__name__,
        )

    print("\n========== TRAINING TRANSFORMATION ==========")

    transformed_train = pipeline.fit_transform(X_train)

    feature_names = pipeline.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_train,
        columns=feature_names,
        index=X_train.index,
    )

    print("Original training shape:", X_train.shape)

    print("Transformed training shape:", transformed_df.shape)

    print("Total output features:", len(feature_names))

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
        "Original training data unchanged:",
        X_train.equals(original_train),
    )

    print(
        "Missing transformed values:",
        transformed_df.isna().sum().sum(),
    )

    print(
        "All transformed values finite:",
        np.isfinite(transformed_df.to_numpy()).all(),
    )

    print(
        "Feature names unique:",
        transformed_df.columns.is_unique,
    )

    print(
        "Feature count matches output:",
        len(feature_names) == transformed_df.shape[1],
    )

    print("\nUnified preprocessing pipeline completed successfully.")
