
"""Test the robustness of the churn preprocessing pipeline."""

import numpy as np
import pandas as pd

from sklearn.base import clone

from src.churn.data_loader import (
    load_training_data,
)

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import (
    split_dataset,
)

from src.churn.missing_values import (
    clean_total_charges,
)

from src.churn.preprocessing_pipeline import (
    create_preprocessing_pipeline,
)


def create_test_cases(
    X_train: pd.DataFrame,
) -> dict:
    """Create simulated customer input conditions."""

    normal = X_train.head(5).copy(deep=True)

    missing_numerical = normal.copy(deep=True)

    missing_numerical.loc[
        missing_numerical.index[0],
        "MonthlyCharges",
    ] = np.nan

    missing_categorical = normal.copy(deep=True)

    missing_categorical["Contract"] = (
        missing_categorical["Contract"]
        .astype(object)
    )

    missing_categorical.loc[
        missing_categorical.index[0],
        "Contract",
    ] = np.nan

    unseen_category = normal.copy(deep=True)

    unseen_category["Contract"] = (
        unseen_category["Contract"]
        .astype(object)
    )

    unseen_category.loc[
        unseen_category.index[0],
        "Contract",
    ] = "Unknown Contract"

    invalid_charges = normal.copy(deep=True)

    invalid_charges["TotalCharges"] = (
        invalid_charges["TotalCharges"]
        .astype(object)
    )

    invalid_charges.loc[
        invalid_charges.index[0],
        "tenure",
    ] = 12

    invalid_charges.loc[
        invalid_charges.index[0],
        "TotalCharges",
    ] = "invalid"

    zero_tenure = normal.copy(deep=True)

    zero_tenure.loc[
        zero_tenure.index[0],
        "tenure",
    ] = 0

    zero_tenure.loc[
        zero_tenure.index[0],
        "TotalCharges",
    ] = np.nan

    return {
        "Normal records": normal,

        "Missing numerical value":
            missing_numerical,

        "Missing categorical value":
            missing_categorical,

        "Unseen category":
            unseen_category,

        "Invalid total charges":
            invalid_charges,

        "Zero tenure with missing charges":
            zero_tenure,
    }


def validate_transformed_output(
    transformed,
    expected_rows: int,
    expected_features: int,
) -> None:
    """Validate transformed feature dimensions and values."""

    assert transformed.shape == (
        expected_rows,
        expected_features,
    ), "Unexpected transformed shape."

    assert np.isfinite(
        transformed
    ).all(), "Non-finite values detected."

    assert not np.isnan(
        transformed
    ).any(), "Missing values detected."


def run_robustness_tests(
    pipeline,
    test_cases: dict,
    expected_features: int,
) -> pd.DataFrame:
    """Run all simulated input tests."""

    results = []

    for test_name, test_data in test_cases.items():

        print("\nTesting:", test_name)

        original_data = test_data.copy(deep=True)

        try:

            transformed = pipeline.transform(
                test_data
            )

            validate_transformed_output(
                transformed,
                len(test_data),
                expected_features,
            )

            pd.testing.assert_frame_equal(
                test_data,
                original_data,
            )

            results.append(
                {
                    "test": test_name,
                    "status": "PASSED",
                    "rows": transformed.shape[0],
                    "features": transformed.shape[1],
                    "error": "",
                }
            )

            print("Status: PASSED")

            print(
                "Output shape:",
                transformed.shape,
            )

        except Exception as error:

            results.append(
                {
                    "test": test_name,
                    "status": "FAILED",
                    "rows": len(test_data),
                    "features": None,
                    "error": str(error),
                }
            )

            print("Status: FAILED")

            print("Error:", error)

    return pd.DataFrame(results)


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(
        training_data
    )

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    original_training_data = (
        X_train.copy(deep=True)
    )

    pipeline = create_preprocessing_pipeline()

    pipeline.fit(X_train)

    feature_names_before = (
        pipeline.get_feature_names_out().copy()
    )

    expected_features = len(
        feature_names_before
    )

    transformer = pipeline.named_steps[
        "preprocessing"
    ]

    numerical_pipeline = (
        transformer.named_transformers_[
            "numerical"
        ]
    )

    scaler = numerical_pipeline.named_steps[
        "scaler"
    ]

    means_before = scaler.mean_.copy()

    scales_before = scaler.scale_.copy()

    imputer = numerical_pipeline.named_steps[
        "imputer"
    ]

    medians_before = (
        imputer.statistics_.copy()
    )

    categorical_pipeline = (
        transformer.named_transformers_[
            "categorical"
        ]
    )

    encoder = categorical_pipeline.named_steps[
        "encoder"
    ]

    categories_before = [
        values.copy()
        for values in encoder.categories_
    ]

    print("\n========== TEST CONFIGURATION ==========")

    print("Training records:", len(X_train))

    print(
        "Expected output features:",
        expected_features,
    )

    test_cases = create_test_cases(
        X_train
    )

    results = run_robustness_tests(
        pipeline,
        test_cases,
        expected_features,
    )

    print("\n========== TEST RESULTS ==========")

    print(
        results.to_string(index=False)
    )

    print("\n========== ADDITIONAL VALIDATION ==========")

    zero_tenure_data = test_cases[
        "Zero tenure with missing charges"
    ]

    cleaned = clean_total_charges(
        zero_tenure_data
    )

    zero_charge_correct = bool(
        cleaned["TotalCharges"].iloc[0] == 0
    )

    pd.testing.assert_frame_equal(
        X_train,
        original_training_data,
    )

    feature_names_unchanged = np.array_equal(
        feature_names_before,
        pipeline.get_feature_names_out(),
    )

    scaler_unchanged = (
        np.array_equal(
            means_before,
            scaler.mean_,
        )
        and np.array_equal(
            scales_before,
            scaler.scale_,
        )
    )

    medians_unchanged = np.array_equal(
        medians_before,
        imputer.statistics_,
    )

    categories_unchanged = (
        len(categories_before)
        == len(encoder.categories_)
        and all(
            np.array_equal(before, after)
            for before, after in zip(
                categories_before,
                encoder.categories_,
            )
        )
    )

    cloned_pipeline = clone(pipeline)

    clone_successful = (
        cloned_pipeline is not pipeline
    )

    print(
        "Zero tenure charges corrected:",
        zero_charge_correct,
    )

    print("Original training data unchanged: True")

    print(
        "Feature names unchanged:",
        feature_names_unchanged,
    )

    print(
        "Scaler parameters unchanged:",
        scaler_unchanged,
    )

    print(
        "Imputation medians unchanged:",
        medians_unchanged,
    )

    print(
        "Encoder categories unchanged:",
        categories_unchanged,
    )

    print(
        "Pipeline clone successful:",
        clone_successful,
    )

    passed = int(
        (results["status"] == "PASSED").sum()
    )

    failed = int(
        (results["status"] == "FAILED").sum()
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Total tests:", len(results))

    print("Passed:", passed)

    print("Failed:", failed)

    print("Held-out test set used: False")

    if failed > 0 or not all([
        zero_charge_correct,
        feature_names_unchanged,
        scaler_unchanged,
        medians_unchanged,
        categories_unchanged,
        clone_successful,
    ]):

        raise RuntimeError(
            "Pipeline robustness validation failed."
        )

    print(
        "\nPipeline robustness testing completed successfully."
    )
