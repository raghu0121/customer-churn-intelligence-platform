
"""Reconstruct and export the selected churn prediction pipeline."""

import json

from time import perf_counter

import numpy as np

from src.churn.config import (
    PROJECT_ROOT,
    TRAIN_DATA_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)

from src.churn.data_loader import (
    load_training_data,
)

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import (
    split_dataset,
)

from src.churn.model_selection import (
    load_model_selection,
    create_selected_pipeline,
)

from src.churn.final_evaluation import (
    calculate_file_hash,
)


FINAL_RESULTS_PATH = (
    PROJECT_ROOT
    / "reports"
    / "metrics"
    / "final_evaluation.json"
)


def load_evaluation_results() -> dict:
    """Load the previously saved final evaluation."""

    if not FINAL_RESULTS_PATH.is_file():

        raise FileNotFoundError(
            f"Evaluation report not found: "
            f"{FINAL_RESULTS_PATH}"
        )

    with FINAL_RESULTS_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        results = json.load(file)

    if not results.get(
        "held_out_evaluation_completed",
        False,
    ):

        raise ValueError(
            "Final evaluation has not been completed."
        )

    return results


def verify_export_configuration(
    selection: dict,
    results: dict,
) -> None:
    """Verify dataset and frozen model configuration."""

    configuration_keys = [

        "model_name",

        "threshold",

        "random_state",

        "test_size",

        "training_observations",

        "model_parameters",
    ]

    for key in configuration_keys:

        if selection[key] != results[key]:

            raise ValueError(
                f"Configuration mismatch: {key}"
            )

    if selection["random_state"] != RANDOM_STATE:

        raise ValueError(
            "Random state mismatch."
        )

    if selection["test_size"] != TEST_SIZE:

        raise ValueError(
            "Test size mismatch."
        )

    threshold = selection["threshold"]

    if not 0 < threshold < 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    current_hash = calculate_file_hash(
        TRAIN_DATA_PATH
    )

    expected_hash = results["dataset_sha256"]

    if current_hash != expected_hash:

        raise ValueError(
            "Dataset fingerprint mismatch."
        )

    print("Configuration verified: True")

    print("Dataset fingerprint verified: True")


def prepare_training_partition(
    results: dict,
):
    """Reconstruct the original training partition."""

    df = load_training_data()

    X, y = separate_features_target(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    if len(X_train) != results[
        "training_observations"
    ]:

        raise ValueError(
            "Training observation count mismatch."
        )

    if len(X_test) != results[
        "test_observations"
    ]:

        raise ValueError(
            "Test observation count mismatch."
        )

    overlapping_indices = (
        X_train.index.intersection(
            X_test.index
        )
    )

    if len(overlapping_indices) != 0:

        raise ValueError(
            "Training and test indices overlap."
        )

    if not X_train.index.equals(
        y_train.index
    ):

        raise ValueError(
            "Training features and labels are misaligned."
        )

    print(
        "Training observations:",
        len(X_train),
    )

    print(
        "Reserved test observations:",
        len(X_test),
    )

    print(
        "Input features:",
        X_train.shape[1],
    )

    print("Overlapping indices: 0")

    return X_train, y_train


def refit_selected_pipeline(
    selection: dict,
    X_train,
    y_train,
):
    """Fit the selected pipeline on training data only."""

    pipeline = create_selected_pipeline(
        selection
    )

    actual_parameters = (
        pipeline.named_steps["model"]
        .get_params(deep=False)
    )

    if actual_parameters != selection[
        "model_parameters"
    ]:

        raise ValueError(
            "Reconstructed model parameters do not match."
        )

    start_time = perf_counter()

    pipeline.fit(
        X_train,
        y_train,
    )

    training_time = (
        perf_counter() - start_time
    )

    return pipeline, training_time


def verify_fitted_pipeline(
    pipeline,
    X_train,
    threshold: float,
) -> None:
    """Verify fitted pipeline using training examples."""

    model = pipeline.named_steps["model"]

    preprocessing = (
        pipeline.named_steps["preprocessing"]
    )

    classes = model.classes_

    if not np.array_equal(
        classes,
        np.array([0, 1]),
    ):

        raise ValueError(
            "Unexpected model class ordering."
        )

    sample = X_train.head(10).copy()

    transformed_sample = (
        preprocessing.transform(sample)
    )

    if not np.isfinite(
        transformed_sample
    ).all():

        raise ValueError(
            "Invalid transformed feature values."
        )

    probabilities = (
        pipeline.predict_proba(sample)
    )

    if probabilities.shape != (
        len(sample),
        2,
    ):

        raise ValueError(
            "Unexpected probability shape."
        )

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            "Non-finite probability values."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Probabilities outside valid range."
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
    ):

        raise ValueError(
            "Class probabilities do not sum to one."
        )

    churn_probabilities = (
        probabilities[:, 1]
    )

    predictions = (
        churn_probabilities >= threshold
    ).astype(int)

    print(
        "Model classes:",
        classes,
    )

    print(
        "Number of fitted trees:",
        len(model.estimators_),
    )

    print(
        "Transformed features:",
        transformed_sample.shape[1],
    )

    print(
        "Verification sample size:",
        len(sample),
    )

    print(
        "Probability shape:",
        probabilities.shape,
    )

    print(
        "Threshold-based predictions:",
        predictions,
    )

    print("Probability validation: Passed")

    print("Fitted pipeline validation: Passed")


if __name__ == "__main__":

    print(
        "\n========== EXPORT CONFIGURATION =========="
    )

    selection = load_model_selection()

    results = load_evaluation_results()

    print(
        "Selected model:",
        selection["model_name"],
    )

    print(
        "Classification threshold:",
        selection["threshold"],
    )

    verify_export_configuration(
        selection,
        results,
    )

    print(
        "\n========== TRAINING PARTITION =========="
    )

    X_train, y_train = (
        prepare_training_partition(
            results
        )
    )

    print(
        "\n========== CONTROLLED REFIT =========="
    )

    pipeline, training_time = (
        refit_selected_pipeline(
            selection,
            X_train,
            y_train,
        )
    )

    print(
        f"Training time: "
        f"{training_time:.4f} seconds"
    )

    print(
        "\n========== PIPELINE VERIFICATION =========="
    )

    verify_fitted_pipeline(
        pipeline,
        X_train,
        selection["threshold"],
    )

    print(
        "\n========== FINAL STATUS =========="
    )

    print("Controlled refit completed: True")

    print("Model parameters changed: False")

    print("Test data used for fitting: False")

    print("Held-out evaluation repeated: False")

    print("Model artifact saved: False")

    print(
        "\nControlled model refit completed successfully."
    )
