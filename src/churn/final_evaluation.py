
"""Train and evaluate the selected customer churn model."""

import json
import hashlib

from time import perf_counter

import numpy as np

from sklearn.metrics import confusion_matrix

from src.churn.config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_DATA_PATH,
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

from src.churn.evaluation import (
    calculate_metrics,
    display_evaluation,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FINAL_RESULTS_PATH = (
    METRICS_DIR / "final_evaluation.json"
)


def calculate_file_hash(file_path) -> str:
    """Calculate a SHA-256 fingerprint of the dataset."""

    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            hasher.update(chunk)

    return hasher.hexdigest()


def validate_selection(selection: dict) -> None:
    """Verify that the selected configuration is unchanged."""

    if selection["model_name"] != "Random Forest Tuned":

        raise ValueError(
            "Unexpected selected model."
        )

    if not np.isclose(
        selection["threshold"],
        0.33,
    ):

        raise ValueError(
            "Selected threshold has changed."
        )

    if selection["random_state"] != RANDOM_STATE:

        raise ValueError(
            "Random state mismatch."
        )

    if not np.isclose(
        selection["test_size"],
        TEST_SIZE,
    ):

        raise ValueError(
            "Test size mismatch."
        )


def train_selected_model(
    selection: dict,
    X_train,
    y_train,
):
    """Fit the complete pipeline on training data only."""

    pipeline = create_selected_pipeline(
        selection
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


def generate_predictions(
    pipeline,
    X_test,
    threshold: float,
):
    """Generate probabilities and threshold-based labels."""

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold."
        )

    classes = pipeline.named_steps[
        "model"
    ].classes_

    if not np.array_equal(
        classes,
        np.array([0, 1]),
    ):

        raise ValueError(
            "Unexpected model class ordering."
        )

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    if not np.isfinite(
        probabilities
    ).all():

        raise ValueError(
            "Non-finite probabilities detected."
        )

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():

        raise ValueError(
            "Probabilities outside valid range."
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return predictions, probabilities


def save_final_results(
    results: dict,
) -> None:
    """Save aggregate held-out evaluation results."""

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        FINAL_RESULTS_PATH,
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            allow_nan=False,
        )

    print(
        "\nSaved:",
        FINAL_RESULTS_PATH,
    )


if __name__ == "__main__":

    if FINAL_RESULTS_PATH.exists():

        raise FileExistsError(
            "Final evaluation report already exists. "
            "Inspect the existing report before "
            "performing another evaluation."
        )

    selection = load_model_selection()

    validate_selection(selection)

    dataset_hash = calculate_file_hash(
        TRAIN_DATA_PATH
    )

    training_data = load_training_data()

    X, y = separate_features_target(
        training_data
    )

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    if len(X_train) != selection[
        "training_observations"
    ]:

        raise ValueError(
            "Training partition size mismatch."
        )

    if len(X_test) != 1009:

        raise ValueError(
            "Unexpected test partition size."
        )

    if len(
        X_train.index.intersection(
            X_test.index
        )
    ) != 0:

        raise ValueError(
            "Training and test indices overlap."
        )

    print("\n========== FINAL CONFIGURATION ==========")

    print(
        "Selected model:",
        selection["model_name"],
    )

    print(
        "Threshold:",
        selection["threshold"],
    )

    print(
        "Training shape:",
        X_train.shape,
    )

    print(
        "Test shape:",
        X_test.shape,
    )

    print(
        "Random state:",
        RANDOM_STATE,
    )

    print("\n========== TRAINING MODEL ==========")

    pipeline, training_time = (
        train_selected_model(
            selection,
            X_train,
            y_train,
        )
    )

    print("Model training completed.")

    print(
        f"Training time: {training_time:.4f} seconds"
    )

    print("\n========== HELD-OUT PREDICTIONS ==========")

    start_time = perf_counter()

    predictions, probabilities = (
        generate_predictions(
            pipeline,
            X_test,
            selection["threshold"],
        )
    )

    prediction_time = (
        perf_counter() - start_time
    )

    if len(predictions) != len(y_test):

        raise ValueError(
            "Prediction count mismatch."
        )

    print(
        "Predictions generated:",
        len(predictions),
    )

    print(
        "Predicted churn:",
        int((predictions == 1).sum()),
    )

    print(
        "Predicted no churn:",
        int((predictions == 0).sum()),
    )

    print("\n========== FINAL TEST EVALUATION ==========")

    display_evaluation(
        y_test,
        predictions,
        probabilities,
    )

    metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    if not np.isfinite(
        list(metrics.values())
    ).all():

        raise ValueError(
            "Non-finite evaluation metrics."
        )

    if tn + fp + fn + tp != len(y_test):

        raise ValueError(
            "Confusion matrix count mismatch."
        )

    results = {

        "model_name": selection["model_name"],

        "threshold": selection["threshold"],

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE,

        "dataset_sha256": dataset_hash,

        "training_observations": len(X_train),

        "test_observations": len(X_test),

        "model_parameters":
            selection["model_parameters"],

        "development_metrics":
            selection["development_metrics"],

        "test_metrics": {

            name: float(value)

            for name, value in metrics.items()
        },

        "test_confusion_matrix": {

            "true_negatives": int(tn),

            "false_positives": int(fp),

            "false_negatives": int(fn),

            "true_positives": int(tp),
        },

        "training_time_seconds":
            float(training_time),

        "prediction_time_seconds":
            float(prediction_time),

        "held_out_evaluation_completed": True,

        "probability_calibration_completed": False,

        "limitations": [

            "Exploratory analysis previously included "
            "the complete labelled dataset.",

            "Model and threshold selection used "
            "the training partition.",

            "Predicted probabilities have not "
            "been calibrated.",
        ],
    }

    save_final_results(results)

    print("\n========== FINAL VALIDATION ==========")

    print(
        "Training observations:",
        len(X_train),
    )

    print(
        "Test observations:",
        len(X_test),
    )

    print(
        "Prediction count correct:",
        len(predictions) == len(y_test),
    )

    print(
        "Probabilities finite:",
        np.isfinite(probabilities).all(),
    )

    print(
        "Confusion matrix totals correct:",
        tn + fp + fn + tp == len(y_test),
    )

    print(
        "Final report exists:",
        FINAL_RESULTS_PATH.is_file(),
    )

    print(
        "Held-out evaluation completed: True"
    )

    print(
        "Model artifact exported: False"
    )

    print(
        "\nFinal held-out evaluation completed successfully."
    )

