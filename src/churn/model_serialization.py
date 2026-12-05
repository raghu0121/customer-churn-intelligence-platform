
"""Serialize the unified trained churn prediction pipeline."""

import joblib

from src.churn.config import (
    ARTIFACTS_DIR,
    MODEL_PATH,
)

from src.churn.model_selection import (
    load_model_selection,
)

from src.churn.final_evaluation import (
    calculate_file_hash,
)

from src.churn.model_export import (
    load_evaluation_results,
    verify_export_configuration,
    prepare_training_partition,
    refit_selected_pipeline,
    verify_fitted_pipeline,
)


def save_trained_pipeline(pipeline):
    """Save the complete fitted pipeline to disk."""

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if MODEL_PATH.exists():

        raise FileExistsError(
            f"Model artifact already exists: "
            f"{MODEL_PATH}. "
            "Automatic overwriting is disabled."
        )

    temporary_path = MODEL_PATH.with_suffix(
        ".joblib.tmp"
    )

    if temporary_path.exists():

        raise FileExistsError(
            f"Temporary artifact already exists: "
            f"{temporary_path}"
        )

    try:

        joblib.dump(
            pipeline,
            temporary_path,
            compress=3,
        )

        if temporary_path.stat().st_size == 0:

            raise ValueError(
                "Serialized artifact is empty."
            )

        temporary_path.rename(
            MODEL_PATH
        )

    finally:

        if temporary_path.exists():

            temporary_path.unlink()

    return MODEL_PATH


def display_artifact_information(
    artifact_path,
) -> None:
    """Display information about the saved artifact."""

    if not artifact_path.is_file():

        raise FileNotFoundError(
            "Model artifact was not created."
        )

    size_bytes = (
        artifact_path.stat().st_size
    )

    size_mb = (
        size_bytes / (1024 ** 2)
    )

    artifact_hash = calculate_file_hash(
        artifact_path
    )

    print(
        "\n========== ARTIFACT INFORMATION =========="
    )

    print(
        "Artifact path:",
        artifact_path,
    )

    print(
        "Artifact filename:",
        artifact_path.name,
    )

    print(
        "Artifact size:",
        size_bytes,
        "bytes",
    )

    print(
        f"Artifact size: {size_mb:.4f} MiB"
    )

    print(
        "Artifact SHA-256:",
        artifact_hash,
    )

    print(
        "Artifact exists:",
        artifact_path.is_file(),
    )

    print(
        "Artifact non-empty:",
        size_bytes > 0,
    )


if __name__ == "__main__":

    if MODEL_PATH.exists():

        raise FileExistsError(
            "Model artifact already exists. "
            "Refusing to overwrite it."
        )

    print(
        "\n========== CONFIGURATION VERIFICATION =========="
    )

    selection = load_model_selection()

    results = load_evaluation_results()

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
        "\n========== SERIALIZATION =========="
    )

    artifact_path = save_trained_pipeline(
        pipeline
    )

    display_artifact_information(
        artifact_path
    )

    print(
        "\n========== FINAL STATUS =========="
    )

    print("Controlled refit completed: True")

    print("Unified pipeline saved: True")

    print("Model parameters changed: False")

    print("Test data used for fitting: False")

    print("Held-out evaluation repeated: False")

    print("Artifact reload verified: False")

    print("Metadata generated: False")

    print(
        "\nModel serialization completed successfully."
    )

