
"""Select the final customer churn model configuration."""

import json

import numpy as np
import pandas as pd

from src.churn.config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
)

from src.churn.threshold_optimization import (
    create_candidate_models,
    select_best_thresholds,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

SELECTION_PATH = (
    METRICS_DIR / "selected_model.json"
)


def load_threshold_results() -> pd.DataFrame:
    """Load previously generated threshold experiments."""

    file_path = (
        METRICS_DIR / "threshold_results.csv"
    )

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing threshold report: {file_path}"
        )

    results = pd.read_csv(file_path)

    if results.empty:

        raise ValueError(
            "Threshold report is empty."
        )

    if results.isna().any().any():

        raise ValueError(
            "Threshold report contains missing values."
        )

    if results.duplicated(
        ["model", "threshold"]
    ).any():

        raise ValueError(
            "Duplicate model-threshold combinations."
        )

    return results


def select_final_candidate(
    results: pd.DataFrame,
) -> dict:
    """Select the leading development configuration."""

    best_thresholds = select_best_thresholds(
        results
    )

    ranked = best_thresholds.sort_values(
        ["f1", "precision", "threshold", "model"],
        ascending=[False, False, False, True],
    )

    best = ranked.iloc[0]

    model_name = str(best["model"])

    models = create_candidate_models()

    if model_name not in models:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    model = models[model_name]

    parameters = model.get_params()

    model_parameters = {
        key.replace("model__", "", 1): value
        for key, value in parameters.items()
        if key.startswith("model__")
    }

    selection = {

        "model_name": model_name,

        "threshold": float(
            best["threshold"]
        ),

        "selection_metric": "f1",

        "selection_method":
            "Five-fold pooled out-of-fold predictions",

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE,

        "training_observations": int(
            best["true_negatives"]
            + best["false_positives"]
            + best["false_negatives"]
            + best["true_positives"]
        ),

        "development_metrics": {

            metric: float(best[metric])

            for metric in [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            ]
        },

        "confusion_matrix": {

            metric: int(best[metric])

            for metric in [
                "true_negatives",
                "false_positives",
                "false_negatives",
                "true_positives",
            ]
        },

        "model_parameters": model_parameters,

        "held_out_evaluation_completed": False,

        "probability_calibration_completed": False,
    }

    return selection


def save_model_selection(
    selection: dict,
) -> None:
    """Save the selected configuration as JSON."""

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        SELECTION_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selection,
            file,
            indent=4,
            allow_nan=False,
        )

    print("Saved:", SELECTION_PATH)


def load_model_selection() -> dict:
    """Load the saved model configuration."""

    with open(
        SELECTION_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def create_selected_pipeline(
    selection: dict,
):
    """Reconstruct the selected unfitted pipeline."""

    models = create_candidate_models()

    model_name = selection["model_name"]

    if model_name not in models:

        raise ValueError(
            f"Unknown selected model: {model_name}"
        )

    pipeline = models[model_name]

    parameters = {

        f"model__{key}": value

        for key, value in
        selection["model_parameters"].items()
    }

    pipeline.set_params(**parameters)

    return pipeline


if __name__ == "__main__":

    results = load_threshold_results()

    selection = select_final_candidate(
        results
    )

    save_model_selection(selection)

    restored_selection = load_model_selection()

    pipeline = create_selected_pipeline(
        restored_selection
    )

    print("\n========== SELECTED MODEL ==========")

    print(
        "Model:",
        restored_selection["model_name"],
    )

    print(
        "Threshold:",
        restored_selection["threshold"],
    )

    print(
        "Selection metric:",
        restored_selection["selection_metric"],
    )

    print("\n========== DEVELOPMENT METRICS ==========")

    for metric, value in restored_selection[
        "development_metrics"
    ].items():

        print(
            f"{metric}: {value:.4f}"
        )

    print("\n========== MODEL PARAMETERS ==========")

    for parameter, value in restored_selection[
        "model_parameters"
    ].items():

        print(
            f"{parameter}: {value}"
        )

    print("\n========== CONFUSION MATRIX ==========")

    for metric, value in restored_selection[
        "confusion_matrix"
    ].items():

        print(
            f"{metric}: {value}"
        )

    print("\n========== VALIDATION ==========")

    print(
        "Selection file exists:",
        SELECTION_PATH.is_file(),
    )

    print(
        "JSON round-trip successful:",
        selection == restored_selection,
    )

    print(
        "Threshold valid:",
        0 <= restored_selection["threshold"] <= 1,
    )

    print(
        "Metrics finite:",
        np.isfinite(
            list(
                restored_selection[
                    "development_metrics"
                ].values()
            )
        ).all(),
    )

    print(
        "Pipeline reconstructed:",
        pipeline is not None,
    )

    print(
        "Model trained in this module:",
        False,
    )

    print(
        "Held-out evaluation completed:",
        restored_selection[
            "held_out_evaluation_completed"
        ],
    )

    print(
        "\nFinal model selection completed successfully."
    )

