
"""Optimize customer churn classification thresholds."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import cross_val_predict

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

from src.churn.config import PROJECT_ROOT

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.cross_validation import (
    create_cross_validator,
)

from src.churn.logistic_regression import (
    create_logistic_regression_pipeline,
)

from src.churn.class_imbalance import (
    create_balanced_logistic_regression,
)

from src.churn.random_forest import (
    create_random_forest_pipeline,
)

from src.churn.model_comparison import (
    create_report_directories,
    save_chart,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

THRESHOLDS = np.round(
    np.linspace(0.05, 0.95, 91),
    2,
)


def create_candidate_models() -> dict:
    """Create the three leading model configurations."""

    logistic_regression = (
        create_logistic_regression_pipeline()
    )

    balanced_logistic_regression = (
        create_balanced_logistic_regression()
    )

    random_forest = create_random_forest_pipeline()

    random_forest.set_params(
        model__n_estimators=100,
        model__max_depth=10,
        model__min_samples_split=2,
        model__min_samples_leaf=4,
        model__max_features="log2",
        model__criterion="entropy",
        model__class_weight=None,
        model__n_jobs=1,
    )

    return {
        "Logistic Regression":
            logistic_regression,

        "Logistic Regression Balanced":
            balanced_logistic_regression,

        "Random Forest Tuned":
            random_forest,
    }


def generate_oof_probabilities(
    model,
    X_train,
    y_train,
) -> np.ndarray:
    """Generate out-of-fold positive-class probabilities."""

    probabilities = cross_val_predict(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=create_cross_validator(),
        method="predict_proba",
        n_jobs=-1,
    )

    positive_probabilities = probabilities[:, 1]

    if len(positive_probabilities) != len(y_train):

        raise ValueError(
            "Prediction count does not match training labels."
        )

    if not np.isfinite(positive_probabilities).all():

        raise ValueError(
            "Invalid probability values detected."
        )

    if not (
        (positive_probabilities >= 0)
        & (positive_probabilities <= 1)
    ).all():

        raise ValueError(
            "Probabilities must be between zero and one."
        )

    return positive_probabilities


def evaluate_thresholds(
    model_name: str,
    y_true,
    probabilities,
) -> pd.DataFrame:
    """Evaluate classification metrics at each threshold."""

    rows = []

    average_precision = average_precision_score(
        y_true,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()

        rows.append(
            {
                "model": model_name,

                "threshold": threshold,

                "accuracy": accuracy_score(
                    y_true, predictions
                ),

                "balanced_accuracy":
                    balanced_accuracy_score(
                        y_true, predictions
                    ),

                "precision": precision_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),

                "recall": recall_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),

                "f1": f1_score(
                    y_true,
                    predictions,
                    zero_division=0,
                ),

                "roc_auc": roc_auc,

                "average_precision": average_precision,

                "true_negatives": tn,

                "false_positives": fp,

                "false_negatives": fn,

                "true_positives": tp,
            }
        )

    return pd.DataFrame(rows)


def select_best_thresholds(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Select provisional thresholds maximizing F1."""

    best = (
        results.sort_values(
            ["f1", "precision", "threshold"],
            ascending=[False, False, False],
        )
        .drop_duplicates(subset=["model"])
        .reset_index(drop=True)
    )

    return best


def plot_threshold_performance(
    results: pd.DataFrame,
) -> None:

    models = results["model"].unique()

    fig, axes = plt.subplots(
        len(models),
        1,
        figsize=(12, 12),
    )

    for ax, model_name in zip(axes, models):

        model_results = results.loc[
            results["model"] == model_name
        ]

        ax.plot(
            model_results["threshold"],
            model_results["precision"],
            label="Precision",
            color="#2563eb",
        )

        ax.plot(
            model_results["threshold"],
            model_results["recall"],
            label="Recall",
            color="#d97706",
        )

        ax.plot(
            model_results["threshold"],
            model_results["f1"],
            label="F1-score",
            color="#16a34a",
        )

        ax.axvline(
            0.5,
            linestyle="--",
            color="gray",
            label="Default threshold",
        )

        best = select_best_thresholds(
            model_results
        ).iloc[0]

        ax.axvline(
            best["threshold"],
            linestyle=":",
            color="#dc2626",
            label="Best F1 threshold",
        )

        ax.set_title(model_name)

        ax.set_xlabel("Classification threshold")

        ax.set_ylabel("Score")

        ax.set_ylim(0, 1.05)

        ax.legend()

        ax.grid(alpha=0.25)

    save_chart(
        fig,
        "threshold_optimization.png",
    )


if __name__ == "__main__":

    create_report_directories()

    training_data = load_training_data()

    X, y = separate_features_target(
        training_data
    )

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    models = create_candidate_models()

    all_results = []

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print("Training observations:", len(y_train))

    print("Candidate models:", len(models))

    print("Thresholds per model:", len(THRESHOLDS))

    print("\n========== GENERATING OOF PREDICTIONS ==========")

    for model_name, model in models.items():

        print("\nEvaluating:", model_name)

        probabilities = generate_oof_probabilities(
            model,
            X_train,
            y_train,
        )

        print(
            "Out-of-fold predictions:",
            len(probabilities),
        )

        model_results = evaluate_thresholds(
            model_name,
            y_train,
            probabilities,
        )

        all_results.append(model_results)

        print("Threshold evaluation completed.")

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    best_thresholds = select_best_thresholds(
        results
    )

    default_results = results.loc[
        np.isclose(results["threshold"], 0.5)
    ]

    display_columns = [
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_positives",
        "false_negatives",
    ]

    print("\n========== DEFAULT THRESHOLD RESULTS ==========")

    print(
        default_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== BEST F1 THRESHOLDS ==========")

    print(
        best_thresholds[display_columns]
        .round(4)
        .to_string(index=False)
    )

    results.to_csv(
        METRICS_DIR / "threshold_results.csv",
        index=False,
    )

    best_thresholds.to_csv(
        METRICS_DIR / "best_thresholds.csv",
        index=False,
    )

    plot_threshold_performance(results)

    print("\n========== VALIDATION ==========")

    print("Models evaluated:", len(models))

    print("Thresholds per model:", len(THRESHOLDS))

    print("Total combinations:", len(results))

    print("Results shape:", results.shape)

    print(
        "Missing values:",
        results.isna().sum().sum(),
    )

    print(
        "Unique model-threshold combinations:",
        not results.duplicated(
            subset=["model", "threshold"]
        ).any(),
    )

    print(
        "Confusion matrix totals correct:",
        (
            results[
                [
                    "true_negatives",
                    "false_positives",
                    "false_negatives",
                    "true_positives",
                ]
            ].sum(axis=1) == len(y_train)
        ).all(),
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print(
        "\nThreshold optimization completed successfully."
    )
