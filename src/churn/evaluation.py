
"""Reusable evaluation metrics for customer churn models."""

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    make_scorer,
)


def create_scoring_metrics() -> dict:
    """Create consistent cross-validation scoring metrics."""

    return {
        "accuracy": "accuracy",

        "balanced_accuracy": "balanced_accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0,
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0,
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0,
        ),

        "roc_auc": "roc_auc",

        "average_precision": "average_precision",
    }


def calculate_metrics(
    y_true,
    y_pred,
    y_probability,
) -> dict:
    """Calculate binary classification performance."""

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true, y_pred,
            zero_division=0,
        ),

        "roc_auc": roc_auc_score(
            y_true, y_probability
        ),

        "average_precision": average_precision_score(
            y_true, y_probability
        ),
    }


def display_evaluation(
    y_true,
    y_pred,
    y_probability,
) -> None:
    """Display classification metrics and reports."""

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_probability,
    )

    print("\n========== CLASSIFICATION METRICS ==========")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n========== CONFUSION MATRIX ==========")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        )
    )

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["No Churn", "Churn"],
            zero_division=0,
        )
    )


if __name__ == "__main__":

    # Small synthetic example for verification.

    y_true = [0, 0, 0, 1, 1, 1]

    y_pred = [0, 0, 1, 0, 1, 1]

    y_probability = [
        0.10,
        0.20,
        0.70,
        0.40,
        0.80,
        0.90,
    ]

    display_evaluation(
        y_true,
        y_pred,
        y_probability,
    )

    print("\nAvailable cross-validation metrics:")

    print(list(create_scoring_metrics().keys()))

    print("\nEvaluation module completed successfully.")
