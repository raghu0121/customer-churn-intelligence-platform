
"""Generate visualizations from the final evaluation report."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.churn.config import PROJECT_ROOT

from src.churn.model_comparison import (
    create_report_directories,
    save_chart,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FINAL_RESULTS_PATH = (
    METRICS_DIR / "final_evaluation.json"
)

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "average_precision": "Average Precision",
}


def load_final_results() -> dict:
    """Load the previously saved evaluation report."""

    if not FINAL_RESULTS_PATH.is_file():

        raise FileNotFoundError(
            f"Missing report: {FINAL_RESULTS_PATH}"
        )

    with open(
        FINAL_RESULTS_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        results = json.load(file)

    if not results["held_out_evaluation_completed"]:

        raise ValueError(
            "Held-out evaluation is incomplete."
        )

    return results


def plot_final_confusion_matrix(
    results: dict,
) -> None:
    """Visualize the held-out confusion matrix."""

    counts = results["test_confusion_matrix"]

    matrix = np.array(
        [
            [
                counts["true_negatives"],
                counts["false_positives"],
            ],
            [
                counts["false_negatives"],
                counts["true_positives"],
            ],
        ]
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Blues",
    )

    fig.colorbar(image, ax=ax)

    descriptions = [
        ["True Negatives", "False Positives"],
        ["False Negatives", "True Positives"],
    ]

    for row in range(2):

        for column in range(2):

            value = matrix[row, column]

            text_color = (
                "white"
                if value > matrix.max() / 2
                else "black"
            )

            ax.text(
                column,
                row,
                f"{value}\n{descriptions[row][column]}",
                ha="center",
                va="center",
                fontsize=12,
                color=text_color,
            )

    ax.set_xticks(
        [0, 1],
        labels=["No Churn", "Churn"],
    )

    ax.set_yticks(
        [0, 1],
        labels=["No Churn", "Churn"],
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    ax.set_title(
        "Final Held-out Confusion Matrix\n"
        f"Threshold = {results['threshold']:.2f}"
    )

    save_chart(
        fig,
        "final_confusion_matrix.png",
    )


def plot_final_model_metrics(
    results: dict,
) -> None:
    """Visualize final test performance."""

    metrics = results["test_metrics"]

    labels = list(METRIC_LABELS.values())

    values = [
        metrics[key]
        for key in METRIC_LABELS
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        labels,
        values,
        color="#2563eb",
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=5,
    )

    ax.set_xlim(0, 1.05)

    ax.set_xlabel("Metric Score")

    ax.set_title(
        "Final Held-out Model Performance"
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_chart(
        fig,
        "final_model_metrics.png",
    )


def plot_development_vs_test(
    results: dict,
) -> None:
    """Compare development and test metrics."""

    development = results[
        "development_metrics"
    ]

    test = results["test_metrics"]

    labels = list(METRIC_LABELS.values())

    development_values = [
        development[key]
        for key in METRIC_LABELS
    ]

    test_values = [
        test[key]
        for key in METRIC_LABELS
    ]

    positions = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    ax.bar(
        positions - width / 2,
        development_values,
        width,
        label="Development OOF",
        color="#94a3b8",
    )

    ax.bar(
        positions + width / 2,
        test_values,
        width,
        label="Held-out Test",
        color="#2563eb",
    )

    ax.set_xticks(
        positions,
        labels=labels,
        rotation=25,
        ha="right",
    )

    ax.set_ylim(0, 1.05)

    ax.set_ylabel("Metric Score")

    ax.set_title(
        "Development versus Held-out Performance"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_chart(
        fig,
        "development_vs_test.png",
    )


def plot_generalization_gap(
    results: dict,
) -> None:
    """Show changes from development to test."""

    development = results[
        "development_metrics"
    ]

    test = results["test_metrics"]

    labels = list(METRIC_LABELS.values())

    differences = [
        test[key] - development[key]
        for key in METRIC_LABELS
    ]

    colors = [
        "#16a34a" if value >= 0 else "#dc2626"
        for value in differences
    ]

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        labels,
        differences,
        color=colors,
    )

    ax.invert_yaxis()

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.bar_label(
        bars,
        fmt="%+.4f",
        padding=5,
    )

    ax.margins(x=0.30)

    ax.set_xlabel(
        "Held-out Score Minus Development Score"
    )

    ax.set_title(
        "Development-to-Test Performance Changes"
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_chart(
        fig,
        "generalization_gap.png",
    )


def plot_retention_targeting(
    results: dict,
) -> None:
    """Visualize potential retention targeting."""

    counts = results["test_confusion_matrix"]

    tp = counts["true_positives"]

    fp = counts["false_positives"]

    tn = counts["true_negatives"]

    fn = counts["false_negatives"]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    labels = [
        "Flagged for Retention",
        "Not Flagged",
    ]

    actual_churners = [tp, fn]

    actual_non_churners = [fp, tn]

    churn_bars = ax.bar(
        labels,
        actual_churners,
        label="Actual Churners",
        color="#d97706",
    )

    retained_bars = ax.bar(
        labels,
        actual_non_churners,
        bottom=actual_churners,
        label="Actual Non-churners",
        color="#2563eb",
    )

    ax.bar_label(
        churn_bars,
        label_type="center",
        color="white",
    )

    ax.bar_label(
        retained_bars,
        label_type="center",
        color="white",
    )

    ax.set_ylabel("Number of Customers")

    ax.set_title(
        "Customer Retention Targeting Outcomes"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_chart(
        fig,
        "retention_targeting.png",
    )


def generate_final_visualizations(
    results: dict,
) -> None:
    """Generate all five final evaluation charts."""

    plot_final_confusion_matrix(results)

    plot_final_model_metrics(results)

    plot_development_vs_test(results)

    plot_generalization_gap(results)

    plot_retention_targeting(results)


if __name__ == "__main__":

    create_report_directories()

    results = load_final_results()

    print("\n========== FINAL CONFIGURATION ==========")

    print("Model:", results["model_name"])

    print("Threshold:", results["threshold"])

    print(
        "Test observations:",
        results["test_observations"],
    )

    counts = results["test_confusion_matrix"]

    total = sum(counts.values())

    if total != results["test_observations"]:

        raise ValueError(
            "Confusion matrix totals do not match."
        )

    for metric in METRIC_LABELS:

        for group in [
            "development_metrics",
            "test_metrics",
        ]:

            value = results[group][metric]

            if not np.isfinite(value):

                raise ValueError(
                    f"Invalid metric: {metric}"
                )

            if not 0 <= value <= 1:

                raise ValueError(
                    f"Metric outside valid range: {metric}"
                )

    print("\n========== GENERATING CHARTS ==========")

    generate_final_visualizations(results)

    expected_files = [
        "final_confusion_matrix.png",
        "final_model_metrics.png",
        "development_vs_test.png",
        "generalization_gap.png",
        "retention_targeting.png",
    ]

    figures_dir = (
        PROJECT_ROOT / "reports" / "figures"
    )

    generated = sum(
        (figures_dir / filename).is_file()
        and (figures_dir / filename).stat().st_size > 0
        for filename in expected_files
    )

    print("\n========== VALIDATION ==========")

    print("Expected charts:", len(expected_files))

    print("Generated charts:", generated)

    print(
        "All charts generated:",
        generated == len(expected_files),
    )

    print("Confusion matrix totals correct: True")

    print("All metric values valid: True")

    print("Model retrained: False")

    print("Held-out evaluation repeated: False")

    if generated != len(expected_files):

        raise RuntimeError(
            "One or more charts are missing."
        )

    print(
        "\nFinal performance visualizations "
        "generated successfully."
    )
