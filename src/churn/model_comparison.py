
"""Generate customer churn model comparison reports."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.churn.config import PROJECT_ROOT

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.class_imbalance import (
    evaluate_imbalance_models,
)


REPORTS_DIR = PROJECT_ROOT / "reports"

METRICS_DIR = REPORTS_DIR / "metrics"

FIGURES_DIR = REPORTS_DIR / "figures"


def create_report_directories() -> None:

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def rank_models(
    results_df: pd.DataFrame,
) -> pd.DataFrame:

    ranked_df = results_df.sort_values(
        by="average_precision_mean",
        ascending=False,
    ).reset_index(drop=True)

    ranked_df.insert(
        0,
        "rank",
        range(1, len(ranked_df) + 1),
    )

    return ranked_df


def save_metrics(
    results_df: pd.DataFrame,
    ranked_df: pd.DataFrame,
) -> None:

    comparison_path = (
        METRICS_DIR / "model_comparison.csv"
    )

    rankings_path = (
        METRICS_DIR / "model_rankings.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False,
    )

    ranked_df.to_csv(
        rankings_path,
        index=False,
    )

    print("Saved:", comparison_path)

    print("Saved:", rankings_path)


def save_chart(fig, filename: str) -> None:

    output_path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", output_path)


def plot_model_performance(
    results_df: pd.DataFrame,
) -> None:

    columns = [
        "accuracy_mean",
        "balanced_accuracy_mean",
        "f1_mean",
        "roc_auc_mean",
        "average_precision_mean",
    ]

    chart_data = (
        results_df
        .set_index("model")[columns]
        .rename(
            columns={
                "accuracy_mean": "Accuracy",
                "balanced_accuracy_mean":
                    "Balanced Accuracy",
                "f1_mean": "F1-score",
                "roc_auc_mean": "ROC-AUC",
                "average_precision_mean":
                    "Average Precision",
            }
        )
    )

    ax = chart_data.plot(
        kind="bar",
        figsize=(14, 7),
        width=0.8,
    )

    ax.set_title(
        "Customer Churn Model Performance"
    )

    ax.set_xlabel("Model")

    ax.set_ylabel("Cross-validation score")

    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    save_chart(
        ax.figure,
        "model_performance_comparison.png",
    )


def plot_precision_recall(
    results_df: pd.DataFrame,
) -> None:

    chart_data = (
        results_df
        .set_index("model")[
            ["precision_mean", "recall_mean"]
        ]
        .rename(
            columns={
                "precision_mean": "Precision",
                "recall_mean": "Recall",
            }
        )
    )

    ax = chart_data.plot(
        kind="bar",
        figsize=(12, 6),
        color=["#2563eb", "#d97706"],
    )

    ax.set_title(
        "Churn Precision and Recall Comparison"
    )

    ax.set_ylabel("Cross-validation score")

    ax.set_xlabel("Model")

    ax.set_ylim(0, 1)

    ax.tick_params(
        axis="x",
        rotation=20,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
        )

    save_chart(
        ax.figure,
        "precision_recall_comparison.png",
    )


def plot_average_precision_ranking(
    ranked_df: pd.DataFrame,
) -> None:

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        ranked_df["model"],
        ranked_df["average_precision_mean"],
        color="#2563eb",
    )

    ax.invert_yaxis()

    ax.set_title(
        "Model Ranking by Average Precision"
    )

    ax.set_xlabel("Average Precision")

    ax.set_xlim(0, 1.05)

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=4,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_chart(
        fig,
        "average_precision_ranking.png",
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

    print("\n========== MODEL EVALUATION ==========")

    results_df = evaluate_imbalance_models(
        X_train,
        y_train,
    )

    ranked_df = rank_models(results_df)

    print("\n========== MODEL RANKINGS ==========")

    print(
        ranked_df[
            [
                "rank",
                "model",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
                "roc_auc_mean",
                "average_precision_mean",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== SAVING REPORTS ==========")

    save_metrics(
        results_df,
        ranked_df,
    )

    plot_model_performance(results_df)

    plot_precision_recall(results_df)

    plot_average_precision_ranking(ranked_df)

    print("\n========== VALIDATION ==========")

    print("Models evaluated:", len(results_df))

    print("Results shape:", results_df.shape)

    print("Rankings shape:", ranked_df.shape)

    print(
        "Missing metric values:",
        results_df.isna().sum().sum(),
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print(
        "\nModel comparison completed successfully."
    )

