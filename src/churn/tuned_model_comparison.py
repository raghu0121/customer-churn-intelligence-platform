
"""Compare original and optimized customer churn models."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from src.churn.config import PROJECT_ROOT

from src.churn.model_comparison import (
    create_report_directories,
    save_chart,
)

from src.churn.evaluation import (
    create_scoring_metrics,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


def load_original_results() -> pd.DataFrame:
    """Load previously evaluated model configurations."""

    file_path = METRICS_DIR / "model_comparison.csv"

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing model comparison report: {file_path}"
        )

    results = pd.read_csv(file_path)

    results["experiment"] = "Original"

    return results


def load_best_tuned_result(
    filename: str,
    model_name: str,
) -> dict:
    """Extract the best configuration from a tuning report."""

    file_path = METRICS_DIR / filename

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Missing tuning report: {file_path}"
        )

    results = pd.read_csv(file_path)

    best = results.sort_values(
        "rank_test_average_precision"
    ).iloc[0]

    summary = {
        "model": model_name,
        "experiment": "Tuned",
    }

    for metric in create_scoring_metrics():

        summary[f"{metric}_mean"] = best[
            f"mean_test_{metric}"
        ]

        summary[f"{metric}_std"] = best[
            f"std_test_{metric}"
        ]

    summary["mean_fit_time"] = best[
        "mean_fit_time"
    ]

    return summary


def create_combined_comparison() -> pd.DataFrame:
    """Combine original and tuned experiment results."""

    original_results = load_original_results()

    tuned_results = [

        load_best_tuned_result(
            "logistic_regression_tuning.csv",
            "Logistic Regression Tuned",
        ),

        load_best_tuned_result(
            "random_forest_tuning.csv",
            "Random Forest Tuned",
        ),
    ]

    combined = pd.concat(
        [
            original_results,
            pd.DataFrame(tuned_results),
        ],
        ignore_index=True,
    )

    combined = combined.sort_values(
        "average_precision_mean",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    combined.insert(
        0,
        "rank",
        combined["average_precision_mean"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int),
    )

    return combined


def calculate_improvements(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Measure performance changes after optimization."""

    comparisons = [

        (
            "Logistic Regression",
            "Logistic Regression Tuned",
        ),

        (
            "Random Forest",
            "Random Forest Tuned",
        ),
    ]

    rows = []

    for original_name, tuned_name in comparisons:

        original = results.loc[
            results["model"] == original_name
        ].iloc[0]

        tuned = results.loc[
            results["model"] == tuned_name
        ].iloc[0]

        for metric in create_scoring_metrics():

            column = f"{metric}_mean"

            original_score = original[column]

            tuned_score = tuned[column]

            rows.append(
                {
                    "model": original_name,
                    "metric": metric,
                    "original_score": original_score,
                    "tuned_score": tuned_score,
                    "absolute_improvement":
                        tuned_score - original_score,
                }
            )

    return pd.DataFrame(rows)


def plot_final_ranking(
    results: pd.DataFrame,
) -> None:

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    colors = [
        "#16a34a" if experiment == "Tuned"
        else "#64748b"
        for experiment in results["experiment"]
    ]

    bars = ax.barh(
        results["model"],
        results["average_precision_mean"],
        color=colors,
        xerr=results["average_precision_std"],
        capsize=4,
    )

    ax.invert_yaxis()

    ax.set_title(
        "Original and Tuned Churn Model Comparison"
    )

    ax.set_xlabel(
        "Mean Cross-validation Average Precision"
    )

    ax.set_xlim(0, 1.05)

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=5,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_chart(
        fig,
        "tuned_model_ranking.png",
    )


def plot_optimization_improvements(
    improvements: pd.DataFrame,
) -> None:

    chart_data = improvements.pivot(
        index="metric",
        columns="model",
        values="absolute_improvement",
    )

    ax = chart_data.plot(
        kind="barh",
        figsize=(12, 7),
        color=["#2563eb", "#16a34a"],
    )

    ax.set_title(
        "Performance Changes After Hyperparameter Tuning"
    )

    ax.set_xlabel(
        "Absolute Change in Cross-validation Score"
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1,
    )

    ax.grid(
        axis="x",
        alpha=0.25,
    )

    save_chart(
        ax.figure,
        "hyperparameter_tuning_improvements.png",
    )


if __name__ == "__main__":

    create_report_directories()

    results = create_combined_comparison()

    improvements = calculate_improvements(
        results
    )

    print("\n========== COMBINED MODEL RANKINGS ==========")

    display_columns = [

        "rank",
        "model",
        "accuracy_mean",
        "balanced_accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "average_precision_mean",
    ]

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== OPTIMIZATION IMPROVEMENTS ==========")

    print(
        improvements
        .round(4)
        .to_string(index=False)
    )

    comparison_path = (
        METRICS_DIR / "tuned_model_comparison.csv"
    )

    improvement_path = (
        METRICS_DIR / "tuning_improvements.csv"
    )

    results.to_csv(
        comparison_path,
        index=False,
    )

    improvements.to_csv(
        improvement_path,
        index=False,
    )

    print("\n========== SAVED REPORTS ==========")

    print("Saved:", comparison_path)

    print("Saved:", improvement_path)

    plot_final_ranking(results)

    plot_optimization_improvements(
        improvements
    )

    metric_columns = [
        column
        for column in results.columns
        if column.endswith("_mean")
        or column.endswith("_std")
    ]

    print("\n========== VALIDATION ==========")

    print(
        "Experiment entries:",
        len(results),
    )

    print(
        "Combined results shape:",
        results.shape,
    )

    print(
        "Improvement rows:",
        len(improvements),
    )

    print(
        "Missing metric values:",
        results[metric_columns]
        .isna().sum().sum(),
    )

    print(
        "All metric values finite:",
        np.isfinite(
            results[metric_columns].to_numpy()
        ).all(),
    )

    print(
        "Model names unique:",
        results["model"].is_unique,
    )

    print(
        "Models retrained:",
        False,
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print(
        "\nTuned model comparison completed successfully."
    )
