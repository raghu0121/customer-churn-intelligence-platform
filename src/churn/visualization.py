
"""Generate data visualizations for the customer churn platform."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.churn.config import PROJECT_ROOT, TARGET_COLUMN
from src.churn.data_loader import load_training_data


FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

COLORS = ["#2563eb", "#d97706"]


def save_figure(fig, filename):
    """Save a figure and release its resources."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    output_path = FIGURES_DIR / filename

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Chart saved: {output_path.name}")


def plot_churn_distribution(df: pd.DataFrame):
    """Plot customer churn counts."""

    counts = (
        df[TARGET_COLUMN]
        .value_counts()
        .reindex(["No", "Yes"], fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["No Churn", "Churn"],
        counts.values,
        color=COLORS,
    )

    ax.set_title("Customer Churn Distribution")
    ax.set_xlabel("Customer Churn Status")
    ax.set_ylabel("Number of Customers")

    ax.bar_label(bars, padding=5)
    ax.set_ylim(0, counts.max() * 1.15)

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    save_figure(fig, "churn_distribution.png")


def plot_churn_percentage(df: pd.DataFrame):
    """Plot customer churn percentages."""

    counts = (
        df[TARGET_COLUMN]
        .value_counts()
        .reindex(["No", "Yes"], fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.pie(
        counts.values,
        labels=["No Churn", "Churn"],
        autopct="%1.2f%%",
        colors=COLORS,
        startangle=90,
    )

    ax.set_title("Customer Churn Percentage")

    save_figure(fig, "churn_percentage.png")


def plot_average_tenure(df: pd.DataFrame):
    """Compare average tenure by churn status."""

    averages = (
        df.groupby(TARGET_COLUMN)["tenure"]
        .mean()
        .reindex(["No", "Yes"])
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["No Churn", "Churn"],
        averages.values,
        color=COLORS,
    )

    ax.set_title("Average Customer Tenure by Churn")
    ax.set_ylabel("Average Tenure (Months)")

    ax.bar_label(bars, fmt="%.2f", padding=5)
    ax.set_ylim(0, averages.max() * 1.15)

    save_figure(fig, "average_tenure.png")


def plot_average_monthly_charges(df: pd.DataFrame):
    """Compare average monthly charges by churn status."""

    averages = (
        df.groupby(TARGET_COLUMN)["MonthlyCharges"]
        .mean()
        .reindex(["No", "Yes"])
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["No Churn", "Churn"],
        averages.values,
        color=COLORS,
    )

    ax.set_title("Average Monthly Charges by Churn")
    ax.set_ylabel("Average Monthly Charges")

    ax.bar_label(bars, fmt="%.2f", padding=5)
    ax.set_ylim(0, averages.max() * 1.15)

    save_figure(fig, "average_monthly_charges.png")


def plot_tenure_histogram(df: pd.DataFrame):
    """Plot the distribution of customer tenure."""

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        df["tenure"].dropna(),
        bins=12,
        color=COLORS[0],
        edgecolor="white",
    )

    ax.set_title("Customer Tenure Distribution")
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Number of Customers")

    save_figure(fig, "tenure_histogram.png")


def plot_monthly_charges_boxplot(df: pd.DataFrame):
    """Compare monthly charge distributions."""

    retained = df.loc[
        df[TARGET_COLUMN] == "No",
        "MonthlyCharges",
    ].dropna()

    churned = df.loc[
        df[TARGET_COLUMN] == "Yes",
        "MonthlyCharges",
    ].dropna()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        [retained, churned],
        tick_labels=["No Churn", "Churn"],
    )

    ax.set_title("Monthly Charges Distribution by Churn")
    ax.set_ylabel("Monthly Charges")

    save_figure(fig, "monthly_charges_boxplot.png")


def generate_all_visualizations(df: pd.DataFrame):
    """Generate all exploratory data analysis charts."""

    plot_churn_distribution(df)
    plot_churn_percentage(df)
    plot_average_tenure(df)
    plot_average_monthly_charges(df)
    plot_tenure_histogram(df)
    plot_monthly_charges_boxplot(df)

    print("\nAll six visualizations generated successfully.")


if __name__ == "__main__":

    training_data = load_training_data()

    generate_all_visualizations(training_data)
