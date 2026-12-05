
"""Unified cross-validation framework for churn models."""

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from src.churn.config import RANDOM_STATE

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.evaluation import create_scoring_metrics

from src.churn.baseline import create_baseline_model

from src.churn.logistic_regression import (
    create_logistic_regression_pipeline,
)

from src.churn.random_forest import (
    create_random_forest_pipeline,
)


def create_cross_validator() -> StratifiedKFold:
    """Create reproducible stratified validation folds."""

    return StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def create_model_registry() -> dict:
    """Create all initial model candidates."""

    return {
        "DummyClassifier": create_baseline_model(),

        "Logistic Regression":
            create_logistic_regression_pipeline(),

        "Random Forest":
            create_random_forest_pipeline(),
    }


def evaluate_model(
    model_name,
    model,
    X_train,
    y_train,
) -> dict:
    """Evaluate one model using common validation settings."""

    scoring = create_scoring_metrics()

    cross_validator = create_cross_validator()

    results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cross_validator,
        scoring=scoring,
        error_score="raise",
    )

    summary = {
        "model": model_name,
    }

    for metric in scoring:

        scores = results[f"test_{metric}"]

        summary[f"{metric}_mean"] = np.mean(scores)

        summary[f"{metric}_std"] = np.std(scores)

    summary["mean_fit_time"] = np.mean(
        results["fit_time"]
    )

    return summary


def evaluate_all_models(
    X_train,
    y_train,
) -> pd.DataFrame:
    """Evaluate every registered model."""

    models = create_model_registry()

    all_results = []

    for model_name, model in models.items():

        print(f"\nEvaluating: {model_name}")

        result = evaluate_model(
            model_name,
            model,
            X_train,
            y_train,
        )

        all_results.append(result)

        print("Evaluation completed.")

    results_df = pd.DataFrame(all_results)

    return results_df


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print("Training shape:", X_train.shape)

    print("Cross-validation folds:", 5)

    print("Random state:", RANDOM_STATE)

    print("Number of models:", len(create_model_registry()))

    results_df = evaluate_all_models(
        X_train,
        y_train,
    )

    display_columns = [
        "model",
        "accuracy_mean",
        "balanced_accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "average_precision_mean",
        "mean_fit_time",
    ]

    ranked_results = results_df.sort_values(
        by="average_precision_mean",
        ascending=False,
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        ranked_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n========== CURRENT LEADING MODEL ==========")

    print(
        "Model:",
        ranked_results.iloc[0]["model"],
    )

    print(
        "Average precision:",
        round(
            ranked_results.iloc[0]["average_precision_mean"],
            4,
        ),
    )

    print("\n========== VALIDATION ==========")

    print("Models evaluated:", len(results_df))

    print("Results shape:", results_df.shape)

    print(
        "Missing result values:",
        results_df.isna().sum().sum(),
    )

    print(
        "Model names unique:",
        results_df["model"].is_unique,
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print("\nUnified cross-validation completed successfully.")
