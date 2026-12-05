
"""Evaluate class-weighted customer churn models."""

import numpy as np
import pandas as pd

from sklearn.utils.class_weight import compute_class_weight

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.cross_validation import (
    create_model_registry,
    evaluate_model,
)

from src.churn.logistic_regression import (
    create_logistic_regression_pipeline,
)

from src.churn.random_forest import (
    create_random_forest_pipeline,
)


def create_balanced_logistic_regression():

    pipeline = create_logistic_regression_pipeline()

    pipeline.set_params(
        model__class_weight="balanced"
    )

    return pipeline


def create_balanced_random_forest():

    pipeline = create_random_forest_pipeline()

    pipeline.set_params(
        model__class_weight="balanced"
    )

    return pipeline


def create_imbalance_model_registry() -> dict:

    models = create_model_registry()

    models["Logistic Regression Balanced"] = (
        create_balanced_logistic_regression()
    )

    models["Random Forest Balanced"] = (
        create_balanced_random_forest()
    )

    return models


def display_class_weights(y_train) -> None:

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    print("\n========== CLASS WEIGHTS ==========")

    for class_label, weight in zip(classes, weights):

        print(
            f"Class {class_label}: "
            f"{weight:.4f}"
        )


def evaluate_imbalance_models(
    X_train,
    y_train,
) -> pd.DataFrame:

    models = create_imbalance_model_registry()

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

    return pd.DataFrame(all_results)


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    print("\n========== CLASS DISTRIBUTION ==========")

    print(y_train.value_counts().sort_index())

    display_class_weights(y_train)

    results_df = evaluate_imbalance_models(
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

    print("\n========== RECALL COMPARISON ==========")

    recall_results = results_df.sort_values(
        by="recall_mean",
        ascending=False,
    )

    print(
        recall_results[
            ["model", "recall_mean", "precision_mean"]
        ]
        .round(4)
        .to_string(index=False)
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

    print("\nClass imbalance experiment completed successfully.")
