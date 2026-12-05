
"""Establish a majority-class baseline for churn prediction."""

import numpy as np

from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate

from src.churn.config import RANDOM_STATE
from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset


def create_baseline_model() -> DummyClassifier:
    """Create an unfitted majority-class classifier."""

    return DummyClassifier(
        strategy="most_frequent"
    )


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    baseline_model = create_baseline_model()

    cross_validator = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    print("\n========== BASELINE MODEL ==========")

    print("Model:", type(baseline_model).__name__)

    print("Strategy:", baseline_model.strategy)

    print("Training customers:", len(X_train))

    print("Cross-validation folds:", 5)

    results = cross_validate(
        estimator=baseline_model,
        X=X_train,
        y=y_train,
        cv=cross_validator,
        scoring=scoring,
        error_score="raise",
    )

    print("\n========== CROSS-VALIDATION RESULTS ==========")

    for metric in scoring:

        scores = results[f"test_{metric}"]

        print(
            f"{metric}: "
            f"{np.mean(scores):.4f} "
            f"(+/- {np.std(scores):.4f})"
        )

    print("\n========== FINAL BASELINE FIT ==========")

    baseline_model.fit(X_train, y_train)

    predictions = baseline_model.predict(X_train)

    print(
        "Predicted classes:",
        np.unique(predictions),
    )

    print(
        "Training predictions:",
        len(predictions),
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print("\nBaseline model completed successfully.")
