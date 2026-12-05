
"""Train and evaluate a random forest churn model."""

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from src.churn.config import RANDOM_STATE
from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target
from src.churn.data_split import split_dataset

from src.churn.preprocessing_pipeline import (
    create_preprocessing_pipeline,
)

from src.churn.evaluation import create_scoring_metrics


def create_random_forest_pipeline() -> Pipeline:
    """Create an unfitted random forest pipeline."""

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessing",
                create_preprocessing_pipeline(),
            ),
            (
                "model",
                model,
            ),
        ]
    )

    return pipeline


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(
        X, y
    )

    pipeline = create_random_forest_pipeline()

    cross_validator = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = create_scoring_metrics()

    print("\n========== MODEL INFORMATION ==========")

    print("Model: Random Forest")
    print("Training shape:", X_train.shape)
    print("Cross-validation folds:", 5)
    print("Number of trees:", 100)

    print("\n========== CROSS-VALIDATION ==========")

    results = cross_validate(
        estimator=pipeline,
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

    print("\n========== EXECUTION TIME ==========")

    print(
        "Mean fitting time:",
        round(np.mean(results["fit_time"]), 4),
        "seconds",
    )

    print("\n========== FINAL TRAINING FIT ==========")

    pipeline.fit(X_train, y_train)

    trained_model = pipeline.named_steps["model"]

    print("Model classes:", trained_model.classes_)

    print(
        "Number of trained trees:",
        len(trained_model.estimators_),
    )

    print(
        "Feature importance shape:",
        trained_model.feature_importances_.shape,
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print("\nRandom Forest completed successfully.")
