
"""Hyperparameter optimization for customer churn models."""

import pandas as pd

from sklearn.model_selection import GridSearchCV

from src.churn.config import PROJECT_ROOT

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.cross_validation import (
    create_cross_validator,
)

from src.churn.evaluation import create_scoring_metrics

from src.churn.logistic_regression import (
    create_logistic_regression_pipeline,
)


METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"


def create_logistic_regression_search() -> GridSearchCV:
    """Configure logistic regression hyperparameter search."""

    pipeline = create_logistic_regression_pipeline()

    parameter_grid = {
        "model__C": [
            0.001,
            0.01,
            0.1,
            1.0,
            10.0,
            100.0,
        ],

        "model__class_weight": [
            None,
            "balanced",
        ],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=create_scoring_metrics(),
        refit="average_precision",
        cv=create_cross_validator(),
        n_jobs=-1,
        verbose=1,
        error_score="raise",
        return_train_score=True,
    )

    return search


def tune_logistic_regression(
    X_train,
    y_train,
) -> GridSearchCV:

    search = create_logistic_regression_search()

    search.fit(
        X_train,
        y_train,
    )

    return search


def save_search_results(
    search: GridSearchCV,
    filename: str,
) -> pd.DataFrame:

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df = pd.DataFrame(
        search.cv_results_
    )

    results_df = results_df.sort_values(
        by="rank_test_average_precision"
    ).reset_index(drop=True)

    output_path = METRICS_DIR / filename

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("Saved:", output_path)

    return results_df


def display_search_summary(
    search: GridSearchCV,
) -> None:

    print("\n========== BEST PARAMETERS ==========")

    for parameter, value in search.best_params_.items():

        print(f"{parameter}: {value}")

    print("\n========== BEST VALIDATION SCORES ==========")

    best_index = search.best_index_

    for metric in create_scoring_metrics():

        mean_score = search.cv_results_[
            f"mean_test_{metric}"
        ][best_index]

        std_score = search.cv_results_[
            f"std_test_{metric}"
        ][best_index]

        print(
            f"{metric}: "
            f"{mean_score:.4f} "
            f"(+/- {std_score:.4f})"
        )

    print("\n========== SEARCH INFORMATION ==========")

    print(
        "Configurations evaluated:",
        len(search.cv_results_["params"]),
    )

    print("Cross-validation folds:", search.n_splits_)

    print(
        "Best average precision:",
        round(search.best_score_, 4),
    )

    print(
        "Refit time:",
        round(search.refit_time_, 4),
        "seconds",
    )


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(
        training_data
    )

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print("Model: Logistic Regression")

    print("Training shape:", X_train.shape)

    print("Search method: GridSearchCV")

    print("Optimization metric: Average Precision")

    print("\n========== HYPERPARAMETER SEARCH ==========")

    search = tune_logistic_regression(
        X_train,
        y_train,
    )

    display_search_summary(search)

    results_df = save_search_results(
        search,
        "logistic_regression_tuning.csv",
    )

    print("\n========== TOP FIVE CONFIGURATIONS ==========")

    display_columns = [
        "rank_test_average_precision",
        "param_model__C",
        "param_model__class_weight",
        "mean_test_accuracy",
        "mean_test_precision",
        "mean_test_recall",
        "mean_test_f1",
        "mean_test_roc_auc",
        "mean_test_average_precision",
    ]

    print(
        results_df[display_columns]
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    print("\n========== VALIDATION ==========")

    print(
        "Best estimator available:",
        hasattr(search, "best_estimator_"),
    )

    print(
        "Result rows:",
        len(results_df),
    )

    print(
        "Missing average precision scores:",
        results_df[
            "mean_test_average_precision"
        ].isna().sum(),
    )

    print(
        "Held-out test set used for evaluation:",
        False,
    )

    print(
        "\nLogistic Regression tuning completed successfully."
    )
