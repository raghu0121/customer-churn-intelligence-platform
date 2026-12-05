
"""Hyperparameter optimization for random forest churn models."""

from sklearn.model_selection import RandomizedSearchCV

from src.churn.config import RANDOM_STATE

from src.churn.data_loader import load_training_data

from src.churn.feature_preparation import (
    separate_features_target,
)

from src.churn.data_split import split_dataset

from src.churn.cross_validation import (
    create_cross_validator,
)

from src.churn.evaluation import create_scoring_metrics

from src.churn.random_forest import (
    create_random_forest_pipeline,
)

from src.churn.hyperparameter_tuning import (
    save_search_results,
    display_search_summary,
)


def create_random_forest_search() -> RandomizedSearchCV:
    """Configure randomized hyperparameter search."""

    pipeline = create_random_forest_pipeline()

    pipeline.set_params(
        model__n_jobs=1
    )

    parameter_distributions = {

        "model__n_estimators": [
            100,
            200,
            300,
        ],

        "model__max_depth": [
            None,
            5,
            10,
            15,
            20,
        ],

        "model__min_samples_split": [
            2,
            5,
            10,
        ],

        "model__min_samples_leaf": [
            1,
            2,
            4,
        ],

        "model__max_features": [
            "sqrt",
            "log2",
        ],

        "model__class_weight": [
            None,
            "balanced",
        ],

        "model__criterion": [
            "gini",
            "entropy",
        ],
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=parameter_distributions,
        n_iter=30,
        scoring=create_scoring_metrics(),
        refit="average_precision",
        cv=create_cross_validator(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
        error_score="raise",
        return_train_score=True,
    )

    return search


def tune_random_forest(
    X_train,
    y_train,
) -> RandomizedSearchCV:

    search = create_random_forest_search()

    search.fit(
        X_train,
        y_train,
    )

    return search


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(
        training_data
    )

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\n========== EXPERIMENT CONFIGURATION ==========")

    print("Model: Random Forest")

    print("Training shape:", X_train.shape)

    print("Search method: RandomizedSearchCV")

    print("Configurations to evaluate:", 30)

    print("Optimization metric: Average Precision")

    print("\n========== HYPERPARAMETER SEARCH ==========")

    search = tune_random_forest(
        X_train,
        y_train,
    )

    display_search_summary(search)

    results_df = save_search_results(
        search,
        "random_forest_tuning.csv",
    )

    print("\n========== TOP FIVE CONFIGURATIONS ==========")

    display_columns = [
        "rank_test_average_precision",
        "param_model__n_estimators",
        "param_model__max_depth",
        "param_model__min_samples_split",
        "param_model__min_samples_leaf",
        "param_model__max_features",
        "param_model__class_weight",
        "param_model__criterion",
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

    print("\n========== OVERFITTING ANALYSIS ==========")

    best_index = search.best_index_

    train_ap = search.cv_results_[
        "mean_train_average_precision"
    ][best_index]

    validation_ap = search.cv_results_[
        "mean_test_average_precision"
    ][best_index]

    print(
        "Mean training average precision:",
        round(train_ap, 4),
    )

    print(
        "Mean validation average precision:",
        round(validation_ap, 4),
    )

    print(
        "Training-validation gap:",
        round(train_ap - validation_ap, 4),
    )

    print("\n========== VALIDATION ==========")

    print(
        "Best estimator available:",
        hasattr(search, "best_estimator_"),
    )

    print("Result rows:", len(results_df))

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
        "\nRandom Forest tuning completed successfully."
    )
