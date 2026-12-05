
"""Create reproducible stratified training and testing datasets."""

import pandas as pd

from sklearn.model_selection import train_test_split

from src.churn.config import RANDOM_STATE, TEST_SIZE
from src.churn.data_loader import load_training_data
from src.churn.feature_preparation import separate_features_target


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
):
    """Split features and targets while preserving class proportions."""

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def display_split_summary(
    X_train,
    X_test,
    y_train,
    y_test,
):
    """Display dataset dimensions and class distributions."""

    print("\n========== DATASET SHAPES ==========")

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\n========== TRAINING DISTRIBUTION ==========")

    print(y_train.value_counts().sort_index())

    print("\nTraining percentages:")

    print(
        (y_train.value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    print("\n========== TESTING DISTRIBUTION ==========")

    print(y_test.value_counts().sort_index())

    print("\nTesting percentages:")

    print(
        (y_test.value_counts(normalize=True) * 100)
        .sort_index()
        .round(2)
    )

    print("\n========== SPLIT VALIDATION ==========")

    overlap = X_train.index.intersection(X_test.index)

    print("Overlapping row indices:", len(overlap))

    print(
        "Total customers:",
        len(X_train) + len(X_test),
    )

    print(
        "Training features and targets aligned:",
        X_train.index.equals(y_train.index),
    )

    print(
        "Testing features and targets aligned:",
        X_test.index.equals(y_test.index),
    )


if __name__ == "__main__":

    training_data = load_training_data()

    X, y = separate_features_target(training_data)

    X_train, X_test, y_train, y_test = split_dataset(X, y)

    display_split_summary(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\nDataset splitting completed successfully.")
