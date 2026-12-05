
"""Explore the customer churn training dataset."""

from src.churn.data_loader import load_training_data


def explore_data():
    """Display basic information about the training dataset."""

    df = load_training_data()

    print("\n========== FIRST 10 ROWS ==========")

    print(df.drop(columns=["customerID"]).head(10))

    print("\n========== DATASET DIMENSIONS ==========")

    print("Number of rows:", df.shape[0])

    print("Number of columns:", df.shape[1])

    print("\n========== COLUMN NAMES ==========")

    print(df.columns.tolist())

    print("\n========== DATA TYPES ==========")

    print(df.dtypes)


if __name__ == "__main__":
    explore_data()
