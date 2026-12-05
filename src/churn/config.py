
"""Central configuration for the Customer Churn Intelligence Platform."""

from pathlib import Path


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"

DATA_DIR = SRC_DIR / "notebook" / "data"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# Dataset paths
TRAIN_DATA_PATH = DATA_DIR / "clean_train.csv"

PREDICTION_DATA_PATH = DATA_DIR / "Telco-churn-second-2000.xlsx"


# Modern model artifact path
MODEL_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"


# Dataset configuration
TARGET_COLUMN = "Churn"

ID_COLUMN = "customerID"


# Machine learning configuration
RANDOM_STATE = 42

TEST_SIZE = 0.20
