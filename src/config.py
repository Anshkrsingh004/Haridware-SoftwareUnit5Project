from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "loan_approval.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MLFLOW_TRACKING_URI = "file:./mlruns"
MODEL_NAME = "LoanApprovalClassifier"
DEFAULT_RANDOM_STATE = 42
