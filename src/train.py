from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models.signature import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DEFAULT_RANDOM_STATE, MODEL_NAME
from src.data import FEATURE_COLUMNS, TARGET_COLUMN
from src.mlflow_utils import configure_mlflow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the loan approval model.")
    parser.add_argument("--data", type=Path, required=True, help="Path to the training CSV.")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"), help="Path to params.yaml.")
    parser.add_argument("--model-dir", type=Path, default=Path("models"), help="Directory for the saved model.")
    parser.add_argument("--report-dir", type=Path, default=Path("reports"), help="Directory for training reports.")
    return parser.parse_args()


def load_params(params_path: Path) -> dict:
    if params_path.exists():
        with params_path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    return {}


def build_pipeline(max_iter: int, c_value: float, random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), FEATURE_COLUMNS),
        ],
        remainder="drop",
    )

    classifier = LogisticRegression(
        max_iter=max_iter,
        C=c_value,
        random_state=random_state,
        class_weight="balanced",
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    args = parse_args()
    params = load_params(args.params)

    training_params = params.get("training", {})
    mlflow_params = params.get("mlflow", {})

    random_state = int(training_params.get("random_state", DEFAULT_RANDOM_STATE))
    test_size = float(training_params.get("test_size", 0.2))
    max_iter = int(training_params.get("max_iter", 400))
    c_value = float(training_params.get("c", 1.0))
    experiment_name = str(mlflow_params.get("experiment_name", "loan-approval-pipeline"))
    registered_model_name = str(mlflow_params.get("registered_model_name", MODEL_NAME))

    configure_mlflow(experiment_name)

    dataset = pd.read_csv(args.data)
    features = dataset[FEATURE_COLUMNS]
    target = dataset[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    model = build_pipeline(max_iter=max_iter, c_value=c_value, random_state=random_state)
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
    }

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    model_path = args.model_dir / "model.joblib"
    joblib.dump(model, model_path)

    metrics_path = args.report_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    signature = infer_signature(x_train, model.predict(x_train))
    input_example = x_train.head(1)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "model": "logistic_regression",
                "test_size": test_size,
                "random_state": random_state,
                "max_iter": max_iter,
                "c": c_value,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(metrics_path))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
            registered_model_name=registered_model_name,
        )

        run_id = run.info.run_id
        print(f"MLflow run: {run_id}")
        print(f"Registered model: {registered_model_name}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"Saved model to: {model_path}")


if __name__ == "__main__":
    main()
