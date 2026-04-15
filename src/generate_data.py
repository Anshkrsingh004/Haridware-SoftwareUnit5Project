from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import TARGET_COLUMN


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def generate_dataset(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 71, size=rows)
    annual_income = rng.normal(85000, 25000, size=rows).clip(25000, 180000)
    credit_score = rng.normal(680, 70, size=rows).clip(300, 850)
    debt_to_income = rng.uniform(0.05, 0.65, size=rows)
    loan_amount = rng.uniform(1000, 50000, size=rows)
    employment_years = rng.integers(0, 41, size=rows)
    previous_defaults = rng.poisson(0.35, size=rows).clip(0, 4)

    score = (
        0.022 * (credit_score - 650)
        + 0.00002 * (annual_income - 70000)
        + 0.10 * employment_years
        - 2.4 * debt_to_income
        - 0.00003 * loan_amount
        - 1.1 * previous_defaults
        + 0.012 * (age - 40)
        + rng.normal(0, 0.8, size=rows)
    )

    probability = sigmoid(score)
    approved = (probability >= 0.5).astype(int)

    dataset = pd.DataFrame(
        {
            "age": age,
            "annual_income": np.round(annual_income, 2),
            "credit_score": np.round(credit_score, 0).astype(int),
            "debt_to_income": np.round(debt_to_income, 3),
            "loan_amount": np.round(loan_amount, 2),
            "employment_years": employment_years,
            "previous_defaults": previous_defaults,
            TARGET_COLUMN: approved,
        }
    )

    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic loan approval dataset.")
    parser.add_argument("--output", type=Path, required=True, help="Path to the CSV output file.")
    parser.add_argument("--rows", type=int, default=5000, help="Number of rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = generate_dataset(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output, index=False)
    print(f"Saved dataset with {len(dataset)} rows to {args.output}")


if __name__ == "__main__":
    main()
