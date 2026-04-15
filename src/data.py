from __future__ import annotations

from dataclasses import dataclass
from typing import List

FEATURE_COLUMNS = [
    "age",
    "annual_income",
    "credit_score",
    "debt_to_income",
    "loan_amount",
    "employment_years",
    "previous_defaults",
]

TARGET_COLUMN = "approved"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    minimum: float
    maximum: float


FEATURE_SPECS: List[FeatureSpec] = [
    FeatureSpec("age", 21, 70),
    FeatureSpec("annual_income", 25000, 180000),
    FeatureSpec("credit_score", 300, 850),
    FeatureSpec("debt_to_income", 0.05, 0.65),
    FeatureSpec("loan_amount", 1000, 50000),
    FeatureSpec("employment_years", 0, 40),
    FeatureSpec("previous_defaults", 0, 4),
]
