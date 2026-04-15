from __future__ import annotations

from pydantic import BaseModel, Field


class LoanApplicationRequest(BaseModel):
    age: int = Field(ge=18, le=100, description="Applicant age in years")
    annual_income: float = Field(gt=0, description="Annual income in USD")
    credit_score: int = Field(ge=300, le=850, description="Credit score")
    debt_to_income: float = Field(ge=0, le=1, description="Debt-to-income ratio")
    loan_amount: float = Field(gt=0, description="Requested loan amount in USD")
    employment_years: int = Field(ge=0, le=60, description="Years of employment")
    previous_defaults: int = Field(ge=0, le=20, description="Number of previous defaults")


class PredictionResponse(BaseModel):
    approval_status: str
    prediction: int
    probability: float
    model_version: str
