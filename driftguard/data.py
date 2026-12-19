"""Synthetic loan application stream with controllable drift.

The stream imitates a small lender's monthly applications. Each month is a
batch. Scenarios inject the three kinds of drift that hurt credit models:

* covariate drift: the inputs change (for example income inflation),
* prior drift: the share of defaulters changes,
* concept drift: the link between inputs and default changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["income", "loan_amount", "age", "tenure_months", "debt_to_income"]
CATEGORICAL_FEATURES = ["employment_type", "collateral_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "defaulted"

EMPLOYMENT = ["civil_servant", "private", "self_employed", "student"]
COLLATERAL = ["vehicle", "electronics", "property", "none"]


@dataclass(frozen=True)
class Scenario:
    """How drift grows over the months of a stream."""

    name: str
    description: str
    drift_start: int  # first drifted month (0 based)
    income_shift: float = 0.0  # multiplicative growth per drifted month
    student_share: float = 0.0  # share of students reached by the last month
    concept_strength: float = 0.0  # how strongly the default rule changes
    sudden: bool = False  # jump straight to full drift instead of ramping


SCENARIOS: dict[str, Scenario] = {
    "stable": Scenario("stable", "No drift. Every month follows the training distribution.", drift_start=99),
    "covariate": Scenario(
        "covariate",
        "Gradual income inflation from month 6: nominal incomes and loan sizes grow each month.",
        drift_start=6,
        income_shift=0.06,
    ),
    "segment": Scenario(
        "segment",
        "Sudden new segment in month 6: a guarantor backed student loan product launches and students default by different rules.",
        drift_start=6,
        student_share=0.45,
        sudden=True,
    ),
    "concept": Scenario(
        "concept",
        "Concept drift from month 6: a salary arrears shock makes civil servants risky while debt to income matters less.",
        drift_start=6,
        concept_strength=1.0,
    ),
}


def _progress(month: int, scenario: Scenario, months: int) -> float:
    """Return drift intensity in [0, 1] for a month."""
    if month < scenario.drift_start:
        return 0.0
    if scenario.sudden:
        return 1.0
    span = max(months - scenario.drift_start, 1)
    return min((month - scenario.drift_start + 1) / span, 1.0)


def generate_batch(n: int, rng: np.random.Generator, month: int = 0,
                   scenario: Scenario = SCENARIOS["stable"], months: int = 12) -> pd.DataFrame:
    """Generate one month of loan applications."""
    p = _progress(month, scenario, months)

    student_p = 0.05 + scenario.student_share * p
    other = (1 - student_p) / 3
    employment = rng.choice(EMPLOYMENT, size=n, p=[other, other, other, student_p])

    inflation = (1 + scenario.income_shift) ** (max(month - scenario.drift_start + 1, 0) if p > 0 else 0)
    base_income = rng.lognormal(mean=6.2, sigma=0.45, size=n)  # monthly income in USD
    income = np.where(employment == "student", base_income * 0.35, base_income) * inflation

    loan_amount = income * rng.uniform(0.5, 3.0, size=n)
    age = np.clip(rng.normal(36, 10, size=n), 18, 70)
    age = np.where(employment == "student", np.clip(rng.normal(22, 2.5, size=n), 18, 35), age)
    tenure = np.clip(rng.gamma(2.0, 24, size=n), 0, 480)
    tenure = np.where(employment == "student", 0, tenure)
    other_debt = income * rng.beta(2, 5, size=n)
    dti = np.clip((other_debt + loan_amount / 12) / income, 0, 3)
    collateral = rng.choice(COLLATERAL, size=n, p=[0.35, 0.3, 0.15, 0.2])

    # Default model before drift.
    c = scenario.concept_strength * p
    logit = (
        -1.6
        + (2.8 - 1.8 * c) * (dti - 0.6)
        - 0.03 * (tenure / 12)
        - 0.035 * (age - 36)
        + (1.4 - 1.2 * c) * (collateral == "none")
        + (0.7 - 1.2 * c) * (employment == "self_employed")
        + (-1.0 + 2.6 * c) * (employment == "civil_servant")  # salary arrears shock
        + 0.5 * (employment == "student")
    )
    # A new student product backed by parental guarantors: once the segment
    # grows, students' risk no longer follows debt to income at all.
    if scenario.student_share > 0 and p > 0:
        student_logit = -1.8 + 1.5 * (collateral == "none") - 0.4 * (dti - 0.6)
        logit = np.where(employment == "student", student_logit, logit)
    prob = 1 / (1 + np.exp(-logit))
    defaulted = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "month": month,
        "income": income.round(2),
        "loan_amount": loan_amount.round(2),
        "age": age.round(0),
        "tenure_months": tenure.round(0),
        "debt_to_income": dti.round(4),
        "employment_type": employment,
        "collateral_type": collateral,
        TARGET: defaulted,
    })


def generate_stream(scenario: str | Scenario = "stable", months: int = 12, batch_size: int = 1500,
                    seed: int = 7) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Return a reference (training) set and a list of monthly production batches."""
    sc = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    rng = np.random.default_rng(seed)
    reference = pd.concat(
        [generate_batch(batch_size, rng, month=-1, scenario=SCENARIOS["stable"], months=months) for _ in range(3)],
        ignore_index=True,
    )
    batches = [generate_batch(batch_size, rng, month=m, scenario=sc, months=months) for m in range(months)]
    return reference, batches
