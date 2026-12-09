"""
Generates synthetic FinTech Credit Risk datasets:
1. reference_train.csv & reference_val.csv (Clean baseline distribution)
2. production_drifted_train.csv & production_drifted_val.csv (Shifted production distribution)
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
FEATURES = [
    "credit_utilization",
    "debt_to_income",
    "transaction_velocity_24h",
    "avg_transaction_amount",
    "account_age_months",
    "foreign_tx_ratio",
    "legacy_credit_score",
]
TARGET = "is_high_risk"


def generate_baseline_data(n_samples: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generates pre-drift baseline data where legacy_credit_score is highly predictive."""
    rng = np.random.default_rng(seed)
    credit_utilization = rng.beta(2, 5, n_samples)
    debt_to_income = rng.normal(0.32, 0.10, n_samples).clip(0.05, 0.85)
    transaction_velocity_24h = rng.poisson(3.0, n_samples).astype(float)
    avg_transaction_amount = rng.lognormal(mean=4.0, sigma=0.6, size=n_samples)
    account_age_months = rng.uniform(6, 120, n_samples)
    foreign_tx_ratio = rng.beta(1.5, 15, n_samples)
    legacy_credit_score = rng.normal(680, 55, n_samples).clip(300, 850)

    logit = (
        -1.2
        + 2.2 * credit_utilization
        + 2.8 * (debt_to_income - 0.35)
        - 0.035 * (legacy_credit_score - 650)
        + 0.08 * transaction_velocity_24h
        + rng.normal(0, 0.45, n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    target = (prob > 0.5).astype(int)

    return pd.DataFrame({
        "credit_utilization": credit_utilization,
        "debt_to_income": debt_to_income,
        "transaction_velocity_24h": transaction_velocity_24h,
        "avg_transaction_amount": avg_transaction_amount,
        "account_age_months": account_age_months,
        "foreign_tx_ratio": foreign_tx_ratio,
        "legacy_credit_score": legacy_credit_score,
        TARGET: target,
    })


def generate_drifted_production_data(n_samples: int = 4000, seed: int = 99) -> pd.DataFrame:
    """
    Simulates severe production drift:
    - Covariate shift: transaction_velocity_24h, foreign_tx_ratio, and credit_utilization surge.
    - Concept drift: legacy_credit_score becomes noisy/stale; cross-border velocity drives risk.
    """
    rng = np.random.default_rng(seed)
    credit_utilization = rng.beta(4, 3, n_samples)
    debt_to_income = rng.normal(0.34, 0.11, n_samples).clip(0.05, 0.90)
    transaction_velocity_24h = rng.poisson(7.5, n_samples).astype(float)
    avg_transaction_amount = rng.lognormal(mean=4.1, sigma=0.65, size=n_samples)
    account_age_months = rng.uniform(6, 120, n_samples)
    foreign_tx_ratio = rng.beta(4.0, 8, n_samples)
    legacy_credit_score = rng.normal(615, 75, n_samples).clip(300, 850)

    logit = (
        -2.6
        + 2.5 * credit_utilization
        + 0.28 * transaction_velocity_24h
        + 3.5 * foreign_tx_ratio
        + 0.45 * (transaction_velocity_24h * foreign_tx_ratio)
        + 1.2 * (debt_to_income - 0.35)
        - 0.003 * (legacy_credit_score - 650)
        + rng.normal(0, 0.40, n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    target = (prob > 0.5).astype(int)

    return pd.DataFrame({
        "credit_utilization": credit_utilization,
        "debt_to_income": debt_to_income,
        "transaction_velocity_24h": transaction_velocity_24h,
        "avg_transaction_amount": avg_transaction_amount,
        "account_age_months": account_age_months,
        "foreign_tx_ratio": foreign_tx_ratio,
        "legacy_credit_score": legacy_credit_score,
        TARGET: target,
    })


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    baseline_df = generate_baseline_data(4000, 42)
    ref_train = baseline_df.iloc[:3000].reset_index(drop=True)
    ref_val = baseline_df.iloc[3000:].reset_index(drop=True)

    drifted_df = generate_drifted_production_data(4000, 99)
    prod_train = drifted_df.iloc[:3000].reset_index(drop=True)
    prod_val = drifted_df.iloc[3000:].reset_index(drop=True)

    ref_train.to_csv(DATA_DIR / "reference_train.csv", index=False)
    ref_val.to_csv(DATA_DIR / "reference_val.csv", index=False)
    prod_train.to_csv(DATA_DIR / "production_drifted_train.csv", index=False)
    prod_val.to_csv(DATA_DIR / "production_drifted_val.csv", index=False)

    print("Datasets generated in ./data/:")
    print(f"  - reference_train.csv          ({len(ref_train)} rows, positive rate: {ref_train[TARGET].mean():.2%})")
    print(f"  - reference_val.csv            ({len(ref_val)} rows, positive rate: {ref_val[TARGET].mean():.2%})")
    print(f"  - production_drifted_train.csv ({len(prod_train)} rows, positive rate: {prod_train[TARGET].mean():.2%})")
    print(f"  - production_drifted_val.csv   ({len(prod_val)} rows, positive rate: {prod_val[TARGET].mean():.2%})")


if __name__ == "__main__":
    main()