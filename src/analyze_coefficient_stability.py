
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

TARGET = "next_cycle_recharge_inr"
FEATURE_TO_ANALYZE = "hours_watched_per_week"

RIDGE_ALPHA = 30
SUBSAMPLE_FRACTION = 0.8
RANDOM_STATES = range(5)


# --------------------------------------------------
# Load and prepare data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

# Use only non-churned subscribers, consistent with Task 3(b)
active_df = df[df["churned"] == 0].copy()

X = active_df[FEATURES].copy()
y = active_df[TARGET].copy()

if X.isnull().any().any() or y.isnull().any():
    raise ValueError("Missing values found in the modeling data.")

# Reproduce the same training split as Task 3(b)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

print("=" * 70)
print("COEFFICIENT STABILITY ANALYSIS")
print("=" * 70)

print(f"Non-churned subscribers: {len(active_df)}")
print(f"Training rows: {len(X_train)}")
print(f"Feature analyzed: {FEATURE_TO_ANALYZE}")
print(f"Subsample fraction: {SUBSAMPLE_FRACTION}")
print(f"Ridge alpha: {RIDGE_ALPHA}")


# --------------------------------------------------
# Define models
# --------------------------------------------------

models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]),
    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=RIDGE_ALPHA)),
    ]),
}

feature_index = FEATURES.index(FEATURE_TO_ANALYZE)

coefficient_records = []


# --------------------------------------------------
# Fit models on five different subsamples
# --------------------------------------------------

print("\nSUBSAMPLE COEFFICIENTS")
print("-" * 70)

for seed in RANDOM_STATES:

    # Select 80% of the training rows
    X_subsample = X_train.sample(
        frac=SUBSAMPLE_FRACTION,
        random_state=seed,
    )

    y_subsample = y_train.loc[X_subsample.index]

    print(f"\nSubsample random_state={seed}")
    print(f"Rows used: {len(X_subsample)}")

    for model_name, pipeline in models.items():

        pipeline.fit(X_subsample, y_subsample)

        coefficient = pipeline.named_steps["model"].coef_[
            feature_index
        ]

        coefficient_records.append({
            "random_state": seed,
            "model": model_name,
            "coefficient": coefficient,
        })

        print(f"{model_name}: {coefficient:.6f}")


# --------------------------------------------------
# Calculate population standard deviation
# --------------------------------------------------

coefficients_df = pd.DataFrame(coefficient_records)

stability_summary = (
    coefficients_df
    .groupby("model")["coefficient"]
    .agg(
        mean_coefficient="mean",
        coefficient_std=lambda values: np.std(values, ddof=0),
    )
    .reset_index()
)

print("\nCOEFFICIENT STABILITY SUMMARY")
print("-" * 70)
print(stability_summary.round(6).to_string(index=False))


# --------------------------------------------------
# Compare stability
# --------------------------------------------------

linear_std = stability_summary.loc[
    stability_summary["model"] == "Linear Regression",
    "coefficient_std",
].iloc[0]

ridge_std = stability_summary.loc[
    stability_summary["model"] == "Ridge Regression",
    "coefficient_std",
].iloc[0]

print("\nINTERPRETATION")
print("-" * 70)
print(f"Linear Regression coefficient std: {linear_std:.6f}")
print(f"Ridge Regression coefficient std: {ridge_std:.6f}")

if ridge_std < linear_std:
    print(
        "Ridge Regression has lower coefficient variability, "
        "indicating greater stability across the subsamples."
    )
else:
    print(
        "Ridge Regression did not have lower coefficient variability "
        "in this experiment."
    )


# --------------------------------------------------
# Save results
# --------------------------------------------------

coefficients_df.to_csv(
    OUTPUT_DIR / "coefficient_stability_results.csv",
    index=False,
)

stability_summary.to_csv(
    OUTPUT_DIR / "coefficient_stability_summary.csv",
    index=False,
)

print("\nOUTPUT FILES")
print("-" * 70)
print(
    f"Saved: {OUTPUT_DIR / 'coefficient_stability_results.csv'}"
)
print(
    f"Saved: {OUTPUT_DIR / 'coefficient_stability_summary.csv'}"
)

print("\nCoefficient stability analysis completed successfully.")
