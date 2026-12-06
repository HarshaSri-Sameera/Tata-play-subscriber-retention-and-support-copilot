from pathlib import Path

import joblib
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "outputs" / "lasso_spend_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]


# --------------------------------------------------
# Load fitted Lasso pipeline
# --------------------------------------------------

print("=" * 70)
print("LASSO COEFFICIENT ANALYSIS")
print("=" * 70)

pipeline = joblib.load(MODEL_FILE)

lasso_model = pipeline.named_steps["model"]

coefficients = lasso_model.coef_

if len(coefficients) != len(FEATURES):
    raise ValueError("Coefficient count does not match feature count.")


# --------------------------------------------------
# Display coefficients
# --------------------------------------------------

coefficient_df = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": coefficients,
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

coefficient_df = coefficient_df.sort_values(
    "absolute_coefficient",
    ascending=False,
)

print("\nLASSO FEATURE COEFFICIENTS")
print("-" * 70)
print(coefficient_df.round(6).to_string(index=False))


# --------------------------------------------------
# Identify zero coefficients
# --------------------------------------------------

zero_coefficients = coefficient_df[
    coefficient_df["coefficient"] == 0
]

nonzero_coefficients = coefficient_df[
    coefficient_df["coefficient"] != 0
]

print("\nFEATURES WITH ZERO COEFFICIENTS")
print("-" * 70)

if zero_coefficients.empty:
    print("No coefficients were reduced exactly to zero.")
else:
    for feature in zero_coefficients["feature"]:
        print(f"- {feature}")

print("\nFEATURES RETAINED BY LASSO")
print("-" * 70)

for feature in nonzero_coefficients["feature"]:
    print(f"- {feature}")

print("\nSUMMARY")
print("-" * 70)
print(f"Total features: {len(FEATURES)}")
print(f"Zero coefficients: {len(zero_coefficients)}")
print(f"Non-zero coefficients: {len(nonzero_coefficients)}")


# --------------------------------------------------
# Save results
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "lasso_coefficients.csv"

coefficient_df.to_csv(output_file, index=False)

print(f"\nSaved coefficient analysis to: {output_file}")
print("\nLasso coefficient analysis completed successfully.")