from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FACTS_PATH = ROOT / "outputs" / "copilot_subscriber_facts.csv"
SCORES_PATH = ROOT / "outputs" / "test_scores.csv"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ---------------------------------------------------------
# 1. Load facts, saved scores and model
# ---------------------------------------------------------

facts = pd.read_csv(FACTS_PATH)
saved_scores = pd.read_csv(SCORES_PATH)
model = joblib.load(MODEL_PATH)

assert len(facts) == 15
assert facts["subscriber_id"].is_unique


# ---------------------------------------------------------
# 2. Prepare model input
# ---------------------------------------------------------

X = facts[FEATURES].copy()

# Preserve missing values as NaN for the pipeline's imputers.
for column in NUMERIC_FEATURES:
    X[column] = pd.to_numeric(X[column], errors="coerce")

for column in CATEGORICAL_FEATURES:
    X[column] = X[column].astype("object")

assert list(X.columns) == FEATURES


# ---------------------------------------------------------
# 3. Recalculate churn probabilities
# ---------------------------------------------------------

facts["recalculated_probability"] = model.predict_proba(X)[:, 1]

comparison = facts[
    ["subscriber_id", "churn_probability", "recalculated_probability"]
].merge(
    saved_scores[["subscriber_id", "churn_probability"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
    suffixes=("_copilot", "_saved")
)

assert comparison["churn_probability_saved"].notna().all()

comparison["absolute_difference"] = (
    comparison["recalculated_probability"]
    - comparison["churn_probability_saved"]
).abs()

print("Probability comparison:")
print(comparison.to_string(index=False))

max_difference = comparison["absolute_difference"].max()

print(f"\nMaximum absolute difference: {max_difference:.12f}")

matches = (
    comparison["recalculated_probability"].round(4)
    == comparison["churn_probability_saved"].round(4)
)

print(f"Matching probabilities to 4 decimals: {matches.sum()} / {len(matches)}")

assert matches.all(), (
    "Recalculated probabilities do not match saved test scores "
    "to four decimal places."
)

print("\nSUCCESS: All 15 probabilities match the saved test scores.")