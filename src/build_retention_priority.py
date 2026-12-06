from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"

SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
TEST_SCORES_FILE = OUTPUT_DIR / "test_scores.csv"
SEGMENTS_FILE = OUTPUT_DIR / "segments.csv"
RIDGE_MODEL_FILE = OUTPUT_DIR / "ridge_spend_model.joblib"

OUTPUT_FILE = OUTPUT_DIR / "retention_priority.csv"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

OUTPUT_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]

TOP_N = 15


# --------------------------------------------------
# Load inputs
# --------------------------------------------------

print("=" * 70)
print("RETENTION PRIORITY AND REVENUE AT RISK")
print("=" * 70)

subscribers = pd.read_csv(SUBSCRIBERS_FILE)
test_scores = pd.read_csv(TEST_SCORES_FILE)
segments = pd.read_csv(SEGMENTS_FILE)

ridge_model = joblib.load(RIDGE_MODEL_FILE)

print(f"Clean subscribers: {len(subscribers)}")
print(f"Churn test scores: {len(test_scores)}")
print(f"Segment assignments: {len(segments)}")


# --------------------------------------------------
# Validate input data
# --------------------------------------------------

required_score_columns = {
    "subscriber_id",
    "churn_probability",
    "churned",
}

required_segment_columns = {
    "subscriber_id",
    "segment_name",
}

if not required_score_columns.issubset(test_scores.columns):
    raise ValueError("Required columns are missing from test_scores.csv.")

if not required_segment_columns.issubset(segments.columns):
    raise ValueError("Required columns are missing from segments.csv.")

if test_scores["subscriber_id"].duplicated().any():
    raise ValueError("Duplicate subscriber IDs found in test_scores.csv.")

if segments["subscriber_id"].duplicated().any():
    raise ValueError("Duplicate subscriber IDs found in segments.csv.")

if not test_scores["churn_probability"].between(0, 1).all():
    raise ValueError("Churn probabilities must be between 0 and 1.")

missing_features = [
    feature for feature in FEATURES
    if feature not in subscribers.columns
]

if missing_features:
    raise ValueError(
        f"Missing prediction features: {missing_features}"
    )


# --------------------------------------------------
# Retrieve features for the 480 test subscribers
# --------------------------------------------------

test_subscribers = test_scores[["subscriber_id"]].merge(
    subscribers[["subscriber_id"] + FEATURES],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)

if test_subscribers[FEATURES].isnull().any().any():
    raise ValueError(
        "Missing subscriber features found for test subscribers."
    )

if len(test_subscribers) != len(test_scores):
    raise ValueError("Subscriber feature join changed the test row count.")


# --------------------------------------------------
# Predict next-cycle recharge for every test subscriber
# --------------------------------------------------

predicted_recharge = ridge_model.predict(
    test_subscribers[FEATURES]
)

if not np.isfinite(predicted_recharge).all():
    raise ValueError("Non-finite recharge predictions detected.")

test_subscribers["predicted_next_recharge_inr"] = predicted_recharge

print("\nRECHARGE PREDICTION")
print("-" * 70)
print(
    "Predictions generated for all test subscribers, "
    f"including churned subscribers: {len(test_subscribers)}"
)


# --------------------------------------------------
# Combine churn scores, recharge predictions and segments
# --------------------------------------------------

priority = test_scores.merge(
    test_subscribers[
        ["subscriber_id", "predicted_next_recharge_inr"]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)

priority = priority.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one",
)

if priority["segment_name"].isnull().any():
    raise ValueError("Some test subscribers have no segment assignment.")

if priority["predicted_next_recharge_inr"].isnull().any():
    raise ValueError("Some test subscribers have no recharge prediction.")


# --------------------------------------------------
# Calculate revenue at risk
# --------------------------------------------------

priority["revenue_at_risk_inr"] = (
    priority["churn_probability"]
    * priority["predicted_next_recharge_inr"]
)


# --------------------------------------------------
# Select the top 15 subscribers
# --------------------------------------------------

priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False,
).head(TOP_N)

priority = priority[OUTPUT_COLUMNS].copy()

priority.to_csv(OUTPUT_FILE, index=False)


# --------------------------------------------------
# Summary
# --------------------------------------------------

total_revenue_at_risk = priority["revenue_at_risk_inr"].sum()
actually_churned = int(priority["churned"].sum())

print("\nTOP 15 RETENTION PRIORITIES")
print("-" * 70)
print(priority.round(2).to_string(index=False))

print("\nRETENTION PRIORITY SUMMARY")
print("-" * 70)
print(f"Subscribers selected: {len(priority)}")
print(f"Total revenue at risk: INR {total_revenue_at_risk:,.2f}")
print(f"Actually churned subscribers: {actually_churned}")

print("\nOUTPUT")
print("-" * 70)
print(f"Saved: {OUTPUT_FILE}")

print("\nRetention priority analysis completed successfully.")