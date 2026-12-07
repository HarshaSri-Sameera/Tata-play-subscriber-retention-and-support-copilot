import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import build_recharge_features


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "data" / "tataplay.db"
PRIORITY_PATH = ROOT / "outputs" / "retention_priority.csv"
SEGMENTS_PATH = ROOT / "outputs" / "segments.csv"
SCORES_PATH = ROOT / "outputs" / "test_scores.csv"
RECHARGES_PATH = ROOT / "data" / "clean" / "recharges.csv"
MODEL_PATH = ROOT / "outputs" / "churn_model.joblib"

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "copilot_subscriber_facts.csv"

CUTOFF_DATE = "2026-03-31"
START_DATE = "2025-10-01"


# ---------------------------------------------------------
# 1. Load the 15 priority subscribers
# ---------------------------------------------------------

priority = pd.read_csv(PRIORITY_PATH)

assert len(priority) == 15
assert priority["subscriber_id"].is_unique

subscriber_ids = priority["subscriber_id"].tolist()

print("Priority subscribers loaded:", len(subscriber_ids))


# ---------------------------------------------------------
# 2. Query subscriber facts and failed recharges from SQLite
# ---------------------------------------------------------

placeholders = ",".join("?" for _ in subscriber_ids)

query = f"""
SELECT
    s.subscriber_id,
    s.tenure_months,
    s.age,
    s.city,
    s.plan_id,
    s.payment_mode,
    s.auto_renew,
    s.add_on_count,
    s.monthly_recharge_inr,
    s.hours_watched_per_week,
    s.hd_hours_per_week,
    s.sports_hours_per_week,
    s.channels_watched,
    s.support_calls_90d,

    SUM(
        CASE
            WHEN LOWER(TRIM(r.status)) = 'failed'
            THEN 1
            ELSE 0
        END
    ) AS n_failed_6m

FROM subscribers s

LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND DATE(r.recharge_date) BETWEEN ? AND ?

WHERE s.subscriber_id IN ({placeholders})

GROUP BY s.subscriber_id
ORDER BY s.subscriber_id
"""

with sqlite3.connect(DB_PATH) as connection:
    subscriber_facts = pd.read_sql_query(
        query,
        connection,
        params=[START_DATE, CUTOFF_DATE] + subscriber_ids
    )

assert len(subscriber_facts) == 15
assert subscriber_facts["subscriber_id"].is_unique

subscriber_facts["n_failed_6m"] = (
    subscriber_facts["n_failed_6m"].fillna(0).astype(int)
)

print("\nSQLite query completed.")
print("Subscribers returned:", len(subscriber_facts))


# ---------------------------------------------------------
# 3. Build the shared recharge features
# ---------------------------------------------------------

recharges = pd.read_csv(RECHARGES_PATH)

recharge_features = build_recharge_features(
    recharges,
    cutoff_date=pd.Timestamp(CUTOFF_DATE)
)

# Rename the shared function's count so it can be compared
# directly with the SQL result.
recharge_features = recharge_features.rename(
    columns={"n_failed_6m": "n_failed_6m_shared"}
)

subscriber_facts = subscriber_facts.merge(
    recharge_features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

subscriber_facts["n_success_6m"] = (
    subscriber_facts["n_success_6m"].fillna(0).astype(int)
)

subscriber_facts["n_failed_6m_shared"] = (
    subscriber_facts["n_failed_6m_shared"].fillna(0).astype(int)
)

assert (
    subscriber_facts["n_failed_6m"]
    == subscriber_facts["n_failed_6m_shared"]
).all(), "SQL and shared failed-recharge counts do not match."

print("Shared recharge features merged and checked.")


# ---------------------------------------------------------
# 4. Add segment assignments
# ---------------------------------------------------------

segments = pd.read_csv(SEGMENTS_PATH)

subscriber_facts = subscriber_facts.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert subscriber_facts["segment_name"].notna().all()


# ---------------------------------------------------------
# 5. Add saved test scores and priority revenue
# ---------------------------------------------------------

scores = pd.read_csv(SCORES_PATH)

subscriber_facts = subscriber_facts.merge(
    scores[["subscriber_id", "churn_probability"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

subscriber_facts = subscriber_facts.merge(
    priority[
        [
            "subscriber_id",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
        ]
    ],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

assert subscriber_facts["churn_probability"].notna().all()
assert subscriber_facts["revenue_at_risk_inr"].notna().all()


# ---------------------------------------------------------
# 6. Save the assembled subscriber facts
# ---------------------------------------------------------

subscriber_facts = subscriber_facts.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).reset_index(drop=True)

subscriber_facts.to_csv(OUTPUT_PATH, index=False)

print("\nCopilot subscriber facts prepared.")
print("Rows:", len(subscriber_facts))
print("Saved:", OUTPUT_PATH)

print("\nPreview:")
print(
    subscriber_facts[
        [
            "subscriber_id",
            "tenure_months",
            "n_failed_6m",
            "n_success_6m",
            "recency_days",
            "segment_name",
            "churn_probability",
            "revenue_at_risk_inr",
        ]
    ].to_string(index=False)
)