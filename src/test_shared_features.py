from pathlib import Path

import pandas as pd

from features import build_recharge_features


ROOT = Path(__file__).resolve().parents[1]

RECHARGES_PATH = ROOT / "data" / "clean" / "recharges.csv"
MODELING_PATH = ROOT / "data" / "modeling" / "churn_modeling_table.csv"

recharges = pd.read_csv(RECHARGES_PATH)
existing = pd.read_csv(MODELING_PATH)

new_features = build_recharge_features(recharges)

comparison = existing[
    [
        "subscriber_id",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
    ]
].merge(
    new_features,
    on="subscriber_id",
    how="left",
    suffixes=("_existing", "_new"),
    validate="one_to_one"
)

for column in ["n_success_6m", "n_failed_6m"]:
    comparison[f"{column}_new"] = (
        comparison[f"{column}_new"].fillna(0).astype(int)
    )

for column in ["n_success_6m", "n_failed_6m"]:
    assert (
        comparison[f"{column}_existing"]
        == comparison[f"{column}_new"]
    ).all(), f"Mismatch in {column}"

recency_matches = (
    comparison["recency_days_existing"].isna()
    == comparison["recency_days_new"].isna()
) & (
    comparison["recency_days_existing"].fillna(-1)
    == comparison["recency_days_new"].fillna(-1)
)

assert recency_matches.all(), "Mismatch in recency_days"

print("Shared feature parity test passed.")
print(f"Subscribers checked: {len(comparison)}")
print(
    "Missing recency_days:",
    comparison["recency_days_new"].isna().sum()
)
print("All three recharge features match the Part B modelling table.")