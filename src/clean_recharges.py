
from pathlib import Path
import shutil

import pandas as pd


# Resolve the project root regardless of the terminal's current directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

RECHARGES_FILE = RAW_DIR / "recharges.csv"
SUBSCRIBERS_FILE = CLEAN_DIR / "subscribers.csv"
PLANS_FILE = RAW_DIR / "plans.csv"

OUTPUT_FILE = CLEAN_DIR / "recharges.csv"
OUTPUT_PLANS_FILE = CLEAN_DIR / "plans.csv"


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load the raw recharge data and cleaned subscriber data.
    recharges = pd.read_csv(RECHARGES_FILE)
    subscribers = pd.read_csv(SUBSCRIBERS_FILE)

    initial_rows = len(recharges)
    print(f"Initial recharge rows: {initial_rows}")

    # 2. Remove exact duplicate rows.
    duplicate_count = int(recharges.duplicated().sum())
    recharges = recharges.drop_duplicates().copy()

    print(f"Exact duplicate rows removed: {duplicate_count}")
    print(f"Rows after duplicate removal: {len(recharges)}")

    # 3. Remove recharge rows belonging to unknown subscribers.
    valid_subscriber_ids = set(subscribers["subscriber_id"].dropna())

    unknown_mask = ~recharges["subscriber_id"].isin(valid_subscriber_ids)
    unknown_count = int(unknown_mask.sum())

    recharges = recharges.loc[~unknown_mask].copy()

    print(f"Rows with unknown subscribers removed: {unknown_count}")
    print(f"Rows after removing unknown subscribers: {len(recharges)}")

    # 4. Convert amount_inr to numeric.
    # Values that cannot be converted become NaN temporarily.
    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"],
        errors="coerce"
    )

    invalid_amount_mask = recharges["amount_inr"].isna()
    rebuilt_count = int(invalid_amount_mask.sum())

    # Look up each subscriber's monthly recharge amount.
    monthly_recharge_lookup = subscribers.set_index(
        "subscriber_id"
    )["monthly_recharge_inr"]

    recharges.loc[invalid_amount_mask, "amount_inr"] = (
        recharges.loc[invalid_amount_mask, "subscriber_id"]
        .map(monthly_recharge_lookup)
    )

    print(f"Amount values rebuilt: {rebuilt_count}")

    # Check that every invalid amount was successfully rebuilt.
    assert recharges["amount_inr"].notna().all(), (
        "Some recharge amounts could not be converted or rebuilt."
    )

    # 5. Convert status values to lowercase.
    original_status = recharges["status"].astype("string")
    cleaned_status = original_status.str.strip().str.lower()

    status_changed_count = int(
        (original_status != cleaned_status).sum()
    )

    recharges["status"] = cleaned_status

    print(f"Status values changed by lowercase: {status_changed_count}")

    # 6. Parse recharge_date as a date.
    original_dates = recharges["recharge_date"].copy()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    recharge_date_date_type = recharges["recharge_date"].dtype

    print(f"Parsed recharge_date as date successfully: {recharge_date_date_type}")

    # 7. Validate the cleaned recharge data.
    expected_status_counts = {
        "success": 11442,
        "failed": 1422,
        "pending": 121,
    }

    actual_status_counts = (
        recharges["status"].value_counts().to_dict()
    )

    print("\nCleaned status counts:")
    print(recharges["status"].value_counts().sort_index())

    print("\nTotal successful recharge amount:")
    successful_total = recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()

    print(f"INR {successful_total:,.0f}")

    print("\nFinal validation:")
    print(f"Final recharge rows: {len(recharges)}")
    print(f"Amounts rebuilt: {rebuilt_count}")

    assert len(recharges) == 12985, (
        f"Expected 12,985 rows, got {len(recharges)}"
    )

    assert rebuilt_count == 364, (
        f"Expected 364 rebuilt amounts, got {rebuilt_count}"
    )

    assert actual_status_counts == expected_status_counts, (
        f"Unexpected status counts: {actual_status_counts}"
    )

    assert successful_total == 6457573, (
        f"Expected INR 6,457,573, got INR {successful_total}"
    )

    # 8. Save the cleaned recharge data.
    recharges.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved cleaned recharges to: {OUTPUT_FILE}")

    # 9. Copy plans.csv unchanged.
    shutil.copy2(PLANS_FILE, OUTPUT_PLANS_FILE)
    print(f"Copied plans unchanged to: {OUTPUT_PLANS_FILE}")


if __name__ == "__main__":
    main()
