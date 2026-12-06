from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

def audit_dataset(file_name):
    """Display dataset shape, data types, missing values and duplicates."""

    file_path = RAW_DATA_DIR / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    print("\n" + "=" * 70)
    print(f"DATA AUDIT: {file_name}")
    print("=" * 70)

    # Dataset dimensions
    rows, columns = df.shape
    print(f"\nDataset shape: {rows} rows, {columns} columns")

    # Data types
    print("\nColumn & data types:")
    print(df.dtypes.to_string())

    # Missing values
    missing = pd.DataFrame({
        "Missing_count": df.isna().sum(),
        "Missing_percentage": (df.isna().mean() * 100). round(2)
    })

    print("\nMissing audit report:")
    print(missing.to_string())

    # Detailed report
    print(f"\nDetailed audit report of {file_name}")

    # Subscriber distinct checks
    if "subscriber_id" in df.columns and file_name=="subscribers.csv":
        print(f"• Subscribers: {rows} rows")
        print(f"• Exact duplicate rows: {df.duplicated().sum()}")
        print("• Distinct subscriber IDs:", df["subscriber_id"].nunique())
        print("• Blank age:", int(df["age"].isnull().sum()))
        print("• Age values outside 10–100:", ((df["age"] < 10) | (df["age"] > 100)).sum())
        print("• Blank payment_mode:", int(df["payment_mode"].isnull().sum()))
        print("• distinct raw city spellings:", df["city"].nunique())
        print("• distinct raw auto_renew spellings:", df["auto_renew"].nunique())
        print("• blank next_cycle_recharge_inr:", df["next_cycle_recharge_inr"].isna().sum())

    # Recharge distinct checks
    if "recharge_id" in df.columns and file_name=="recharges.csv":
        print(f"• Recharges: {rows} rows")
        print(f"• Exact duplicate rows: {df.duplicated().sum()} rows")
        print(f"• Distinct recharge IDs: {df["recharge_id"].nunique()}")
        numeric = pd.to_numeric(df["amount_inr"], errors="coerce")
        mask = df["amount_inr"].notna() & numeric.isna()
        print(f"• Non-numeric amount_inr values: {mask.sum()}")        
        print(f"• Distinct raw status spellings: {df["status"].nunique()}")

    return df

def main():
    subscribers_df = audit_dataset("subscribers.csv")
    recharges_df = audit_dataset("recharges.csv")

    unmatched_recharges = recharges_df.loc[
        ~recharges_df["subscriber_id"].isin(subscribers_df["subscriber_id"])
    ]
    print(f"• Count of rows whose subscriber_id does not exist in subscribers.csv: {len(unmatched_recharges)}")
    print("• Recharge.csv rows whose subscriber_id does not exist in subscribers.csv:\n")
    print(unmatched_recharges.to_string())

if __name__ == "__main__":
    main()