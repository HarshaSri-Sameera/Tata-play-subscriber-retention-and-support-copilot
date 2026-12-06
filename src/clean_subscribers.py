from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = PROJECT_ROOT / "data" / "raw" / "subscribers.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "clean"
OUTPUT_FILE = OUTPUT_DIR / "subscribers.csv"

def clean_subscribers():
    df = pd.read_csv(RAW_FILE)

    print("Initial rows:", len(df))

    # 1. Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before - len(df)

    # 2. Standardise city names
    city_mapping = {
        "bangalore": "bengaluru",
        "bombay": "mumbai",
        "madras": "chennai",
        "calcutta": "kolkata",
        "new delhi": "delhi",
        "hyd": "hyderabad",
    }

    # Capitalise the standard city names
    city_names = {
        "bengaluru": "Bengaluru",
        "mumbai": "Mumbai",
        "chennai": "Chennai",
        "kolkata": "Kolkata",
        "delhi": "Delhi",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }

    df["city"] = (
        df["city"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(city_mapping)
        .map(city_names)
    )

    # 3. Standardise auto-renew values
    auto_renew_mapping = {
        "y": "yes",
        "n": "no",
    }

    df["auto_renew"] = (
        df["auto_renew"]
        .astype("string")
        .str.strip()
        .str.lower()
        .replace(auto_renew_mapping)
        .map({
            "yes": "Yes",
            "no": "No",
        })
    )

    # 4. Convert invalid ages to missing values
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    invalid_age_mask = ~df["age"].between(10, 100) & df["age"].notna()
    invalid_ages = int(invalid_age_mask.sum())

    df.loc[invalid_age_mask, "age"] = pd.NA

    # 5. Validate the cleaned data
    expected_cities = {
        "Bengaluru", "Mumbai", "Chennai", "Kolkata",
        "Delhi", "Hyderabad", "Pune"
    }

    assert len(df) == 2400, "Unexpected subscriber row count"
    assert set(df["city"].unique()) == expected_cities
    assert set(df["auto_renew"].unique()) == {"Yes", "No"}

    # Calculate churn percentage
    churned_count = int(df["churned"].sum())
    churn_percentage = (churned_count / len(df)) * 100

    # Final reporting
    print("\nCleaning summary")
    print("------------------------------")
    print("Exact duplicate rows removed:", duplicates_removed)
    print("Invalid ages converted to missing:", invalid_ages)
    print("Final rows:", len(df))

    print("\nCity counts:", df["city"].nunique())
    print(df["city"].value_counts().reindex(sorted(expected_cities)))

    print("\nAuto-renew counts:")
    print(df["auto_renew"].value_counts().reindex(["Yes", "No"]))

    print("\nRemaining missing values:")
    print(df[["age", "payment_mode"]].isna().sum())

    print("\nChurned subscribers:", churned_count)
    print(f"Churn percentage: {churn_percentage:.2f}%")

    # Save cleaned data
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    clean_subscribers()