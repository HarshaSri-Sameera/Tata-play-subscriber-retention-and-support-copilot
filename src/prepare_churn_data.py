
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

SUBSCRIBERS_PATH = ROOT / "data" / "clean" / "subscribers.csv"
RECHARGES_PATH = ROOT / "data" / "clean" / "recharges.csv"

OUTPUT_DIR = ROOT / "data" / "modeling"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CUTOFF_DATE = pd.Timestamp("2026-03-31")
START_DATE = CUTOFF_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)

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

LEAKAGE_FEATURES = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
]

TARGET = "churned"


# ---------------------------------------------------------
# 1. Load cleaned Part A datasets
# ---------------------------------------------------------

subscribers = pd.read_csv(SUBSCRIBERS_PATH)
recharges = pd.read_csv(RECHARGES_PATH)

print("Loaded cleaned datasets:")
print(f"Subscribers: {len(subscribers)}")
print(f"Recharges:   {len(recharges)}")

assert subscribers["subscriber_id"].is_unique
assert TARGET in subscribers.columns


# ---------------------------------------------------------
# 2. Build six-month recharge features
# ---------------------------------------------------------

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

window = recharges[
    (recharges["recharge_date"] >= START_DATE)
    & (recharges["recharge_date"] <= CUTOFF_DATE)
].copy()

window["status"] = window["status"].astype("string").str.strip().str.lower()

successful = window[window["status"] == "success"]
failed = window[window["status"] == "failed"]

success_counts = (
    successful.groupby("subscriber_id")
    .size()
    .rename("n_success_6m")
)

failed_counts = (
    failed.groupby("subscriber_id")
    .size()
    .rename("n_failed_6m")
)

last_success = (
    successful.groupby("subscriber_id")["recharge_date"]
    .max()
    .rename("last_success_date")
)

recharge_features = pd.concat(
    [success_counts, failed_counts, last_success],
    axis=1
).reset_index()

recharge_features["recency_days"] = (
    CUTOFF_DATE - recharge_features["last_success_date"]
).dt.days

recharge_features = recharge_features.drop(
    columns=["last_success_date"]
)

modeling = subscribers.merge(
    recharge_features,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Subscribers with no matching recharge rows get zero counts.
modeling["n_success_6m"] = (
    modeling["n_success_6m"].fillna(0).astype(int)
)

modeling["n_failed_6m"] = (
    modeling["n_failed_6m"].fillna(0).astype(int)
)

# Keep recency_days missing when no successful recharge exists.
modeling["recency_days"] = pd.to_numeric(
    modeling["recency_days"],
    errors="coerce"
)

print("\nRecharge feature checks:")
print("Missing recency_days:", modeling["recency_days"].isna().sum())
print("Expected missing recency_days: 76")

assert len(modeling) == 2400
assert modeling["recency_days"].isna().sum() == 76


# ---------------------------------------------------------
# 3. Prepare target and feature columns
# ---------------------------------------------------------

modeling[TARGET] = pd.to_numeric(
    modeling[TARGET],
    errors="raise"
).astype(int)

X = modeling[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
y = modeling[TARGET].copy()

print("\nClass balance:")
print(y.value_counts().sort_index())
print((y.value_counts(normalize=True).sort_index() * 100).round(2))


# ---------------------------------------------------------
# 4. Split: test first, then train and validation
# ---------------------------------------------------------

X_remaining, X_test, y_remaining, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_validation, y_train, y_validation = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

print("\nSplit sizes:")
print(f"Train:      {len(X_train)} rows, {y_train.sum()} churners")
print(f"Validation: {len(X_validation)} rows, {y_validation.sum()} churners")
print(f"Test:       {len(X_test)} rows, {y_test.sum()} churners")

assert len(X_train) == 1440
assert len(X_validation) == 480
assert len(X_test) == 480

assert y_train.sum() == 308
assert y_validation.sum() == 103
assert y_test.sum() == 103


# ---------------------------------------------------------
# 5. Save modelling table and exact split datasets
# ---------------------------------------------------------

modeling.to_csv(
    OUTPUT_DIR / "churn_modeling_table.csv",
    index=False
)

def save_split(X_part, y_part, filename):
    output = modeling.loc[X_part.index].copy()
    output[TARGET] = y_part
    output.to_csv(OUTPUT_DIR / filename, index=False)


save_split(X_train, y_train, "train.csv")
save_split(X_validation, y_validation, "validation.csv")
save_split(X_test, y_test, "test.csv")

print(f"\nSaved modelling data and splits to: {OUTPUT_DIR}")


# ---------------------------------------------------------
# 6. Leakage experiment
# ---------------------------------------------------------

def make_preprocessor(numeric_columns, categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def run_leakage_experiment(feature_columns, label):
    numeric_columns = [
        column for column in feature_columns
        if column in NUMERIC_FEATURES
        or column == "next_cycle_recharge_inr"
    ]

    categorical_columns = [
        column for column in feature_columns
        if column in CATEGORICAL_FEATURES
        or column == "closure_request_logged"
    ]

    preprocessor = make_preprocessor(
        numeric_columns,
        categorical_columns
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )),
    ])

    model.fit(
        modeling.loc[X_train.index, feature_columns],
        y_train
    )

    predictions = model.predict(
        modeling.loc[X_validation.index, feature_columns]
    )

    accuracy = accuracy_score(y_validation, predictions)
    churn_f1 = f1_score(y_validation, predictions, pos_label=1)

    print(f"\n{label}")
    print(f"Validation accuracy: {accuracy:.3f}")
    print(f"Validation churn F1: {churn_f1:.3f}")

    return accuracy, churn_f1


# Convert the numeric leakage column while preserving blanks as NaN.
modeling["next_cycle_recharge_inr"] = pd.to_numeric(
    modeling["next_cycle_recharge_inr"],
    errors="coerce"
)

features_without_leakage = NUMERIC_FEATURES + CATEGORICAL_FEATURES

features_with_leakage = (
    features_without_leakage + LEAKAGE_FEATURES
)

print("\nLeakage experiment:")

without_leakage = run_leakage_experiment(
    features_without_leakage,
    "WITHOUT leakage columns"
)

with_leakage = run_leakage_experiment(
    features_with_leakage,
    "WITH leakage columns"
)

print("\nLeakage experiment completed.")
