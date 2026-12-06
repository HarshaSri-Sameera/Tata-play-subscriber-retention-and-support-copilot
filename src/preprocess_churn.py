
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from churn_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    create_preprocessor,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "modeling"

TRAIN_PATH = DATA_DIR / "train.csv"
FULL_DATA_PATH = DATA_DIR / "churn_modeling_table.csv"


# ---------------------------------------------------------
# 1. Load training data and full modelling data
# ---------------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
full_df = pd.read_csv(FULL_DATA_PATH)

X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
y_train = train_df[TARGET].copy()

print("Training rows:", len(X_train))
print("Numeric features:", len(NUMERIC_FEATURES))
print("Categorical features:", len(CATEGORICAL_FEATURES))


# ---------------------------------------------------------
# 2. Create and fit the preprocessor on training rows only
# ---------------------------------------------------------

preprocessor = create_preprocessor()

X_train_transformed = preprocessor.fit_transform(X_train)

print("\nPreprocessing completed.")


# ---------------------------------------------------------
# 3. Verify transformed feature count
# ---------------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

print("Transformed shape:", X_train_transformed.shape)
print("Number of output features:", len(feature_names))

assert X_train_transformed.shape[0] == 1440
assert X_train_transformed.shape[1] == 31


# ---------------------------------------------------------
# 4. Extract learned preprocessing statistics
# ---------------------------------------------------------

numeric_pipeline = preprocessor.named_transformers_["numeric"]

imputer = numeric_pipeline.named_steps["imputer"]
scaler = numeric_pipeline.named_steps["scaler"]

age_index = NUMERIC_FEATURES.index("age")
tenure_index = NUMERIC_FEATURES.index("tenure_months")

learned_median_age = imputer.statistics_[age_index]
learned_mean_tenure = scaler.mean_[tenure_index]

full_data_mean_tenure = full_df["tenure_months"].mean()

print("\nLearned preprocessing statistics:")
print(f"Median age learned from training: {learned_median_age:.2f}")
print(f"Training scaler mean tenure:      {learned_mean_tenure:.2f}")
print(f"Full-data mean tenure:             {full_data_mean_tenure:.2f}")


# ---------------------------------------------------------
# 5. Confirm no missing values remain after transformation
# ---------------------------------------------------------

if sparse.issparse(X_train_transformed):
    missing_after_transform = np.isnan(X_train_transformed.data).any()
else:
    missing_after_transform = np.isnan(X_train_transformed).any()

print("\nMissing values after transformation:", missing_after_transform)

assert not missing_after_transform


# ---------------------------------------------------------
# 6. Display transformed feature names
# ---------------------------------------------------------

print("\nTransformed feature names:")
for name in feature_names:
    print(name)

print("\nTask 3 preprocessing checks completed successfully.")
