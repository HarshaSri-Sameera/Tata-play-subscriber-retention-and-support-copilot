
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
)


# --------------------------------------------------
# 1. Project paths and datasets
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "modeling"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].copy()


# --------------------------------------------------
# 2. Load tuned models from Task 5
# --------------------------------------------------

lr_model = joblib.load(
    OUTPUT_DIR / "tuned_logistic_regression.joblib"
)

rf_model = joblib.load(
    OUTPUT_DIR / "tuned_random_forest.joblib"
)


# --------------------------------------------------
# 3. Random Forest feature importance
# --------------------------------------------------

print("\n" + "=" * 65)
print("TOP 5 RANDOM FOREST FEATURE IMPORTANCES")
print("=" * 65)

rf_preprocessor = rf_model.named_steps["preprocessor"]
rf_classifier = rf_model.named_steps["classifier"]

feature_names = rf_preprocessor.get_feature_names_out()
importances = rf_classifier.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances,
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False,
).reset_index(drop=True)

top_5_features = importance_df.head(5)

print(top_5_features.to_string(index=False))


# --------------------------------------------------
# 4. Logistic Regression coefficient interpretation
# --------------------------------------------------

print("\n" + "=" * 65)
print("LOGISTIC REGRESSION COEFFICIENT INTERPRETATION")
print("=" * 65)

lr_preprocessor = lr_model.named_steps["preprocessor"]
lr_classifier = lr_model.named_steps["classifier"]

lr_feature_names = lr_preprocessor.get_feature_names_out()
lr_coefficients = lr_classifier.coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients,
})

# Select the three largest coefficients by absolute magnitude.
top_3_coefficients = (
    coefficient_df
    .assign(abs_coefficient=lambda df: df["coefficient"].abs())
    .sort_values("abs_coefficient", ascending=False)
    .head(3)
)

for _, row in top_3_coefficients.iterrows():

    direction = (
        "Positive"
        if row["coefficient"] > 0
        else "Negative"
        if row["coefficient"] < 0
        else "Zero"
    )

    interpretation = (
        "Increases the model's estimated churn tendency"
        if row["coefficient"] > 0
        else "Decreases the model's estimated churn tendency"
        if row["coefficient"] < 0
        else "Has no directional effect on the model's churn estimate"
    )

    print(
        f"{row['feature']}: "
        f"{row['coefficient']:.6f} "
        f"({direction}) — {interpretation}"
    )


# --------------------------------------------------
# 5. Save selected Random Forest model
# --------------------------------------------------

print("\n" + "=" * 65)
print("SAVING SELECTED RANDOM FOREST MODEL")
print("=" * 65)

selected_model_path = OUTPUT_DIR / "churn_model.joblib"

joblib.dump(
    rf_model,
    selected_model_path,
)

print("Selected model saved to:")
print(selected_model_path)


# --------------------------------------------------
# 6. Reload model and verify identical predictions
# --------------------------------------------------

print("\n" + "=" * 65)
print("MODEL RELOAD VERIFICATION")
print("=" * 65)

reloaded_model = joblib.load(selected_model_path)

original_probabilities = rf_model.predict_proba(X_test)[:, 1]
reloaded_probabilities = reloaded_model.predict_proba(X_test)[:, 1]

probabilities_match = np.allclose(
    original_probabilities,
    reloaded_probabilities,
    rtol=0,
    atol=1e-12,
)

original_predictions = (
    original_probabilities >= 0.30
).astype(int)

reloaded_predictions = (
    reloaded_probabilities >= 0.30
).astype(int)

predictions_match = np.array_equal(
    original_predictions,
    reloaded_predictions,
)

print("Probability predictions identical:", probabilities_match)
print("Threshold predictions identical:", predictions_match)

assert probabilities_match, "Reloaded probabilities do not match!"
assert predictions_match, "Reloaded class predictions do not match!"

print("Model reload verification passed.")


# --------------------------------------------------
# 7. Generate test_scores.csv
# --------------------------------------------------

print("\n" + "=" * 65)
print("GENERATING TEST SCORES")
print("=" * 65)

if "subscriber_id" not in test_df.columns:
    raise KeyError(
        "subscriber_id is missing from test.csv. "
        "Check that the subscriber identifier was retained "
        "when creating the train, validation and test splits."
    )

test_scores = pd.DataFrame({
    "subscriber_id": test_df["subscriber_id"],
    "churn_probability": reloaded_probabilities,
    "churned": y_test,
})

test_scores_path = OUTPUT_DIR / "test_scores.csv"

test_scores.to_csv(
    test_scores_path,
    index=False,
)

print("Test score file saved to:")
print(test_scores_path)

print("Number of rows:", len(test_scores))
print("Columns:", list(test_scores.columns))

assert len(test_scores) == 480, (
    f"Expected 480 test rows, found {len(test_scores)}"
)

assert list(test_scores.columns) == [
    "subscriber_id",
    "churn_probability",
    "churned",
]

print("\nTask 7 completed successfully.")
