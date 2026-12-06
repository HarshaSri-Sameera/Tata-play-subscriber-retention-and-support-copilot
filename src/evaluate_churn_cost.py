
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from churn_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
)


# --------------------------------------------------
# 1. Project paths and data
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "modeling"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

validation_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X_validation = validation_df[FEATURES].copy()
y_validation = validation_df[TARGET].copy()

X_test = test_df[FEATURES].copy()
y_test = test_df[TARGET].copy()


# --------------------------------------------------
# 2. Load tuned models
# --------------------------------------------------

lr_model = joblib.load(
    OUTPUT_DIR / "tuned_logistic_regression.joblib"
)

rf_model = joblib.load(
    OUTPUT_DIR / "tuned_random_forest.joblib"
)

models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model,
}


# --------------------------------------------------
# 3. Business cost function
# --------------------------------------------------

FALSE_NEGATIVE_COST = 1200
FALSE_POSITIVE_COST = 300


def calculate_cost(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    total_cost = (
        FALSE_NEGATIVE_COST * fn
        + FALSE_POSITIVE_COST * fp
    )

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost": total_cost,
    }


# --------------------------------------------------
# 4. Find the best threshold on validation data
# --------------------------------------------------

thresholds = np.round(
    np.arange(0.10, 0.901, 0.05),
    2,
)

selected_thresholds = {}
validation_results = []

print("\n" + "=" * 65)
print("VALIDATION: THRESHOLD SELECTION BY BUSINESS COST")
print("=" * 65)

for model_name, model in models.items():

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    model_threshold_results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = calculate_cost(
            y_validation,
            predictions,
        )

        row = {
            "model": model_name,
            "threshold": threshold,
            **result,
        }

        validation_results.append(row)
        model_threshold_results.append(row)

    # Select the threshold with the minimum validation cost.
    # If costs tie, select the first (lowest) threshold.
    best_result = min(
        model_threshold_results,
        key=lambda result: result["cost"],
    )

    selected_thresholds[model_name] = best_result["threshold"]

    print(f"\n{model_name}")
    print("Best validation threshold:", best_result["threshold"])
    print("Validation TN:", best_result["TN"])
    print("Validation FP:", best_result["FP"])
    print("Validation FN:", best_result["FN"])
    print("Validation TP:", best_result["TP"])
    print("Minimum validation cost: INR", best_result["cost"])


# Save validation threshold results
validation_results_df = pd.DataFrame(validation_results)

validation_results_df.to_csv(
    OUTPUT_DIR / "validation_threshold_costs.csv",
    index=False,
)

print("\nSaved validation threshold results:")
print(OUTPUT_DIR / "validation_threshold_costs.csv")


# --------------------------------------------------
# 5. Evaluate each tuned model ONCE on test data
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL TEST SET EVALUATION")
print("=" * 65)

test_results = []

for model_name, model in models.items():

    threshold = selected_thresholds[model_name]

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result = calculate_cost(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    print(f"\n{model_name}")
    print("Selected validation threshold:", threshold)
    print("Test accuracy:", round(accuracy, 3))
    print("Test precision:", round(precision, 3))
    print("Test recall:", round(recall, 3))
    print("Test F1:", round(f1, 3))

    print("\nConfusion matrix counts:")
    print("TN:", result["TN"])
    print("FP:", result["FP"])
    print("FN:", result["FN"])
    print("TP:", result["TP"])

    print("Total test cost: INR", result["cost"])

    test_results.append({
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        **result,
    })


# --------------------------------------------------
# 6. Compare against reference business policies
# --------------------------------------------------

total_test_churners = int(y_test.sum())
total_test_non_churners = int((y_test == 0).sum())

no_action_cost = (
    FALSE_NEGATIVE_COST * total_test_churners
)

offer_everyone_cost = (
    FALSE_POSITIVE_COST * total_test_non_churners
)

print("\n" + "=" * 65)
print("REFERENCE BUSINESS POLICIES")
print("=" * 65)

print("Test churners:", total_test_churners)
print("Test non-churners:", total_test_non_churners)
print("No-action policy cost: INR", no_action_cost)
print("Offer-everyone policy cost: INR", offer_everyone_cost)


# --------------------------------------------------
# 7. Save test metrics
# --------------------------------------------------

test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "churn_test_model_comparison.csv",
    index=False,
)

print("\nSaved test model comparison:")
print(OUTPUT_DIR / "churn_test_model_comparison.csv")


# --------------------------------------------------
# 8. Check assignment performance bars
# --------------------------------------------------

print("\n" + "=" * 65)
print("ASSIGNMENT TEST PERFORMANCE CHECK")
print("=" * 65)

for result in test_results:

    passed = (
        result["cost"] <= 74160
        and result["recall"] >= 0.55
        and result["f1"] >= 0.50
    )

    print(
        result["model"],
        "->",
        "PASS" if passed else "DOES NOT PASS",
    )

print(
    "\nNote: Select the final model using validation cost, "
    "not test performance."
)
