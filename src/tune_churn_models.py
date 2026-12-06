import joblib
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    create_preprocessor,
)


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "modeling"

train_df = pd.read_csv(DATA_DIR / "train.csv")

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()


# --------------------------------------------------
# 2. Cross-validation configuration
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)


# --------------------------------------------------
# 3. Pipeline factory
# --------------------------------------------------

def make_pipeline(classifier):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier),
    ])


# --------------------------------------------------
# 4. Logistic Regression Grid Search
# --------------------------------------------------

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION - GRID SEARCH")
print("=" * 60)

lr_pipeline = make_pipeline(
    LogisticRegression(max_iter=1000)
)

lr_param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_search = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True,
)

lr_search.fit(X_train, y_train)

lr_best_index = lr_search.best_index_

lr_mean_f1 = lr_search.cv_results_[
    "mean_test_score"
][lr_best_index]

lr_std_f1 = lr_search.cv_results_[
    "std_test_score"
][lr_best_index]

print("Parameter combinations:", len(lr_search.cv_results_["params"]))
print("Total CV fits:", len(lr_search.cv_results_["params"]) * cv.get_n_splits())
print("Best parameters:", lr_search.best_params_)
print(f"Best mean CV F1: {lr_mean_f1:.3f}")
print(f"CV F1 standard deviation: {lr_std_f1:.3f}")


# --------------------------------------------------
# 5. Random Forest Grid Search
# --------------------------------------------------

print("\n" + "=" * 60)
print("RANDOM FOREST - GRID SEARCH")
print("=" * 60)

rf_pipeline = make_pipeline(
    RandomForestClassifier(random_state=42)
)

rf_param_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5],
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    refit=True,
)

rf_search.fit(X_train, y_train)

rf_best_index = rf_search.best_index_

rf_mean_f1 = rf_search.cv_results_[
    "mean_test_score"
][rf_best_index]

rf_std_f1 = rf_search.cv_results_[
    "std_test_score"
][rf_best_index]

print("Parameter combinations:", len(rf_search.cv_results_["params"]))
print("Total CV fits:", len(rf_search.cv_results_["params"]) * cv.get_n_splits())
print("Best parameters:", rf_search.best_params_)
print(f"Best mean CV F1: {rf_mean_f1:.3f}")
print(f"CV F1 standard deviation: {rf_std_f1:.3f}")


# --------------------------------------------------
# 6. Model comparison
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "model": "Logistic Regression",
        "best_parameters": lr_search.best_params_,
        "mean_cv_f1": lr_mean_f1,
        "std_cv_f1": lr_std_f1,
    },
    {
        "model": "Random Forest",
        "best_parameters": rf_search.best_params_,
        "mean_cv_f1": rf_mean_f1,
        "std_cv_f1": rf_std_f1,
    },
])

print("\n" + "=" * 60)
print("CROSS-VALIDATION COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

print("\nMore consistent model:")
if lr_std_f1 < rf_std_f1:
    print("Logistic Regression")
elif rf_std_f1 < lr_std_f1:
    print("Random Forest")
else:
    print("Both models have equal CV standard deviation.")



# --------------------------------------------------
# 7. Save tuned models for Task 6
# --------------------------------------------------

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    lr_search.best_estimator_,
    OUTPUT_DIR / "tuned_logistic_regression.joblib",
)

joblib.dump(
    rf_search.best_estimator_,
    OUTPUT_DIR / "tuned_random_forest.joblib",
)

print("\nTuned models saved successfully:")
print(OUTPUT_DIR / "tuned_logistic_regression.joblib")
print(OUTPUT_DIR / "tuned_random_forest.joblib")
