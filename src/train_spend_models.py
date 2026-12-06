
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

TARGET = "next_cycle_recharge_inr"

ALPHA_VALUES = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]

RANDOM_STATE = 42


# --------------------------------------------------
# Load and filter data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 70)
print("NEXT-CYCLE RECHARGE PREDICTION")
print("=" * 70)

print(f"Total subscribers: {len(df)}")

# Only non-churned subscribers are used for training
active_df = df[df["churned"] == 0].copy()

print(f"Non-churned subscribers: {len(active_df)}")

X = active_df[FEATURES].copy()
y = active_df[TARGET].copy()

if X.isnull().any().any():
    raise ValueError("Missing values found in predictor features.")

if y.isnull().any():
    raise ValueError("Missing values found in target.")

print(f"Number of features: {len(FEATURES)}")


# --------------------------------------------------
# Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
)

print("\nDATA SPLIT")
print("-" * 70)
print(f"Training rows: {len(X_train)}")
print(f"Testing rows: {len(X_test)}")


# --------------------------------------------------
# Helper function for metrics
# --------------------------------------------------

def evaluate_model(name, model, cv_r2):
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    test_r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    return {
        "model": name,
        "best_alpha": None,
        "cv_r2": cv_r2,
        "test_r2": test_r2,
        "mae": mae,
        "rmse": rmse,
    }


# --------------------------------------------------
# 1. Linear Regression
# --------------------------------------------------

print("\n1. LINEAR REGRESSION")
print("-" * 70)

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression()),
])

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2",
)

linear_cv_r2 = linear_cv_scores.mean()

linear_results = evaluate_model(
    "Linear Regression",
    linear_pipeline,
    linear_cv_r2,
)

print(f"Cross-validation R2: {linear_cv_r2:.4f}")
print(f"Test R2: {linear_results['test_r2']:.4f}")
print(f"MAE: {linear_results['mae']:.4f}")
print(f"RMSE: {linear_results['rmse']:.4f}")


# --------------------------------------------------
# 2. Ridge Regression with GridSearchCV
# --------------------------------------------------

print("\n2. RIDGE REGRESSION")
print("-" * 70)

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge()),
])

ridge_grid = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid={
        "model__alpha": ALPHA_VALUES,
    },
    cv=5,
    scoring="r2",
    n_jobs=-1,
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_

ridge_predictions = best_ridge.predict(X_test)

ridge_results = {
    "model": "Ridge Regression",
    "best_alpha": ridge_grid.best_params_["model__alpha"],
    "cv_r2": ridge_grid.best_score_,
    "test_r2": r2_score(y_test, ridge_predictions),
    "mae": mean_absolute_error(y_test, ridge_predictions),
    "rmse": np.sqrt(mean_squared_error(y_test, ridge_predictions)),
}

print(f"Best alpha: {ridge_results['best_alpha']}")
print(f"Best CV R2: {ridge_results['cv_r2']:.4f}")
print(f"Test R2: {ridge_results['test_r2']:.4f}")
print(f"MAE: {ridge_results['mae']:.4f}")
print(f"RMSE: {ridge_results['rmse']:.4f}")


# --------------------------------------------------
# 3. Lasso Regression with GridSearchCV
# --------------------------------------------------

print("\n3. LASSO REGRESSION")
print("-" * 70)

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000)),
])

lasso_grid = GridSearchCV(
    estimator=lasso_pipeline,
    param_grid={
        "model__alpha": ALPHA_VALUES,
    },
    cv=5,
    scoring="r2",
    n_jobs=-1,
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_

lasso_predictions = best_lasso.predict(X_test)

lasso_results = {
    "model": "Lasso Regression",
    "best_alpha": lasso_grid.best_params_["model__alpha"],
    "cv_r2": lasso_grid.best_score_,
    "test_r2": r2_score(y_test, lasso_predictions),
    "mae": mean_absolute_error(y_test, lasso_predictions),
    "rmse": np.sqrt(mean_squared_error(y_test, lasso_predictions)),
}

print(f"Best alpha: {lasso_results['best_alpha']}")
print(f"Best CV R2: {lasso_results['cv_r2']:.4f}")
print(f"Test R2: {lasso_results['test_r2']:.4f}")
print(f"MAE: {lasso_results['mae']:.4f}")
print(f"RMSE: {lasso_results['rmse']:.4f}")


# --------------------------------------------------
# Compare models
# --------------------------------------------------

results = pd.DataFrame([
    linear_results,
    ridge_results,
    lasso_results,
])

print("\nMODEL COMPARISON")
print("-" * 70)
print(results.round(4).to_string(index=False))

results.to_csv(
    OUTPUT_DIR / "spend_model_metrics.csv",
    index=False,
)


# --------------------------------------------------
# Save fitted models
# --------------------------------------------------

joblib.dump(
    best_ridge,
    OUTPUT_DIR / "ridge_spend_model.joblib",
)

joblib.dump(
    best_lasso,
    OUTPUT_DIR / "lasso_spend_model.joblib",
)

print("\nSAVED MODEL ARTIFACTS")
print("-" * 70)
print(f"Metrics: {OUTPUT_DIR / 'spend_model_metrics.csv'}")
print(f"Ridge: {OUTPUT_DIR / 'ridge_spend_model.joblib'}")
print(f"Lasso: {OUTPUT_DIR / 'lasso_spend_model.joblib'}")

print("\nRecharge prediction model training completed successfully.")
