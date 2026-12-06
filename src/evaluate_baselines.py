
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from churn_preprocessing import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    create_preprocessor,
)


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "modeling"

train_df = pd.read_csv(DATA_DIR / "train.csv")
validation_df = pd.read_csv(DATA_DIR / "validation.csv")

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

X_train = train_df[FEATURES].copy()
y_train = train_df[TARGET].copy()

X_validation = validation_df[FEATURES].copy()
y_validation = validation_df[TARGET].copy()


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def make_pipeline(classifier):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier),
    ])


def evaluate_predictions(y_true, predictions):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
    }


# ---------------------------------------------------------
# 1. Majority-class baseline
# ---------------------------------------------------------

# Always predict class 0: subscriber stays.
baseline_predictions = pd.Series(
    0,
    index=y_validation.index
)

baseline_metrics = evaluate_predictions(
    y_validation,
    baseline_predictions
)

print("\n1. MAJORITY-CLASS BASELINE")
print(f"Validation accuracy: {baseline_metrics['accuracy']:.3f}")
print(f"Churn-class F1:      {baseline_metrics['f1']:.3f}")


# ---------------------------------------------------------
# 2. Logistic Regression
# ---------------------------------------------------------

logistic_model = make_pipeline(
    LogisticRegression(max_iter=1000)
)

logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_validation)

logistic_metrics = evaluate_predictions(
    y_validation,
    logistic_predictions
)

print("\n2. LOGISTIC REGRESSION")
print(f"Validation accuracy:  {logistic_metrics['accuracy']:.3f}")
print(f"Validation precision: {logistic_metrics['precision']:.3f}")
print(f"Validation recall:    {logistic_metrics['recall']:.3f}")
print(f"Validation F1:        {logistic_metrics['f1']:.3f}")


# ---------------------------------------------------------
# 3. Unrestricted Decision Tree
# ---------------------------------------------------------

tree_model = make_pipeline(
    DecisionTreeClassifier(random_state=42)
)

tree_model.fit(X_train, y_train)

tree_train_predictions = tree_model.predict(X_train)
tree_validation_predictions = tree_model.predict(X_validation)

tree_train_accuracy = accuracy_score(
    y_train,
    tree_train_predictions
)

tree_validation_f1 = f1_score(
    y_validation,
    tree_validation_predictions,
    zero_division=0
)

print("\n3. UNRESTRICTED DECISION TREE")
print(f"Training accuracy: {tree_train_accuracy:.3f}")
print(f"Validation F1:     {tree_validation_f1:.3f}")


# ---------------------------------------------------------
# 4. Default Random Forest
# ---------------------------------------------------------

forest_model = make_pipeline(
    RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
)

forest_model.fit(X_train, y_train)

forest_train_predictions = forest_model.predict(X_train)
forest_validation_predictions = forest_model.predict(X_validation)

forest_train_accuracy = accuracy_score(
    y_train,
    forest_train_predictions
)

forest_validation_f1 = f1_score(
    y_validation,
    forest_validation_predictions,
    zero_division=0
)

print("\n4. DEFAULT RANDOM FOREST")
print(f"Training accuracy: {forest_train_accuracy:.3f}")
print(f"Validation F1:     {forest_validation_f1:.3f}")


# ---------------------------------------------------------
# 5. Decision Tree depth sweep: 1 to 10
# ---------------------------------------------------------

depth_results = []

for depth in range(1, 11):
    depth_model = make_pipeline(
        DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        )
    )

    depth_model.fit(X_train, y_train)

    train_predictions = depth_model.predict(X_train)
    validation_predictions = depth_model.predict(X_validation)

    train_accuracy = accuracy_score(
        y_train,
        train_predictions
    )

    validation_f1 = f1_score(
        y_validation,
        validation_predictions,
        zero_division=0
    )

    depth_results.append({
        "max_depth": depth,
        "training_accuracy": train_accuracy,
        "validation_f1": validation_f1,
    })


depth_results_df = pd.DataFrame(depth_results)

print("\n5. DECISION TREE DEPTH SWEEP")
print(
    depth_results_df.to_string(
        index=False,
        formatters={
            "training_accuracy": "{:.3f}".format,
            "validation_f1": "{:.3f}".format,
        }
    )
)

best_depth_row = depth_results_df.loc[
    depth_results_df["validation_f1"].idxmax()
]

print("\nBest validation F1 in depth sweep:")
print(f"Depth: {int(best_depth_row['max_depth'])}")
print(f"Validation F1: {best_depth_row['validation_f1']:.3f}")


# ---------------------------------------------------------
# 6. Save depth sweep results
# ---------------------------------------------------------

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

depth_results_df.to_csv(
    OUTPUT_DIR / "decision_tree_depth_results.csv",
    index=False
)

print("\nSaved depth sweep results to:")
print(OUTPUT_DIR / "decision_tree_depth_results.csv")
