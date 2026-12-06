
from pathlib import Path

import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load clean subscriber data
# --------------------------------------------------

subscribers = pd.read_csv(DATA_PATH)

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

X = subscribers[CLUSTER_FEATURES].copy()

print("=" * 65)
print("K-MEANS CLUSTERING EVALUATION")
print("=" * 65)

print("Total subscribers:", len(subscribers))
print("Features used:", CLUSTER_FEATURES)
print("Missing values:")
print(X.isnull().sum())


# --------------------------------------------------
# 3. Standardise the clustering features
# --------------------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# --------------------------------------------------
# 4. Evaluate K from 2 to 8
# --------------------------------------------------

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42,
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_

    silhouette = silhouette_score(
        X_scaled,
        cluster_labels,
    )

    results.append({
        "k": k,
        "inertia": inertia,
        "silhouette_score": silhouette,
    })


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("K-MEANS EVALUATION RESULTS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "inertia": "{:.3f}".format,
            "silhouette_score": "{:.3f}".format,
        },
    )
)


# --------------------------------------------------
# 6. Save evaluation results
# --------------------------------------------------

output_path = OUTPUT_DIR / "kmeans_evaluation.csv"

results_df.to_csv(
    output_path,
    index=False,
)

print("\nEvaluation results saved to:")
print(output_path)
