
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]

N_CLUSTERS = 4
RANDOM_STATE = 42

# Hypothetical new subscriber
NEW_SUBSCRIBER = pd.DataFrame(
    [{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520,
    }]
)


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 65)
print("CUSTOMER SEGMENT PROFILING")
print("=" * 65)

print(f"Total subscribers: {len(df)}")
print(f"Number of clusters: {N_CLUSTERS}")

X = df[CLUSTER_FEATURES].copy()

if X.isnull().any().any():
    raise ValueError("Missing values found in clustering features.")

if "churned" not in df.columns:
    raise ValueError("The churned column is missing from the input data.")


# --------------------------------------------------
# Standardize and fit K-means
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    n_init=10,
    random_state=RANDOM_STATE,
)

df["segment_id"] = kmeans.fit_predict(X_scaled)


# --------------------------------------------------
# Profile clusters
# Churn is used only for profiling, not clustering.
# --------------------------------------------------

profile = (
    df.groupby("segment_id")
    .agg(
        subscriber_count=("subscriber_id", "count"),
        mean_tenure_months=("tenure_months", "mean"),
        mean_hours_watched_per_week=("hours_watched_per_week", "mean"),
        mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    .reset_index()
)

profile["churn_rate_pct"] = profile["churn_rate"] * 100

# Business labels required by the assignment
premium_id = int(
    profile.loc[
        profile["mean_monthly_recharge_inr"].idxmax(),
        "segment_id",
    ]
)

at_risk_id = int(
    profile.loc[
        profile["churn_rate"].idxmax(),
        "segment_id",
    ]
)

if premium_id == at_risk_id:
    raise ValueError(
        "The highest-recharge and highest-churn clusters are the same. "
        "Inspect the profile before assigning distinct business labels."
    )

# Temporary descriptive labels for the other clusters.
# We will refine these after reviewing the actual profile output.
segment_names = {}

for segment_id in profile["segment_id"]:
    segment_id = int(segment_id)

    if segment_id == premium_id:
        segment_names[segment_id] = "Premium"
    elif segment_id == at_risk_id:
        segment_names[segment_id] = "At-Risk"
    else:
        segment_names[segment_id] = f"Core Segment {segment_id}"

df["segment_name"] = df["segment_id"].map(segment_names)

profile["segment_name"] = profile["segment_id"].map(segment_names)

# Display business profile
display_columns = [
    "segment_id",
    "segment_name",
    "subscriber_count",
    "mean_tenure_months",
    "mean_hours_watched_per_week",
    "mean_monthly_recharge_inr",
    "churn_rate_pct",
]

print("\nCLUSTER PROFILES")
print("-" * 65)

print(
    profile[display_columns]
    .round(2)
    .to_string(index=False)
)

print("\nBUSINESS INTERPRETATION")
print("-" * 65)

for _, row in profile.iterrows():
    name = row["segment_name"]

    if name == "Premium":
        action = (
            "Protect high-value subscribers with loyalty benefits, "
            "exclusive offers, and personalized engagement."
        )
    elif name == "At-Risk":
        action = (
            "Prioritize retention outreach, investigate service issues, "
            "and offer targeted renewal incentives."
        )
    else:
        action = (
            "Encourage engagement and monitor recharge and viewing "
            "patterns to identify opportunities for growth."
        )

    print(f"\n{name} (Cluster {int(row['segment_id'])})")
    print(f"Action: {action}")


# --------------------------------------------------
# Assign and save subscriber segments
# --------------------------------------------------

segments = df[
    ["subscriber_id", "segment_id", "segment_name"]
].copy()

segments.to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False,
)

profile.to_csv(
    OUTPUT_DIR / "segment_profiles.csv",
    index=False,
)

joblib.dump(
    {
        "scaler": scaler,
        "kmeans": kmeans,
        "features": CLUSTER_FEATURES,
        "segment_names": segment_names,
    },
    OUTPUT_DIR / "segment_model.joblib",
)

print("\nSEGMENT OUTPUTS")
print("-" * 65)
print(f"Saved: {OUTPUT_DIR / 'segments.csv'}")
print(f"Saved: {OUTPUT_DIR / 'segment_profiles.csv'}")
print(f"Saved: {OUTPUT_DIR / 'segment_model.joblib'}")


# --------------------------------------------------
# Predict segment for a hypothetical new subscriber
# --------------------------------------------------

print("\nNEW SUBSCRIBER SEGMENT ASSIGNMENT")
print("-" * 65)

new_scaled = scaler.transform(NEW_SUBSCRIBER[CLUSTER_FEATURES])

distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1,
)

predicted_cluster = int(kmeans.predict(new_scaled)[0])
nearest_cluster = int(np.argmin(distances))

distance_results = pd.DataFrame({
    "segment_id": range(N_CLUSTERS),
    "segment_name": [
        segment_names[i] for i in range(N_CLUSTERS)
    ],
    "distance_to_centroid": distances,
}).sort_values("distance_to_centroid")

print("Subscriber details:")
print(NEW_SUBSCRIBER.to_string(index=False))

print("\nDistances to cluster centroids:")
print(distance_results.round(4).to_string(index=False))

print(f"\nNearest centroid cluster: {nearest_cluster}")
print(f"kmeans.predict() cluster: {predicted_cluster}")
print(f"Assigned segment: {segment_names[predicted_cluster]}")

assert nearest_cluster == predicted_cluster, (
    "Nearest-centroid calculation and kmeans.predict() disagree."
)

print("\nVerification passed: nearest centroid matches kmeans.predict().")
