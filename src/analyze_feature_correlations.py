
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

CORRELATION_THRESHOLD = 0.9


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("=" * 65)
print("FEATURE CORRELATION ANALYSIS")
print("=" * 65)

print(f"Total subscribers: {len(df)}")

X = df[FEATURES].copy()

if X.isnull().any().any():
    raise ValueError("Missing values found in correlation features.")

print("\nFeatures analyzed:")
for feature in FEATURES:
    print(f"- {feature}")


# --------------------------------------------------
# Calculate correlation matrix
# --------------------------------------------------

correlation_matrix = X.corr(method="pearson")

print("\nCORRELATION MATRIX")
print("-" * 65)
print(correlation_matrix.round(3).to_string())


# --------------------------------------------------
# Identify highly correlated feature pairs
# --------------------------------------------------

high_correlations = []

for i in range(len(FEATURES)):
    for j in range(i + 1, len(FEATURES)):
        feature_1 = FEATURES[i]
        feature_2 = FEATURES[j]

        correlation = correlation_matrix.loc[feature_1, feature_2]

        if abs(correlation) > CORRELATION_THRESHOLD:
            high_correlations.append({
                "feature_1": feature_1,
                "feature_2": feature_2,
                "correlation": correlation,
            })

high_corr_df = pd.DataFrame(
    high_correlations,
    columns=["feature_1", "feature_2", "correlation"],
)

print(
    f"\nFEATURE PAIRS WITH ABSOLUTE CORRELATION "
    f"> {CORRELATION_THRESHOLD}"
)
print("-" * 65)

if high_corr_df.empty:
    print("No highly correlated feature pairs found.")
else:
    print(high_corr_df.round(3).to_string(index=False))


# --------------------------------------------------
# Save outputs
# --------------------------------------------------

correlation_matrix.to_csv(
    OUTPUT_DIR / "feature_correlation_matrix.csv"
)

high_corr_df.to_csv(
    OUTPUT_DIR / "high_correlation_pairs.csv",
    index=False,
)

print("\nOUTPUT FILES")
print("-" * 65)
print(f"Saved: {OUTPUT_DIR / 'feature_correlation_matrix.csv'}")
print(f"Saved: {OUTPUT_DIR / 'high_correlation_pairs.csv'}")

print("\nCorrelation analysis completed successfully.")
