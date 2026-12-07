import pandas as pd


CUTOFF_DATE = pd.Timestamp("2026-03-31")


def build_recharge_features(recharges, cutoff_date=CUTOFF_DATE):
    """
    Build six-month recharge features for each subscriber.

    Returns:
        DataFrame with:
        subscriber_id, n_success_6m, n_failed_6m, recency_days
    """

    cutoff_date = pd.Timestamp(cutoff_date)
    start_date = (
        cutoff_date
        - pd.DateOffset(months=6)
        + pd.Timedelta(days=1)
    )

    data = recharges.copy()

    data["recharge_date"] = pd.to_datetime(
        data["recharge_date"],
        errors="coerce"
    )

    data["amount_inr"] = pd.to_numeric(
        data["amount_inr"],
        errors="coerce"
    )

    window = data[
        (data["recharge_date"] >= start_date)
        & (data["recharge_date"] <= cutoff_date)
    ].copy()

    window["status"] = (
        window["status"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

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

    features = pd.concat(
        [success_counts, failed_counts, last_success],
        axis=1
    ).reset_index()

    features["recency_days"] = (
        cutoff_date - features["last_success_date"]
    ).dt.days

    features = features.drop(columns=["last_success_date"])

    features["n_success_6m"] = (
        features["n_success_6m"].fillna(0).astype(int)
    )

    features["n_failed_6m"] = (
        features["n_failed_6m"].fillna(0).astype(int)
    )

    return features