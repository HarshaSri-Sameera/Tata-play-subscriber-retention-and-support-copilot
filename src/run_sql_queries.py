
from pathlib import Path
import sqlite3

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_FILE = PROJECT_ROOT / "data" / "tataplay.db"
QUERIES_FILE = PROJECT_ROOT / "sql" / "queries.sql"


def main():
    # Read the SQL file.
    sql_text = QUERIES_FILE.read_text(encoding="utf-8")

    # Split the SQL file into individual statements.
    queries = [
        query.strip()
        for query in sql_text.split(";")
        if query.strip()
    ]

    with sqlite3.connect(DATABASE_FILE) as connection:
        for index, query in enumerate(queries, start=1):
            print(f"\nExecuting Q{index}:\n")

            result = pd.read_sql_query(query, connection)
            print(result.to_string(index=False))

            if index == 1:
                print("\nPandas groupby cross-check:")

                subscribers = pd.read_sql_query(
                    "SELECT * FROM subscribers", connection
                )
                recharges = pd.read_sql_query(
                    "SELECT * FROM recharges WHERE status = 'success'",
                    connection
                )
                plans = pd.read_sql_query(
                    "SELECT * FROM plans", connection
                )

                merged = (
                    recharges
                    .merge(subscribers, on="subscriber_id", how="inner")
                    .merge(plans, on="plan_id", how="inner")
                )

                pandas_result = (
                    merged.groupby("plan_name")
                    .agg(
                        total_revenue_inr=("amount_inr", "sum"),
                        average_recharge_inr=("amount_inr", "mean"),
                        distinct_subscribers=("subscriber_id", "nunique")
                    )
                    .reset_index()
                )

                premium = pandas_result[
                    pandas_result["plan_name"] == "Premium"
                ]

                print(premium.to_string(index=False))


if __name__ == "__main__":
    main()
