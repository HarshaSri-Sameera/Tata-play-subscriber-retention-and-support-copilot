
from pathlib import Path
import sqlite3

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
DATABASE_DIR = PROJECT_ROOT / "data"
DATABASE_FILE = DATABASE_DIR / "tataplay.db"


def main():
    # Load the three cleaned CSV files.
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    plans = pd.read_csv(CLEAN_DIR / "plans.csv")

    # Ensure recharge dates and amounts have the correct data types.
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="raise"
    )

    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"],
        errors="raise"
    )

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    # Create or replace the SQLite database tables.
    with sqlite3.connect(DATABASE_FILE) as connection:
        subscribers.to_sql(
            "subscribers",
            connection,
            if_exists="replace",
            index=False
        )

        recharges.to_sql(
            "recharges",
            connection,
            if_exists="replace",
            index=False
        )

        plans.to_sql(
            "plans",
            connection,
            if_exists="replace",
            index=False
        )

        # Verify that all three tables were created.
        cursor = connection.cursor()

        cursor.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name;
        """)

        tables = [row[0] for row in cursor.fetchall()]

        print("Tables created:")
        for table in tables:
            print(f"- {table}")

        expected_tables = {"subscribers", "recharges", "plans"}
        assert set(tables) == expected_tables

        # Verify the row count of each table.
        print("\nDatabase row counts:")

        expected_counts = {
            "subscribers": 2400,
            "recharges": 12985,
            "plans": 6
        }

        for table, expected_count in expected_counts.items():
            cursor.execute(f"SELECT COUNT(*) FROM {table};")
            actual_count = cursor.fetchone()[0]

            print(f"{table}: {actual_count}")

            assert actual_count == expected_count, (
                f"{table}: expected {expected_count}, got {actual_count}"
            )

    print(f"\nDatabase successfully created at: {DATABASE_FILE}")


if __name__ == "__main__":
    main()
