"""Create the fixed synthetic dataset.

Use ``--force`` to replace the demo database.
"""

import argparse
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from data_config import DB_PATH, SCHEMA_PATH


DEPARTMENTS = [
    (1, "Engineering"),
    (2, "Sales"),
    (3, "HR"),
    (4, "Finance"),
]

EMPLOYEES = [
    (101, "Rahul", 1),
    (102, "Priya", 2),
    (103, "Amit", 1),
    (104, "Neha", 3),
    (105, "Karan", 4),
    (106, "Meera", 2),
    (107, "Ishaan", 1),
    (108, "Ananya", 4),
]

# Columns: id, employee_id, category, amount_inr, expense_date
EXPENSES = [
    (1, 101, "travel", 20000, "2026-11-03"),
    (2, 101, "travel", 12000, "2026-11-20"),
    (3, 102, "travel", 15000, "2026-11-06"),
    (4, 102, "travel", 13500, "2026-11-21"),
    (5, 103, "travel", 18000, "2026-11-09"),
    (6, 104, "travel", 22000, "2026-11-15"),
    (7, 105, "travel", 25000, "2026-11-30"),
    (8, 106, "travel", 5000, "2026-11-01"),
    (9, 106, "travel", 5000, "2026-11-19"),
    (10, 107, "equipment", 30000, "2026-11-10"),
    (11, 108, "meals", 3000, "2026-11-12"),
    (12, 101, "meals", 4000, "2026-11-22"),
    (13, 101, "travel", 40000, "2026-10-31"),
    (14, 102, "travel", 35000, "2026-12-01"),
    (15, 105, "travel", 2000, "2026-10-15"),
    (16, 107, "equipment", 1000, "2026-12-10"),
]

PRODUCTS = [
    (1, "Analytics Suite"),
    (2, "Data Connector"),
    (3, "AI Assistant"),
    (4, "Support Plan"),
]

# Columns: id, product_id, sale_date, quantity, unit_price_inr
SALES = [
    (1, 1, "2026-09-10", 4, 20000),
    (2, 2, "2026-09-12", 5, 10000),
    (3, 3, "2026-09-18", 2, 30000),
    (4, 4, "2026-09-22", 4, 5000),
    (5, 1, "2026-10-08", 5, 20000),
    (6, 2, "2026-10-12", 6, 10000),
    (7, 3, "2026-10-17", 3, 30000),
    (8, 4, "2026-10-25", 5, 5000),
    (9, 1, "2026-11-06", 6, 20000),
    (10, 2, "2026-11-10", 8, 10000),
    (11, 3, "2026-11-18", 5, 30000),
    (12, 4, "2026-11-28", 6, 5000),
]


def seed_database(path: Path = DB_PATH, *, force: bool = False) -> Path:
    path = Path(path).resolve()

    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists; use --force only for demo data"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    fd, filename = tempfile.mkstemp(suffix=".db", dir=path.parent)
    os.close(fd)
    temp = Path(filename)

    try:
        with closing(sqlite3.connect(temp)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

            # Commit all inserts, or roll back on failure.
            with conn:
                conn.executemany(
                    "INSERT INTO departments VALUES (?, ?)", DEPARTMENTS
                )
                conn.executemany(
                    "INSERT INTO employees VALUES (?, ?, ?)", EMPLOYEES
                )
                conn.executemany(
                    "INSERT INTO expenses VALUES (?, ?, ?, ?, ?)", EXPENSES
                )
                conn.executemany(
                    "INSERT INTO products VALUES (?, ?)", PRODUCTS
                )
                conn.executemany(
                    "INSERT INTO sales VALUES (?, ?, ?, ?, ?)", SALES
                )

            if conn.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("Foreign key check failed")

            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("Integrity check failed")

        if force:
            os.replace(temp, path)
        else:
            # This fails atomically if the target already exists.
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)

    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    print(seed_database(force=args.force))
