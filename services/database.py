"""Read-only SQLite access for the demo foundation, not an agent SQL sandbox."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from data_config import DB_PATH


@contextmanager
def connect_readonly(path: Path = DB_PATH):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
    finally:
        conn.close()


def get_schema(path: Path = DB_PATH) -> str:
    with connect_readonly(path) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return "\n\n".join(row["sql"] + ";" for row in rows)
