import os

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"

DB_PATH = DATA_DIR / "company.db"

POLICY_DIR = DATA_DIR / "policies"

SCHEMA_PATH = DATA_DIR / "schema.sql"

EVALUATION_PATH = (
    ROOT / "evaluation" / "questions.json"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)