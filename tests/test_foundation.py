import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
import fitz
from data_config import DB_PATH, POLICY_DIR, EVALUATION_PATH
from scripts.seed_database import seed_database
from services.database import connect_readonly, get_schema

CASES = json.loads(EVALUATION_PATH.read_text())


class FoundationTests(unittest.TestCase):
    def test_row_counts(self):
        with connect_readonly() as c:
            for table, n in [
                ("departments", 4),
                ("employees", 8),
                ("expenses", 16),
                ("products", 4),
                ("sales", 12),
            ]:
                self.assertEqual(
                    c.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], n
                )

    def test_integrity(self):
        with connect_readonly() as c:
            self.assertEqual(c.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(c.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_schema_discovery(self):
        self.assertIn("CREATE TABLE expenses", get_schema())
        self.assertIn("CREATE TABLE sales", get_schema())

    def test_readonly_write_rejected(self):
        with connect_readonly() as c:
            with self.assertRaises(sqlite3.OperationalError):
                c.execute("DELETE FROM expenses")

    def test_sql_ground_truth(self):
        with connect_readonly() as c:
            for case in CASES:
                if "sql" in case:
                    with self.subTest(case=case["id"]):
                        self.assertEqual(
                            [dict(r) for r in c.execute(case["sql"])],
                            case["expected_rows"],
                        )

    def test_travel_boundary_and_exclusions(self):
        with connect_readonly() as c:
            rows = c.execute(
                "SELECT employee_id,SUM(amount_inr) total FROM expenses WHERE category='travel' AND expense_date >= '2026-11-01' AND expense_date < '2026-12-01' GROUP BY employee_id"
            )
            self.assertEqual(
                dict(rows),
                {
                    101: 32000,
                    102: 28500,
                    103: 18000,
                    104: 22000,
                    105: 25000,
                    106: 10000,
                },
            )

    def test_monthly_revenue(self):
        with connect_readonly() as c:
            rows = c.execute(
                "SELECT substr(sale_date,1,7),SUM(quantity*unit_price_inr) FROM sales GROUP BY 1"
            )
            self.assertEqual(
                dict(rows), {"2026-09": 210000, "2026-10": 275000, "2026-11": 380000}
            )

    def test_policy_page_counts(self):
        for name, n in [
            ("Travel_Policy.pdf", 3),
            ("HR_Policy.pdf", 1),
            ("Reimbursement_Policy.pdf", 1),
        ]:
            with fitz.open(POLICY_DIR / name) as doc:
                self.assertEqual(len(doc), n)
                self.assertTrue(all(page.get_text().strip() for page in doc))

    def test_policy_facts(self):
        for name, page, phrase in [
            ("Travel_Policy.pdf", 3, "INR 25,000"),
            ("Travel_Policy.pdf", 2, "does not record receipt or approval status"),
            ("HR_Policy.pdf", 1, "20 days of paid annual leave"),
            ("Reimbursement_Policy.pdf", 1, "30 calendar days"),
        ]:
            with fitz.open(POLICY_DIR / name) as doc:
                self.assertIn(phrase, " ".join(doc[page - 1].get_text().split()))

    def test_citation_pages_exist(self):
        for case in CASES:
            for citation in case.get("citations", []):
                with fitz.open(POLICY_DIR / citation["document"]) as doc:
                    self.assertTrue(1 <= citation["page"] <= len(doc))

    def test_seed_reproducible_and_protects_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.db"
            seed_database(path)
            with self.assertRaises(FileExistsError):
                seed_database(path)
            seed_database(path, force=True)
            with connect_readonly(path) as a, connect_readonly(DB_PATH) as b:
                self.assertEqual(list(a.iterdump()), list(b.iterdump()))

    def test_constraints(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = seed_database(Path(tmp) / "demo.db")
            with closing(sqlite3.connect(path)) as c:
                c.execute("PRAGMA foreign_keys = ON")
                for record in [
                    (999, 999, "travel", 100, "2026-11-01"),
                    (999, 101, "travel", -1, "2026-11-01"),
                    (999, 101, "unknown", 100, "2026-11-01"),
                    (999, 101, "travel", 100, "2026-11-31"),
                ]:
                    with self.assertRaises(sqlite3.IntegrityError):
                        c.execute("INSERT INTO expenses VALUES (?,?,?,?,?)", record)


if __name__ == "__main__":
    unittest.main()
