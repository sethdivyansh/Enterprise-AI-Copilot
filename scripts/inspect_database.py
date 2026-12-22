from services.database import connect_readonly, get_schema

if __name__ == "__main__":
    print(get_schema())
    with connect_readonly() as conn:
        
        for table in ("departments", "employees", "expenses", "products", "sales"):
            print(table, conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        query = """SELECT e.name, SUM(x.amount_inr) AS total_inr
        FROM expenses x JOIN employees e ON e.id = x.employee_id
        WHERE x.category = ? AND x.expense_date >= ? AND x.expense_date < ?
        GROUP BY e.id, e.name HAVING SUM(x.amount_inr) > ?
        ORDER BY total_inr DESC, e.id"""

        print("November policy violations:")

        for row in conn.execute(query, ("travel", "2026-11-01", "2026-12-01", 25000)):
            print(dict(row))
