CREATE TABLE departments (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(id)
);
CREATE TABLE expenses (
    id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    category TEXT NOT NULL CHECK(category IN ('travel', 'meals', 'equipment')),
    amount_inr INTEGER NOT NULL CHECK(
        typeof(amount_inr) = 'integer'
        AND amount_inr > 0
    ),
    expense_date TEXT NOT NULL CHECK(
        expense_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
        AND date(expense_date, '+0 days') IS NOT NULL
        AND date(expense_date, '+0 days') = expense_date
    )
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE sales (
    id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(id),
    sale_date TEXT NOT NULL CHECK(
        sale_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'
        AND date(sale_date, '+0 days') IS NOT NULL
        AND date(sale_date, '+0 days') = sale_date
    ),
    quantity INTEGER NOT NULL CHECK(
        typeof(quantity) = 'integer'
        AND quantity > 0
    ),
    unit_price_inr INTEGER NOT NULL CHECK(
        typeof(unit_price_inr) = 'integer'
        AND unit_price_inr > 0
    )
);
CREATE INDEX idx_expenses_employee_date ON expenses(employee_id, expense_date);
CREATE INDEX idx_expenses_category_date ON expenses(category, expense_date);
CREATE INDEX idx_sales_date ON sales(sale_date);
CREATE INDEX idx_sales_product ON sales(product_id);