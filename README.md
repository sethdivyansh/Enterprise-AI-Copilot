# Enterprise AI Copilot — Module 1.4 foundation

A fictional single-company dataset for the FDE learning project. All names, amounts and policies are synthetic. This is not a real enterprise policy or production system.

## Install and run

Use Python 3.10+ (tested on the runtime stated in validation.txt). Merge the files into the existing Module 1.3 project without replacing `config.py`, `app.py`, `services/llm.py` or any prior examples. Review conflicts in `services/database.py` and the new data/scripts/tests files before copying. The package also runs on its own, without an LLM API key.

```sh
python3 -m venv .venv  # only if you do not already have one
source .venv/bin/activate  # macOS/Linux
python -m pip install -r requirements-data.txt
python -m scripts.inspect_database
python -m unittest discover -s tests -p 'test_foundation.py' -v
```

The SQLite database and three searchable PDFs are included. The extra requirements only cover PDF generation and extraction; keep the existing provider dependencies from Module 1.3.

To regenerate the demo fixtures (these commands replace the demo database and named policy PDFs; do not use against real data):

```sh
python -m scripts.seed_database --force
python -m scripts.generate_policies
```

Without `--force`, the database script refuses to replace an existing file. Run the commands from the repository root. The PDF generator deliberately overwrites its three demo files. A fixed dataset makes numerical answers and edge cases reproducible; it is not intended to simulate an unbiased real-world distribution.

## Data model

- departments (4) → employees (8) → expenses (16)
- products (4) → sales (12)
- Amounts are whole INR, stored as integers. Production systems normally store minor units (paise) or use fixed-precision decimals and track currencies.
- Dates are ISO YYYY-MM-DD, validated with SQLite CHECK constraints. Foreign keys are enabled per connection.
- Sales revenue = quantity × transaction unit price. No tax, refunds or discounts in this demo.
- Travel policy applies from November 2026; only travel-category expenses in the given calendar month count. Total equal to INR 25,000 is within the monetary limit. Receipts and approval are not recorded, so full compliance cannot be established.

## File responsibilities

`data_config.py` resolves paths relative to the repository, independently of the existing LLM credentials. `data/schema.sql` defines the schema. `scripts/seed_database.py` seeds the data transactionally in a temporary database and publishes the completed file. `scripts/generate_policies.py` generates three text-based policy documents with stable page numbers. `services/database.py` opens read-only connections for trusted queries and discovers the schema. `evaluation/questions.json` contains twelve future end-to-end evaluation cases with expected outcomes and optional reference SQL. `tests/test_foundation.py` checks the actual fixture and reference queries, not the accuracy of an LLM.

## Known ground truth

November travel totals: Rahul 32,000; Priya 28,500; Amit 18,000; Neha 22,000; Karan 25,000; Meera 10,000; Ishaan and Ananya have no November travel entries. Only Rahul and Priya exceed the monetary limit, by INR 7,000 and 3,500 respectively. October/December rows and non-travel expenses deliberately test filtering. November sales revenue is INR 380,000; AI Assistant leads with INR 150,000.

## Scope and next steps

No RAG, embedding calls, LangChain integration, Streamlit UI or LLM-generated SQL execution is implemented here. The read-only helper is NOT a complete SQL sandbox: an agent-facing tool must additionally enforce single-query validation, allowed tables/columns, deny unsafe operations (e.g. ATTACH), resource limits and authorization. Do not feed evaluation answers or reference SQL into the production agent prompts. In the next module, parse PDFs and generate vector embeddings using the policy documents; later use the database service as the foundation for a restricted SQL tool.
