"""Allowlisted, read-only operations for the synthetic single-tenant demo."""

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Callable

from services.database import connect_readonly
from services.langchain_bridge import ask_request, tool_payload


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict
    handler: Callable

    def schema(self):
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": self.parameters,
                "required": list(self.parameters),
                "additionalProperties": False,
            },
        }


def month_bounds(month):
    if (
        not isinstance(month, str)
        or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", month)
    ):
        raise ValueError("Expected YYYY-MM")

    start = date.fromisoformat(month + "-01")
    end = date(
        start.year + (start.month == 12),
        start.month % 12 + 1,
        1,
    )
    return start.isoformat(), end.isoformat()


def expense_total(db_path, month, category):
    start, end = month_bounds(month)
    if category not in ("travel", "meals", "equipment"):
        raise ValueError("Unknown category")

    with connect_readonly(db_path) as conn:
        row = conn.execute(
            """
            SELECT COALESCE(SUM(amount_inr), 0) AS total,
                   COUNT(*) AS records
            FROM expenses
            WHERE category = ?
              AND expense_date >= ?
              AND expense_date < ?
            """,
            (category, start, end),
        ).fetchone()

    return {
        "month": month,
        "category": category,
        "total_inr": row["total"],
        "record_count": row["records"],
        "source": "company.db:expenses",
    }


def difference(amount_inr, reference_inr):
    # Integer rupees, matching the Module 1.4 schema.
    if any(
        type(number) is not int or not 0 <= number <= 10**12
        for number in (amount_inr, reference_inr)
    ):
        raise ValueError("Expected bounded nonnegative integers")

    return {
        "amount_inr": amount_inr,
        "reference_inr": reference_inr,
        "difference_inr": amount_inr - reference_inr,
        "source": "arithmetic on supplied inputs; not independent evidence",
    }


def make_tools(rag, db_path, *, document=None, policy=None):
    # The default reuses the very same bridge as Module 3.1 lookup_policy.
    # LC demo can inject the original decorated tool via its invoke method.
    def lookup(question):
        if not question.strip():
            raise ValueError("Empty question")
        if policy is not None:
            return policy.invoke({"question": question})

        return tool_payload(
            ask_request(
                rag,
                {"question": question},
                document=document,
            )
        )

    return {
        tool.name: tool
        for tool in (
            ToolSpec(
                "lookup_policy",
                "Lookup company policy rules, not transaction data. "
                "Returns claims with source quotations or insufficient.",
                {
                    "question": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2000,
                    }
                },
                lookup,
            ),
            ToolSpec(
                "monthly_expense_total",
                "Company-wide total of recorded expenses for a category and "
                "calendar month. Not a per-employee total or approval status.",
                {
                    "month": {
                        "type": "string",
                        "pattern": r"^[0-9]{4}-[0-9]{2}$",
                        "maxLength": 7,
                    },
                    "category": {
                        "type": "string",
                        "enum": ["travel", "meals", "equipment"],
                    },
                },
                lambda month, category: expense_total(
                    db_path,
                    month,
                    category,
                ),
            ),
            ToolSpec(
                "difference_inr",
                "Subtract reference_inr from amount_inr. Only arithmetic; "
                "does not validate input provenance.",
                {
                    key: {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 10**12,
                    }
                    for key in ("amount_inr", "reference_inr")
                },
                difference,
            ),
        )
    }


def validate_args(spec, args):
    if not isinstance(args, dict) or set(args) != set(spec.parameters):
        raise ValueError("Invalid argument fields")

    for key, rule in spec.parameters.items():
        value = args[key]
        if rule["type"] == "integer":
            if (
                type(value) is not int
                or not rule["minimum"] <= value <= rule["maximum"]
            ):
                raise ValueError("Invalid integer")
        elif rule["type"] == "string":
            if (
                not isinstance(value, str)
                or not rule.get("minLength", 0)
                <= len(value)
                <= rule.get("maxLength", 2000)
            ):
                raise ValueError("Invalid string")
            if "enum" in rule and value not in rule["enum"]:
                raise ValueError("Invalid option")
            if "pattern" in rule and not re.fullmatch(
                rule["pattern"],
                value,
            ):
                raise ValueError("Invalid format")
        else:
            raise ValueError("Unsupported schema")


def execute_tool(tools, name, args, *, max_chars=8000):
    spec = tools.get(name) if isinstance(name, str) else None
    if spec is None:
        return {"status": "error", "code": "unknown_tool"}

    try:
        validate_args(spec, args)
        result = spec.handler(**args)
        if not isinstance(result, dict):
            raise RuntimeError("Invalid tool response")

        if (
            len(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            > max_chars
        ):
            return {"status": "error", "code": "result_too_large"}

        if name == "lookup_policy" and result.get("status") == "insufficient":
            return {"status": "insufficient", "data": result}
        if name == "lookup_policy" and result.get("status") != "answered":
            return {
                "status": "error",
                "code": "invalid_policy_response",
            }

        return {"status": "ok", "data": result}
    except ValueError:
        return {
            "status": "error",
            "code": "invalid_input_or_result",
        }
    except Exception:
        # No raw exception strings or stack traces in the model context.
        return {"status": "error", "code": "tool_failed"}
