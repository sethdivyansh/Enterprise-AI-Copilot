from pydantic import BaseModel, Field, ConfigDict


class ExpenseArguments(BaseModel):

    model_config = ConfigDict(extra="forbid")

    employee_name: str = Field(
        min_length=1,
        max_length=100
    )


EXPENSE_RECORDS = {
    "rahul": 32000,
    "priya": 28500,
    "amit": 18000,
    "neha": 22000
}

EXPENSE_TOOL = {
    "type": "function",

    "name": "get_employee_expenses",

    "description": (
        "Retrieve an employee's total travel "
        "expenses for November 2026."
    ),

    "parameters": {
        "type": "object",

        "properties": {
            "employee_name": {
                "type": "string",
                "description": "Name of the employee"
            }
        },

        "required": ["employee_name"],

        "additionalProperties": False
    },

    "strict": True
}

def get_employee_expenses(
    employee_name: str
) -> dict:

    name = employee_name.strip().lower()

    if name not in EXPENSE_RECORDS:

        return {
            "found": False,
            "employee": employee_name
        }

    return {
        "found": True,
        "employee": employee_name,
        "period": "November 2026",
        "currency": "INR",
        "total_expenses": EXPENSE_RECORDS[name]
    }