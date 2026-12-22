from openai import OpenAI

from config import LLM_MODEL

from tools.expense_tool import EXPENSE_TOOL
import json

from tools.expense_tool import (
    ExpenseArguments,
    get_employee_expenses
)


client = OpenAI()

messages = [
    {
        "role": "user",
        "content": "How much did Rahul spend on travel?"
    }
]


response = client.responses.create(
    model=LLM_MODEL,

    instructions=(
        "Use the available tool to answer "
        "questions about employee expenses."
    ),

    input=messages,

    tools=[EXPENSE_TOOL],

    reasoning={"effort": "none"},

    store=False
)


messages.extend(response.output)

for item in response.output:

    if item.type != "function_call":
        continue

    if item.name != "get_employee_expenses":
        raise ValueError("Unknown tool requested.")

    args = ExpenseArguments.model_validate_json(
        item.arguments
    )

    result = get_employee_expenses(
        args.employee_name
    )

    messages.append({
        "type": "function_call_output",

        "call_id": item.call_id,

        "output": json.dumps(result)
    })

final_response = client.responses.create(
    model=LLM_MODEL,

    instructions=(
        "Answer using the supplied tool results."
    ),

    input=messages,

    tools=[EXPENSE_TOOL],

    tool_choice="none",

    reasoning={"effort": "none"},

    store=False
)

print(final_response.output_text)