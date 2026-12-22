import json

from openai import OpenAI
from pydantic import ValidationError

from config import LLM_MODEL

from tools.expense_tool import (
    EXPENSE_TOOL,
    ExpenseArguments,
    get_employee_expenses
)

from tools.policy_tool import (
    POLICY_TOOL,
    get_travel_policy
)


client = OpenAI()

TOOLS = [
    EXPENSE_TOOL,
    POLICY_TOOL
]

MAX_ROUNDS = 5

INSTRUCTIONS = """
You are an enterprise business assistant.

Use the available tools to obtain factual
information about company policies and expenses.

Do not invent business data.

If a question requires multiple sources,
use all necessary tools before answering.
"""


def execute_tool(name: str, arguments: str):

    try:

        if name == "get_employee_expenses":

            args = ExpenseArguments.model_validate_json(
                arguments
            )

            return get_employee_expenses(
                args.employee_name
            )

        if name == "get_travel_policy":

            args = json.loads(arguments)

            if args != {}:
                return {"error": "Expected no arguments"}

            return get_travel_policy()

        return {"error": "Unknown tool"}

    except (ValidationError, ValueError):

        return {"error": "Invalid tool arguments"}


def run_agent(question: str) -> str:

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    total_input_tokens = 0
    total_output_tokens = 0

    for round_number in range(MAX_ROUNDS):

        response = client.responses.create(
            model=LLM_MODEL,
            instructions=INSTRUCTIONS,
            input=messages,
            tools=TOOLS,
            reasoning={"effort": "none"},
            max_output_tokens=1000,
            store=False
        )

        if response.usage is not None:

            total_input_tokens += (
                response.usage.input_tokens
            )

            total_output_tokens += (
                response.usage.output_tokens
            )

        if response.status != "completed":

            raise RuntimeError(
                f"Unexpected status: {response.status}"
            )

        tool_calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        if not tool_calls:

            print(
                "Input tokens:", total_input_tokens
            )

            print(
                "Output tokens:", total_output_tokens
            )

            if not response.output_text:
                raise RuntimeError("No final answer.")

            return response.output_text

        messages.extend(response.output)

        for call in tool_calls:

            print(
                f"[Round {round_number + 1}] "
                f"Executing {call.name}"
            )

            result = execute_tool(
                call.name,
                call.arguments
            )

            messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(result)
            })

    raise RuntimeError(
        "Agent exceeded maximum execution rounds."
    )


if __name__ == "__main__":

    question = (
        "Did Rahul violate the company's "
        "travel expense policy in November?"
    )

    answer = run_agent(question)

    print("\nFinal answer:", answer)