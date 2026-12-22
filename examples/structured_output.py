from openai import OpenAI

from config import LLM_MODEL
from models.schemas import QueryIntent


client = OpenAI()


def classify_query(question: str) -> QueryIntent:

    response = client.responses.parse(
        model=LLM_MODEL,

        instructions="""
        Classify enterprise questions.

        DOCUMENT:
        Questions about company documents or policies.

        SQL:
        Questions about structured business records.

        BOTH:
        Questions requiring both sources.

        GENERAL:
        Questions requiring neither source.
        """,

        input=question,

        text_format=QueryIntent,

        reasoning={"effort": "none"},

        max_output_tokens=500,

        store=False
    )

    result = response.output_parsed

    if response.status != "completed" or result is None:
        raise RuntimeError(
            "No complete structured response received."
        )

    return result


result = classify_query(
    "Which employees violated the travel expense policy?"
)

print(result.model_dump_json(indent=2))

print(result.intent)