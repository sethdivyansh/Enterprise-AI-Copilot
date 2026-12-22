from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    MAX_OUTPUT_TOKENS
)


client = OpenAI(
    api_key=OPENAI_API_KEY
)


response = client.responses.create(
    model=LLM_MODEL,
    instructions="You are a helpful AI engineering tutor.",
    input="Explain RAG in three sentences.",
    reasoning={"effort": "none"},
    max_output_tokens=MAX_OUTPUT_TOKENS,
    store=False
)


# print(response.model_dump_json(indent=2))
print(response.output_text)