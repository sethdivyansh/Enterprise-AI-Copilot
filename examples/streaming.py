from openai import OpenAI

from config import LLM_MODEL, MAX_OUTPUT_TOKENS


client = OpenAI()


def stream_response(question: str):

    with client.responses.create(
        model=LLM_MODEL,
        input=question,
        reasoning={"effort": "none"},
        max_output_tokens=MAX_OUTPUT_TOKENS,
        store=False,
        stream=True
    ) as stream:

        completed = False

        for event in stream:

            if event.type == "response.output_text.delta":

                yield event.delta

            elif event.type == "response.completed":

                completed = True

            elif event.type in (
                "response.failed",
                "response.incomplete",
                "error"
            ):
                raise RuntimeError(
                    f"Streaming failed: {event.type}"
                )

        if not completed:
            raise RuntimeError(
                "Stream ended before completion."
            )


for chunk in stream_response(
    "Explain how a RAG pipeline works."
):
    print(chunk, end="", flush=True)

print()