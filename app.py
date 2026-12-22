import logging

from services.llm import (
    LLMService,
    LLMServiceError
)


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


def main():

    llm = LLMService()

    try:

        response = llm.generate(
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Explain Retrieval-Augmented "
                        "Generation in two sentences."
                    )
                }
            ],
            instructions=(
                "You are Enterprise AI Copilot."
            )
        )

        print(response.output_text)

    except LLMServiceError as exc:

        print(f"Application error: {exc}")

    finally:

        llm.close()


if __name__ == "__main__":
    main()