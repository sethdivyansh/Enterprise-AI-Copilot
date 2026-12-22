from openai import OpenAI

from config import LLM_MODEL


client = OpenAI()

history = []

INSTRUCTIONS = """
You are a helpful programming assistant.
Give concise and technically accurate answers.
Answer in at most 50 words.
"""


def chat(question: str) -> str:

    messages = history + [
        {
            "role": "user",
            "content": question
        }
    ]

    response = client.responses.create(
        model=LLM_MODEL,
        instructions=INSTRUCTIONS,
        input=messages,
        reasoning={"effort": "none"},
        max_output_tokens=1000,
        store=False
    )

    if response.status != "completed":
        raise RuntimeError("Response was incomplete.")

    answer = response.output_text

    if not answer:
        raise RuntimeError("No textual answer received.")

    history.extend([
        {
            "role": "user",
            "content": question
        },
        {
            "role": "assistant",
            "content": answer
        }
    ])

    return answer


def main():

    print("Enterprise AI Copilot")
    print("Type 'exit' to quit.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        answer = chat(question)

        print(f"\nCopilot: {answer}\n")


if __name__ == "__main__":
    main()