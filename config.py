import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "gpt-6-luna"
)

MAX_OUTPUT_TOKENS = 1000

REQUEST_TIMEOUT = 30.0

if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY is missing."
    )