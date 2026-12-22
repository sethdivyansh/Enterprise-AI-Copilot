import time
import logging

from openai import (
    OpenAI,
    AuthenticationError,
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    APIStatusError
)

from config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    REQUEST_TIMEOUT,
    MAX_OUTPUT_TOKENS
)


logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    pass


class LLMService:

    def __init__(self):

        self.client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=REQUEST_TIMEOUT,
            max_retries=2
        )

        self.model = LLM_MODEL


    def generate(
        self,
        messages,
        instructions: str = "",
        tools=None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS
    ):

        start = time.perf_counter()

        params = {
            "model": self.model,
            "instructions": instructions,
            "input": messages,
            "reasoning": {"effort": "none"},
            "max_output_tokens": max_output_tokens,
            "store": False
        }

        if tools is not None:

            params["tools"] = tools

        try:

            response = self.client.responses.create(
                **params
            )

        except AuthenticationError as exc:

            raise LLMServiceError(
                "Invalid API credentials."
            ) from exc

        except RateLimitError as exc:

            raise LLMServiceError(
                "API rate limit or quota exceeded."
            ) from exc

        except APITimeoutError as exc:

            raise LLMServiceError(
                "LLM request timed out."
            ) from exc

        except APIConnectionError as exc:

            raise LLMServiceError(
                "Could not connect to LLM provider."
            ) from exc

        except APIStatusError as exc:

            raise LLMServiceError(
                f"Provider error: HTTP {exc.status_code}"
            ) from exc

        latency = time.perf_counter() - start

        usage = response.usage

        logger.info(
            "model=%s latency=%.3fs input=%s "
            "output=%s request_id=%s",
            response.model,
            latency,
            usage.input_tokens if usage else None,
            usage.output_tokens if usage else None,
            response._request_id
        )

        if response.status != "completed":

            raise LLMServiceError(
                f"Incomplete response: {response.status}"
            )

        return response


    def close(self):

        self.client.close()