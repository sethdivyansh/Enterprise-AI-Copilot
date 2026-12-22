from typing import Literal

from pydantic import BaseModel


class QueryIntent(BaseModel):

    intent: Literal[
        "DOCUMENT",
        "SQL",
        "BOTH",
        "GENERAL"
    ]

    explanation: str