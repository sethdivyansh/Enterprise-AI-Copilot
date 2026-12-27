"""LangChain v1 adapters; no changes to Modules 1.3–2.5."""

from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from services.langchain_bridge import (
    ask_request,
    hit_records,
    tool_payload,
    validate_structured,
)
from services.rag import ANSWER_INSTRUCTIONS, encode_json


class ExistingRetriever(BaseRetriever):
    """Expose existing Qdrant or AdvancedRetriever via the Document contract."""

    store: Any
    top_k: int = Field(default=5, ge=1)
    document: str | None = None
    query_validator: Any = None

    def _get_relevant_documents(self, query: str, *, run_manager):
        if self.query_validator is not None:
            self.query_validator(query)

        return [
            Document(**record)
            for record in hit_records(
                self.store,
                query,
                top_k=self.top_k,
                document=self.document,
            )
        ]


def make_rag_chain(rag, *, document=None):
    """Entire established RAGService becomes one runnable (not a second RAG pipeline)."""

    return RunnableLambda(
        lambda request: ask_request(
            rag,
            request,
            document=document,
        )
    )


class PolicyInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Standalone company policy question",
    )


def make_policy_tool(rag, *, document=None):
    chain = make_rag_chain(rag, document=document)

    @tool("lookup_policy", args_schema=PolicyInput)
    def lookup_policy(question: str) -> dict:
        """Answer a standalone company policy question with verified source IDs and quotations, or abstain. Not for employee transactions."""
        return tool_payload(chain.invoke({"question": question}))

    return lookup_policy


class CitationDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    quote: str


class ClaimDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[CitationDraft]


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient"]
    claims: list[ClaimDraft]


def make_structured_answer_chain(model):
    """Optional generation-only experiment; uses preassembled Evidence from Module 2.4.
    Returns (status, claims); does not replace RAGService or its usage accounting.
    """

    prompt = ChatPromptTemplate.from_messages(
        [
            SystemMessage(content=ANSWER_INSTRUCTIONS),
            ("human", "{payload}"),
        ]
    )
    generation = (
        prompt
        | model.with_structured_output(
            AnswerDraft,
            method="json_schema",
            strict=True,
        )
    )

    def answer(request):
        evidence = request["evidence"]
        if not evidence:
            return "insufficient", ()

        raw = generation.invoke(
            {
                "payload": encode_json(
                    {
                        "question": request["question"],
                        "evidence": [
                            evidence_item.prompt_record()
                            for evidence_item in evidence
                        ],
                    }
                )
            }
        )
        if not isinstance(raw, AnswerDraft):
            raise ValueError("Missing structured answer")

        return validate_structured(raw, evidence)

    return RunnableLambda(answer)
