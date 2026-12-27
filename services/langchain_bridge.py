"""Framework-independent adapters for the existing document-only RAG service."""

from services.rag import HistoryTurn, parse_answer


def ask_request(rag, request, *, document=None):
    """Accept application-controlled history; document scope is fixed by caller."""

    if not isinstance(request, dict) or set(request) - {"question", "history"}:
        raise ValueError("Expected question and optional history only")

    question = request.get("question")
    if (
        not isinstance(question, str)
        or not question.strip()
        or len(question) > 2000
    ):
        raise ValueError("Provide a question of 1–2000 characters")

    history = request.get("history", ())
    if not isinstance(history, (list, tuple)) or not all(
        isinstance(turn, HistoryTurn) for turn in history
    ):
        raise ValueError("History must contain HistoryTurn objects")

    return rag.ask(question, history=history[-3:], document=document)


def hit_records(store, query, *, top_k=5, document=None):
    if (
        not isinstance(query, str)
        or not query.strip()
        or len(query) > 2000
        or top_k < 1
    ):
        raise ValueError("Invalid retrieval request")

    hits = store.search(query, top_k=top_k, document=document)
    records = []

    for hit in hits:
        if document is not None and hit.document != document:
            raise RuntimeError(
                "Retriever returned a passage outside the requested scope"
            )

        records.append(
            {
                "id": str(hit.id),
                "page_content": hit.text,
                "metadata": {
                    "document": hit.document,
                    "page": hit.page,
                    "score": float(hit.score),
                },
            }
        )

    return records


def tool_payload(result):
    """Return only validated claims, citations and stable provenance, not all candidates."""

    return {
        "status": result.status,
        "claims": [
            {
                "text": claim.text,
                "citations": [
                    {
                        "id": citation.source.label,
                        "point_id": citation.source.point_id,
                        "document": citation.source.document,
                        "page": citation.source.page,
                        "quote": citation.quote,
                    }
                    for citation in claim.citations
                ],
            }
            for claim in result.claims
        ],
    }


def validate_structured(answer, evidence):
    """Keep the original semantic business-rule / mechanical citation checks."""
    return parse_answer(answer.model_dump_json(), evidence)
