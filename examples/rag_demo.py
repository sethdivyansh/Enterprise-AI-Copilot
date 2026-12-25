import argparse
from contextlib import contextmanager

from services.rag import (
    HistoryTurn,
    RAGService,
    minilm_query_validator,
)


def add_options(parser):
    """Register command-line options for the RAG demo."""
    parser.add_argument("--size", type=int, default=160)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--revision-tag", default="default")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--max-chars", type=int, default=6000)


@contextmanager
def open_rag(args):
    """Initialize the RAG dependencies and manage their lifetimes."""
    from services.chunk_store import ChunkQdrantStore
    from services.chunking import TokenChunker
    from services.embeddings import EmbeddingService
    from services.llm import LLMService

    embedder = EmbeddingService()
    chunker = TokenChunker(
        embedder.model.tokenizer,
        embedder.model.max_seq_length,
        size=args.size,
        overlap=args.overlap,
    )
    store = ChunkQdrantStore(
        embedder,
        chunker,
        revision_tag=args.revision_tag,
    )

    try:
        # Avoid accidentally querying a newly created, empty collection.
        if (
            not store.client.collection_exists(store.collection)
            or not store.count()
        ):
            raise RuntimeError(
                "No indexed chunks for this configuration; "
                "run Module 2.3 --index first."
            )

        store._check_schema()
        llm = LLMService()

        try:
            yield RAGService(
                store,
                llm,
                top_k=args.top_k,
                min_score=args.min_score,
                max_chars=args.max_chars,
                query_validator=minilm_query_validator(embedder),
            )
        finally:
            llm.close()
    finally:
        store.close()


def display(result):
    """Print the answer, unique citations, and request metrics."""
    print("\nSearch query:", result.query)
    print(result.answer)

    seen = set()

    for claim in result.claims:
        for citation in claim.citations:
            source = citation.source
            key = (source.label, citation.quote)

            if key in seen:
                continue

            print(
                f"[{source.label}] "
                f"{source.document}, p. {source.page}: "
                f"{citation.quote}"
            )
            seen.add(key)

    print(
        f"Latency: {result.latency_ms:.1f} ms | "
        f"Model calls: {result.model_calls} | "
        f"Input/output tokens: "
        f"{result.input_tokens}/{result.output_tokens}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run a document-grounded RAG demo."
    )
    add_options(parser)
    parser.add_argument("--query", help="Run one query and exit.")
    parser.add_argument(
        "--document",
        help="Restrict retrieval to a specific document.",
    )
    args = parser.parse_args()

    with open_rag(args) as rag:
        if args.query:
            display(rag.ask(args.query, document=args.document))
            return

        history = []

        while True:
            try:
                question = input("\nAsk (exit/reset): ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question.lower() == "exit":
                break

            if question.lower() == "reset":
                history.clear()
                print("Conversation history cleared.")
                continue

            if not question:
                continue

            try:
                result = rag.ask(
                    question,
                    history=history,
                    document=args.document,
                )
                display(result)
                history = (
                    history + [HistoryTurn(question, result.answer)]
                )[-3:]
            except Exception as exc:
                print(
                    f"Request failed ({type(exc).__name__}); "
                    "no answer generated."
                )


if __name__ == "__main__":
    main()
