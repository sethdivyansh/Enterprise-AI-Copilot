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

    # ANSI colors
    RESET = "\033[0m"
    BOLD = "\033[1m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    GRAY = "\033[90m"

    print(f"\n{CYAN}{BOLD}QUERY{RESET}")
    print(result.query)

    print(f"\n{YELLOW}Status: {result.status}{RESET}")

    print(f"\n{GREEN}{BOLD}ANSWER{RESET}")
    print(result.answer)

    seen = set()
    citations = []

    for claim in result.claims:
        for citation in claim.citations:
            source = citation.source
            key = (source.label, source.document, source.page, citation.quote)

            if key not in seen:
                seen.add(key)
                citations.append((source, citation.quote))

    if citations:
        print(f"\n{CYAN}{BOLD}SOURCES{RESET}")

        for source, quote in citations:
            print(
                f"  {CYAN}[{source.label}]{RESET} "
                f"{source.document}, p. {source.page}"
            )
            print(f"  {GRAY}\"{quote}\"{RESET}")

    input_tokens = result.input_tokens
    output_tokens = result.output_tokens

    token_usage = (
        f"{input_tokens}/{output_tokens}"
        if input_tokens is not None and output_tokens is not None
        else "n/a"
    )

    print(f"\n{CYAN}{BOLD}METRICS{RESET}")
    print(f"  Latency:       {result.latency_ms:.1f} ms")
    print(f"  Model calls:   {result.model_calls}")
    print(f"  Tokens (I/O):  {token_usage}")
    print(f"  Citations:     {len(citations)}")
    print(f"\n{GRAY}{'─' * 45}{RESET}")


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
