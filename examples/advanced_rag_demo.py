import argparse
from contextlib import contextmanager

from examples.rag_demo import add_options, display
from services.advanced_retrieval import (
    AdvancedRetriever,
    expanded_search,
    load_snapshot,
)
from services.rag import RAGService, minilm_query_validator


@contextmanager
def open_retriever(args):
    from services.embeddings import EmbeddingService
    from services.chunk_store import ChunkQdrantStore
    from services.chunking import TokenChunker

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
        if not store.client.collection_exists(store.collection) or not store.count():
            raise RuntimeError("Index first with matching configuration")
        store._check_schema()
        yield (
            store,
            load_snapshot(store),
            minilm_query_validator(embedder),
        )
    finally:
        store.close()


def make_retriever(args, store, hits, validator, mode=None, cross=None):
    mode = mode or args.mode

    if mode in ("rerank", "mmr") and cross is None:
        from sentence_transformers import CrossEncoder

        cross = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            device="cpu",
        )

    return AdvancedRetriever(
        store,
        hits,
        mode=mode,
        candidate_k=args.candidate_k,
        cross_encoder=cross,
        mmr_lambda=args.mmr_lambda,
        dense_min_score=args.dense_min_score,
        validator=validator,
    )


def add_advanced_options(parser):
    add_options(parser)
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid", "rerank", "mmr"],
        default="hybrid",
    )
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--mmr-lambda", type=float, default=0.7)
    parser.add_argument("--dense-min-score", type=float)


def main():
    from services.llm import LLMService

    parser = argparse.ArgumentParser(
        description="Run the advanced retrieval RAG demo."
    )
    add_advanced_options(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--document")
    parser.add_argument(
        "--expand",
        choices=["multiquery", "decompose", "hyde"],
    )
    args = parser.parse_args()

    if args.min_score is not None:
        parser.error(
            "Use --dense-min-score, not --min-score with rank adapter"
        )

    with open_retriever(args) as (store, hits, validator):
        retriever = make_retriever(args, store, hits, validator)
        llm = LLMService()

        try:
            if args.expand:
                # Search-only: explicit extra call, not counted in RAGService metrics.
                results, queries = expanded_search(
                    retriever,
                    llm,
                    args.query,
                    args.expand,
                    args.top_k,
                    document=args.document,
                )
                print("Search queries (not evidence):", queries)
                for hit in results:
                    print(hit.document, hit.page, hit.text)
            else:
                rag = RAGService(
                    retriever,
                    llm,
                    top_k=args.top_k,
                    min_score=None,
                    max_chars=args.max_chars,
                    query_validator=validator,
                )
                display(rag.ask(args.query, document=args.document))
        finally:
            llm.close()


if __name__ == "__main__":
    main()
