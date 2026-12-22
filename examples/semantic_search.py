from services.documents import load_policy_pages

from services.embeddings import EmbeddingService

from services.semantic_search import SemanticSearch


def main():

    pages = load_policy_pages()

    print(f"Loaded {len(pages)} document pages")

    embedder = EmbeddingService()

    search_engine = SemanticSearch(
        pages=pages,
        embedding_service=embedder
    )

    print(
        "Vector matrix shape:",
        search_engine.document_embeddings.shape
    )

    while True:

        query = input("\nSearch: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = search_engine.search(
            query,
            top_k=3
        )

        for rank, result in enumerate(results, 1):

            print(f"\nRank: {rank}")

            print(
                f"Source: {result.document}, "
                f"page {result.page}"
            )

            print(f"Similarity: {result.score:.4f}")

            print(result.text[:500])

            print("-" * 40)


if __name__ == "__main__":
    main()