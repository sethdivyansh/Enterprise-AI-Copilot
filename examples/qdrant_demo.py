
import argparse

from services.documents import load_policy_pages
from services.embeddings import EmbeddingService
from services.vector_store import QdrantStore


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--index",
        action="store_true",
        help="Upsert the current PDF pages",
    )
    parser.add_argument(
        "--document",
        help="Exact filename filter",
    )
    parser.add_argument(
        "--query",
        default="How much can I spend on business trips each month?",
    )

    args = parser.parse_args()

    store = QdrantStore(EmbeddingService())

    try:
        if args.index:
            store.ensure_collection()

            print("Upserted:", store.upsert_pages(load_policy_pages()))

        print("Collection:", store.collection)
        print("Stored points:", store.count())

        results = store.search(
            args.query,
            document=args.document,
        )

        for hit in results:
            print(f"{hit.document}, page {hit.page}: {hit.score:.4f}")
            print(hit.text[:350], "\n")

    finally:
        store.close()


if __name__ == "__main__":
    main()
