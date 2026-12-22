from services.documents import load_policy_pages

from services.embeddings import EmbeddingService

from services.semantic_search import SemanticSearch


TEST_CASES = [
    (
        "What is the monthly travel expense limit per employee?",
        {("Travel_Policy.pdf", 3)}
    ),
    (
        "How much paid annual leave is available?",
        {("HR_Policy.pdf", 1)}
    ),
    (
        "When must an expense claim be submitted?",
        {("Reimbursement_Policy.pdf", 1)}
    ),
    (
        "How much can I spend on business trips each month?",
        {("Travel_Policy.pdf", 3)}
    ),
    (
        "How many vacation days do employees get?",
        {("HR_Policy.pdf", 1)}
    ),
    (
        "Do hotel and transportation expenses qualify as travel?",
        {("Travel_Policy.pdf", 1)}
    )
]


def evaluate(search_engine, k=3):

    total_hits = 0

    total_recall = 0.0

    total_rr = 0.0

    for question, relevant in TEST_CASES:

        results = search_engine.search(
            question,
            top_k=k
        )

        retrieved = [
            (result.document, result.page)
            for result in results
        ]

        matched = set(retrieved) & relevant

        recall = len(matched) / len(relevant)

        hit = int(bool(matched))

        reciprocal_rank = 0.0

        for rank, source in enumerate(retrieved, 1):

            if source in relevant:

                reciprocal_rank = 1 / rank

                break

        total_hits += hit

        total_recall += recall

        total_rr += reciprocal_rank

        print(
            f"Hit: {hit} | "
            f"Recall: {recall:.2f} | "
            f"RR: {reciprocal_rank:.2f}"
        )

        print(question)

    n = len(TEST_CASES)

    print(f"\nHit Rate@{k}: {total_hits / n:.3f}")

    print(f"Recall@{k}: {total_recall / n:.3f}")

    print(f"MRR@{k}: {total_rr / n:.3f}")


if __name__ == "__main__":

    search_engine = SemanticSearch(
        pages=load_policy_pages(),
        embedding_service=EmbeddingService()
    )

    evaluate(search_engine, k=1)

    evaluate(search_engine, k=3)