import numpy as np

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from services.documents import load_policy_pages


pages = load_policy_pages()

texts = [
    page.text
    for page in pages
]


vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

document_vectors = (
    vectorizer.fit_transform(texts)
)


def search(query: str, top_k: int = 3):

    query_vector = vectorizer.transform(
        [query]
    )

    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    indices = np.argsort(
        -scores,
        kind="stable"
    )[:top_k]

    return [
        {
            "document": pages[i].document,
            "page": pages[i].page,
            "score": float(scores[i])
        }
        for i in indices
    ]


questions = [
    "What is the monthly travel expense limit per employee?",
    "How much paid annual leave is available?",
    "When must an expense claim be submitted?",
    "How much can I spend on business trips each month?",
    "What is the CEO's password?"
]


print("Sparse matrix:", document_vectors.shape)

for question in questions:

    print("\nQuery:", question)

    for result in search(question):

        print(result)