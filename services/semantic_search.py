from dataclasses import dataclass

import numpy as np

from services.documents import DocumentPage

from services.embeddings import EmbeddingService


@dataclass(frozen=True)
class SearchResult:

    document: str

    page: int

    text: str

    score: float


class SemanticSearch:

    def __init__(
        self,
        pages: list[DocumentPage],
        embedding_service: EmbeddingService
    ):

        if not pages:
            raise ValueError(
                "At least one document page is required"
            )

        self.pages = list(pages)

        self.embedding_service = embedding_service

        texts = [
            page.text
            for page in self.pages
        ]

        self.document_embeddings = (
            embedding_service.embed_documents(texts)
        )


    def search(
        self,
        query: str,
        top_k: int = 3
    ) -> list[SearchResult]:

        if top_k <= 0:
            raise ValueError(
                "top_k must be positive"
            )

        top_k = min(
            top_k,
            len(self.pages)
        )

        query_vector = (
            self.embedding_service.embed_query(query)
        )

        scores = (
            self.document_embeddings
            @ query_vector
        )

        ranked_indices = np.argsort(
            -scores,
            kind="stable"
        )[:top_k]

        results = []

        for index in ranked_indices:

            page = self.pages[index]

            results.append(
                SearchResult(
                    document=page.document,
                    page=page.page,
                    text=page.text,
                    score=float(scores[index])
                )
            )

        return results