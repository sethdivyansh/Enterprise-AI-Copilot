
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from qdrant_client import QdrantClient, models

from services.vector_utils import collection_name, page_id

if TYPE_CHECKING:
    from services.documents import DocumentPage
    from services.embeddings import EmbeddingService


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class VectorHit:
    id: str
    document: str
    page: int
    text: str
    score: float


class QdrantStore:
    def __init__(
        self,
        embedder: "EmbeddingService",
        *,
        client=None,
        remote=None,
    ):
        self.embedder = embedder
        self.collection = collection_name(embedder.model_name)

        url = os.getenv("QDRANT_URL")
        self.remote = bool(url) if remote is None else remote

        if client is not None:
            self.client = client

        elif self.remote:
            if not url:
                raise ValueError("Set QDRANT_URL for server mode")

            self.client = QdrantClient(
                url=url,
                api_key=os.getenv("QDRANT_API_KEY"),
                timeout=30,
            )

        else:
            self.client = QdrantClient(
                path=str(ROOT / "data" / "qdrant_storage")
            )

    def ensure_collection(self):
        if not self.client.collection_exists(self.collection):
            options = {}

            if self.remote:
                options["hnsw_config"] = models.HnswConfigDiff(
                    m=16,
                    ef_construct=100,
                )

            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=models.VectorParams(
                    size=self.embedder.dimension,
                    distance=models.Distance.COSINE,
                ),
                **options,
            )

        self._check_schema()

        if self.remote:
            indexes = [
                ("document", models.PayloadSchemaType.KEYWORD),
                ("page", models.PayloadSchemaType.INTEGER),
            ]

            for key, kind in indexes:
                self.client.create_payload_index(
                    self.collection,
                    field_name=key,
                    field_schema=kind,
                    wait=True,
                )

    def _check_schema(self):
        config = self.client.get_collection(
            self.collection
        ).config.params.vectors

        if (
            not isinstance(config, models.VectorParams)
            or config.size != self.embedder.dimension
            or config.distance != models.Distance.COSINE
        ):
            raise ValueError(
                "Incompatible collection vector configuration"
            )

    def upsert_pages(self, pages: list["DocumentPage"]) -> int:
        if not pages:
            raise ValueError("No pages to index")

        ids = [
            page_id(page.document, page.page)
            for page in pages
        ]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate filename/page pairs")

        vectors = np.asarray(
            self.embedder.embed_documents(
                [page.text for page in pages]
            )
        )

        if (
            vectors.shape != (len(pages), self.embedder.dimension)
            or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors, axis=1) == 0)
        ):
            raise ValueError("Invalid document embeddings")

        points = [
            models.PointStruct(
                id=point_id,
                vector=vector.tolist(),
                payload={
                    "document": page.document,
                    "page": page.page,
                    "text": page.text,
                    "embedding_model": self.embedder.model_name,
                },
            )
            for page, point_id, vector in zip(pages, ids, vectors)
        ]

        batch_size = 128

        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size]

            self.client.upsert(
                self.collection,
                points=batch,
                wait=True,
            )

        return len(points)

    def search(
        self,
        query: str,
        top_k=3,
        *,
        document=None,
        page=None,
        exact=False,
        hnsw_ef=64,
    ) -> list[VectorHit]:

        if not query.strip() or top_k < 1 or hnsw_ef < 1:
            raise ValueError(
                "Expected nonempty query and positive search parameters"
            )

        conditions = []

        if document is not None:
            conditions.append(
                models.FieldCondition(
                    key="document",
                    match=models.MatchValue(value=document),
                )
            )

        if page is not None:
            conditions.append(
                models.FieldCondition(
                    key="page",
                    match=models.MatchValue(value=page),
                )
            )

        vector = np.asarray(
            self.embedder.embed_query(query)
        )

        if (
            vector.shape != (self.embedder.dimension,)
            or not np.isfinite(vector).all()
            or np.linalg.norm(vector) == 0
        ):
            raise ValueError("Invalid query embedding")

        options = {}

        if self.remote:
            options["search_params"] = models.SearchParams(
                exact=exact,
                hnsw_ef=max(top_k, hnsw_ef),
            )

        response = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(),
            limit=top_k,
            query_filter=(
                models.Filter(must=conditions)
                if conditions
                else None
            ),
            with_payload=True,
            with_vectors=False,
            **options,
        )

        return [
            VectorHit(
                id=str(point.id),
                document=point.payload["document"],
                page=point.payload["page"],
                text=point.payload["text"],
                score=float(point.score),
            )
            for point in response.points
        ]

    def delete_document(self, document: str):
        if not document:
            raise ValueError("Document name is required")

        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document",
                            match=models.MatchValue(value=document),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        return self.client.count(
            self.collection,
            exact=True,
        ).count

    def close(self):
        self.client.close()
