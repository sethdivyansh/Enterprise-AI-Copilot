
"""Reuse Module 2.2 QdrantStore: separate versioned collection, same search API."""

import json

import numpy as np
from qdrant_client import models

from services.chunking import VERSION, digest
from services.ingestion import unique_texts
from services.vector_store import QdrantStore


class ChunkQdrantStore(QdrantStore):
    def __init__(
        self,
        embedder,
        chunker,
        *,
        revision_tag: str = "default",
        **kwargs,
    ):
        super().__init__(embedder, **kwargs)

        config = [
            VERSION,
            embedder.model_name,
            embedder.dimension,
            revision_tag,
            chunker.size,
            chunker.overlap,
            chunker.max_seq_length,
        ]

        config_hash = digest(json.dumps(config))

        self.collection = (
            "enterprise_policies_chunks_v1_" + config_hash[:16]
        )

    def upsert_pages(self, pages):
        raise NotImplementedError(
            "Use sync_pdf for chunk ingestion"
        )

    def document_payloads(self, document):
        filt = models.Filter(
            must=[
                models.FieldCondition(
                    key="document",
                    match=models.MatchValue(value=document),
                )
            ]
        )

        payloads = {}
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=filt,
                offset=offset,
                limit=128,
                with_payload=True,
                with_vectors=False,
            )

            payloads.update(
                {
                    str(point.id): point.payload
                    for point in points
                }
            )

            if offset is None:
                return payloads

    def upsert_payloads(self, changed):
        # Deduplicate inference within this document's changed chunks.
        texts = unique_texts(changed.values())
        vectors = {}

        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]

            arr = np.asarray(
                self.embedder.embed_documents(batch)
            )

            if (
                arr.shape != (len(batch), self.embedder.dimension)
                or not np.isfinite(arr).all()
                or np.any(np.linalg.norm(arr, axis=1) == 0)
            ):
                raise ValueError("Invalid document embeddings")

            vectors.update(
                {
                    text: vector.tolist()
                    for text, vector in zip(batch, arr)
                }
            )

        items = list(changed.items())

        for i in range(0, len(items), 128):
            batch = items[i:i + 128]

            points = [
                models.PointStruct(
                    id=point_id,
                    vector=vectors[payload["text"]],
                    payload=payload,
                )
                for point_id, payload in batch
            ]

            self.client.upsert(
                self.collection,
                points=points,
                wait=True,
            )

    def delete_ids(self, ids):
        for i in range(0, len(ids), 128):
            batch = ids[i:i + 128]

            self.client.delete(
                self.collection,
                points_selector=models.PointIdsList(
                    points=batch
                ),
                wait=True,
            )
