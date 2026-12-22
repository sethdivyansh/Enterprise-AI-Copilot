import numpy as np

from sentence_transformers import SentenceTransformer

from data_config import (
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE
)


class EmbeddingService:

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        device: str = EMBEDDING_DEVICE
    ):

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            device=device
        )

        self.dimension = (
            self.model.get_embedding_dimension() # changed here
        )

        if self.dimension is None:
            raise RuntimeError(
                "Unknown embedding dimension"
            )


    def embed_documents(
        self,
        documents: list[str]
    ) -> np.ndarray:

        if not documents:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        if any(not text.strip() for text in documents):
            raise ValueError(
                "Documents cannot contain empty text"
            )

        return self.model.encode_document(
            documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=32,
            show_progress_bar=False
        )


    def embed_query(
        self,
        query: str
    ) -> np.ndarray:

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        return self.model.encode_query(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )