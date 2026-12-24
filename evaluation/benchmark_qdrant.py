
"""
Optional isolated server-only ANN benchmark.

Creates and deletes a temporary collection.
"""

import os
import time
from uuid import uuid4

import numpy as np
from qdrant_client import QdrantClient, models

from services.vector_utils import ann_recall


def main():
    url = os.environ["QDRANT_URL"]

    client = QdrantClient(
        url=url,
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=60,
    )

    name = f"copilot_ann_bench_{uuid4().hex}"

    rng = np.random.default_rng(42)

    n, dim, k = 30000, 128, 10

    data = rng.normal(size=(n, dim)).astype(np.float32)
    queries = rng.normal(size=(50, dim)).astype(np.float32)

    created = False

    try:
        # Create temporary collection
        client.create_collection(
            name,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
            ),
            hnsw_config=models.HnswConfigDiff(
                m=16,
                ef_construct=100,
                full_scan_threshold=0,
            ),
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=1000,
            ),
        )

        created = True

        # Insert vectors in batches
        for start in range(0, n, 256):
            points = [
                models.PointStruct(
                    id=i,
                    vector=data[i].tolist(),
                )
                for i in range(start, min(start + 256, n))
            ]

            client.upsert(
                name,
                points=points,
                wait=True,
            )

        # Wait for HNSW indexing to complete
        deadline = time.monotonic() + 180

        while True:
            info = client.get_collection(name)

            if (
                info.status == models.CollectionStatus.GREEN
                and (info.indexed_vectors_count or 0) > 0
            ):
                break

            if time.monotonic() > deadline:
                raise RuntimeError(
                    "Index not ready; no ANN benchmark reported"
                )

            time.sleep(1)

        print(
            "Points:",
            client.count(name, exact=True).count,
            "reported indexed vectors:",
            info.indexed_vectors_count,
        )

        print(
            "Note: unindexed segments may still be scanned; "
            "count is approximate."
        )

        # Execute a search and measure latency
        def run(q, exact, ef=64):
            start_time = time.perf_counter()

            hits = client.query_points(
                name,
                query=q.tolist(),
                limit=k,
                search_params=models.SearchParams(
                    exact=exact,
                    hnsw_ef=ef,
                ),
                with_payload=False,
                with_vectors=False,
            ).points

            latency = (time.perf_counter() - start_time) * 1000

            return [point.id for point in hits], latency

        # Warm-up searches
        for q in queries[:5]:
            run(q, True)
            run(q, False)

        # Calculate exact search results (ground truth)
        truth = [
            run(q, True)
            for q in queries
        ]

        print("mode,mean_recall@10,p50_ms,p95_ms")

        exact_ms = [
            ms
            for _, ms in truth
        ]

        print(
            f"exact,1.000,"
            f"{np.percentile(exact_ms, 50):.3f},"
            f"{np.percentile(exact_ms, 95):.3f}"
        )

        # Benchmark approximate nearest neighbor search
        for ef in [16, 32, 64, 128, 256]:
            hits = [
                run(q, False, ef)
                for q in queries
            ]

            recalls = [
                ann_recall(t[0], h[0])
                for t, h in zip(truth, hits)
            ]

            ms = [
                latency
                for _, latency in hits
            ]

            print(
                f"ef={ef},"
                f"{np.mean(recalls):.3f},"
                f"{np.percentile(ms, 50):.3f},"
                f"{np.percentile(ms, 95):.3f}"
            )

    finally:
        # Clean up temporary collection
        if created:
            client.delete_collection(name)

        client.close()


if __name__ == "__main__":
    main()
