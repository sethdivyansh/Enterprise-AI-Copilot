
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from examples.hnsw_layer_demo import GRAPH, VECTORS, search_layer
from services.vector_utils import ann_recall, collection_name, page_id


class OfflineTests(unittest.TestCase):

    def test_stable_uuid(self):
        key = page_id("Travel_Policy.pdf", 3)

        self.assertEqual(key, page_id("Travel_Policy.pdf", 3))
        self.assertEqual(str(UUID(key)), key)
        self.assertNotEqual(key, page_id("Travel_Policy.pdf", 2))
        self.assertNotEqual(key, page_id("HR_Policy.pdf", 3))

    def test_invalid_page(self):
        with self.assertRaises(ValueError):
            page_id("x.pdf", 0)

    def test_collection_names(self):
        self.assertEqual(
            collection_name("a/b"),
            collection_name("a/b"),
        )
        self.assertNotEqual(
            collection_name("a/b"),
            collection_name("a/c"),
        )

    def test_recall(self):
        self.assertEqual(
            ann_recall([1, 2, 3, 4, 5], [1, 2, 3, 4, 6]),
            0.8,
        )
        self.assertEqual(ann_recall([1, 2], [2, 1]), 1)

        with self.assertRaises(ValueError):
            ann_recall([], [])

    def test_greedy_trap(self):
        self.assertEqual(
            search_layer(GRAPH, VECTORS, (0, 0), "A", 1)[0][0],
            (4, "B"),
        )
        self.assertEqual(
            search_layer(GRAPH, VECTORS, (0, 0), "A", 2)[0][0],
            (1, "E"),
        )

    def test_policy_fixture(self):
        import fitz

        directory = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "policies"
        )

        expected = {
            "HR_Policy.pdf": 1,
            "Reimbursement_Policy.pdf": 1,
            "Travel_Policy.pdf": 3,
        }

        for filename, count in expected.items():
            with fitz.open(directory / filename) as doc:
                self.assertEqual(len(doc), count)

                self.assertTrue(
                    all(page.get_text().strip() for page in doc)
                )

                if filename == "Travel_Policy.pdf":
                    self.assertIn(
                        "INR 25,000",
                        doc[2].get_text(),
                    )


@unittest.skipUnless(
    importlib.util.find_spec("qdrant_client"),
    "qdrant-client is not installed",
)
class QdrantIntegrationTests(unittest.TestCase):

    def test_local_crud_and_filter(self):
        import numpy as np
        from qdrant_client import QdrantClient

        from services.vector_store import QdrantStore

        class FakeEmbedder:
            dimension = 2
            model_name = "test-only"

            def embed_documents(self, texts):
                return np.array([
                    [1.0, 0.0] if "travel" in text else [0.0, 1.0]
                    for text in texts
                ])

            def embed_query(self, query):
                return self.embed_documents([query])[0]

        store = QdrantStore(
            FakeEmbedder(),
            client=QdrantClient(":memory:"),
            remote=False,
        )

        try:
            store.ensure_collection()

            pages = [
                SimpleNamespace(
                    document="Travel_Policy.pdf",
                    page=3,
                    text="travel limit",
                ),
                SimpleNamespace(
                    document="HR_Policy.pdf",
                    page=1,
                    text="annual leave",
                ),
            ]

            # Verify upsert and idempotency
            store.upsert_pages(pages)
            store.upsert_pages(pages)

            self.assertEqual(store.count(), 2)

            # Verify similarity search
            self.assertEqual(
                store.search("travel")[0].document,
                "Travel_Policy.pdf",
            )

            # Verify document filtering
            self.assertEqual(
                store.search(
                    "travel",
                    document="HR_Policy.pdf",
                )[0].document,
                "HR_Policy.pdf",
            )

            # Verify updating an existing page
            pages[0].text = "travel updated limit"
            store.upsert_pages([pages[0]])

            self.assertEqual(
                store.search("travel")[0].text,
                "travel updated limit",
            )

            # Verify document deletion
            store.delete_document("Travel_Policy.pdf")

            self.assertEqual(store.count(), 1)
            self.assertEqual(
                store.search(
                    "travel",
                    document="Travel_Policy.pdf",
                ),
                [],
            )

        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
