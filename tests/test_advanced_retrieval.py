import json
import unittest
from types import SimpleNamespace

from evaluation.compare_retrievers import (
    load_cases,
    offline_hits,
    page_metrics,
)
from services.advanced_retrieval import (
    AdvancedRetriever,
    BM25,
    Hit,
    expanded_search,
    load_snapshot,
    mmr,
    rerank,
    rrf,
    tokens,
)
from services.rag import assemble_context


A = Hit(
    "a",
    "Travel.pdf",
    3,
    "Travel expense limit is INR 25,000 per month.",
    0.8,
)
B = Hit("b", "HR.pdf", 1, "Annual leave is twenty days.", 0.6)
C = Hit("c", "Travel.pdf", 1, "Travel requires approval.", 0.4)


class Store:
    def __init__(self):
        self.embedder = SimpleNamespace(
            embed_documents=lambda texts: [
                [1, 0] if "Travel" in text else [0, 1]
                for text in texts
            ]
        )
        self.queries = []

    def search(self, query, top_k, document=None):
        self.queries.append(query)

        return [
            hit
            for hit in [A, B, C]
            if document is None or hit.document == document
        ][:top_k]


class Cross:
    def predict(self, pairs):
        return [
            2 if "approval" in text else 1 if "leave" in text else 0
            for _, text in pairs
        ]


class LLM:
    def __init__(self, raw):
        self.raw = raw

    def generate(self, **kwargs):
        return SimpleNamespace(
            output_text=self.raw,
            status="completed",
        )


class Tests(unittest.TestCase):
    def test_tokens(self):
        self.assertEqual(
            tokens("POL-17 INR 25,000"),
            ["pol-17", "inr", "25,000"],
        )

    def test_bm25_exact(self):
        self.assertEqual(
            BM25([A, B, C]).search("25,000")[0].id,
            "a",
        )

    def test_bm25_no_match(self):
        self.assertEqual(BM25([A, B, C]).search("xyz"), [])

    def test_bm25_scope(self):
        self.assertEqual(
            BM25([A, B, C]).search("travel", document="HR.pdf"),
            [],
        )

    def test_bm25_formula(self):
        import math

        hit = Hit("x", "X", 1, "limit limit")
        score = BM25([hit]).search("limit")[0].score

        self.assertAlmostEqual(
            score,
            math.log1p(0.5 / 1.5) * 2 * 2.2 / 3.2,
        )

    def test_rrf(self):
        self.assertEqual(
            [hit.id for hit in rrf([[A, B], [B, C]])],
            ["b", "a", "c"],
        )

    def test_rrf_dedup(self):
        self.assertAlmostEqual(
            rrf([[A, A]])[0].score,
            1 / 61,
        )

    def test_rerank(self):
        self.assertEqual(
            [
                hit.id
                for hit in rerank("approval", [A, B, C], Cross())
            ],
            ["c", "b", "a"],
        )

    def test_mmr(self):
        self.assertEqual(
            [
                hit.id
                for hit in mmr(
                    [A, C, B],
                    [[1, 0], [1, 0], [0, 1]],
                    2,
                    0.3,
                )
            ],
            ["a", "b"],
        )

    def test_adapter_order_preserved(self):
        retriever = AdvancedRetriever(
            Store(),
            [A, B, C],
            mode="rerank",
            cross_encoder=Cross(),
        )
        hits = retriever.search("approval")

        self.assertEqual(
            [source.point_id for source in assemble_context(hits)],
            ["c", "b", "a"],
        )

    def test_stale_snapshot(self):
        retriever = AdvancedRetriever(Store(), [B, C])

        self.assertRaises(
            RuntimeError,
            retriever.search,
            "travel",
        )

    def test_dense_threshold_not_applied_to_bm25(self):
        retriever = AdvancedRetriever(
            Store(),
            [A, B, C],
            dense_min_score=0.99,
        )

        self.assertEqual(
            retriever.search("25,000")[0].id,
            "a",
        )

    def test_multiquery(self):
        store = Store()
        retriever = AdvancedRetriever(store, [A, B, C])
        _, queries = expanded_search(
            retriever,
            LLM('["travel limit","travel limit"]'),
            "original",
            "multiquery",
        )

        self.assertEqual(
            queries,
            ["original", "travel limit"],
        )
        self.assertEqual(store.queries, queries)

    def test_hyde_not_evidence(self):
        retriever = AdvancedRetriever(
            Store(),
            [A, B, C],
            mode="dense",
        )
        hits, _ = expanded_search(
            retriever,
            LLM("hypothetical invented text"),
            "original",
            "hyde",
        )

        self.assertTrue(
            all(
                hit.text in [A.text, B.text, C.text]
                for hit in hits
            )
        )

    def test_decompose(self):
        retriever = AdvancedRetriever(
            Store(),
            [A, B, C],
            mode="bm25",
        )
        hits, _ = expanded_search(
            retriever,
            LLM('["25,000","annual leave"]'),
            "both",
            "decompose",
            2,
        )

        self.assertEqual(
            [hit.id for hit in hits],
            ["a", "b"],
        )

    def test_page_metrics(self):
        self.assertEqual(
            page_metrics(
                [A, A, C],
                {("Travel.pdf", 3), ("Travel.pdf", 1)},
                2,
            ),
            {"hit": 1, "recall": 0.5, "rr": 1.0},
        )

    def test_scroll(self):
        calls = []

        def scroll(**kwargs):
            calls.append(kwargs["offset"])
            hit = A if kwargs["offset"] is None else B

            return [
                SimpleNamespace(
                    id=hit.id,
                    payload={
                        "document": hit.document,
                        "page": hit.page,
                        "text": hit.text,
                    },
                )
            ], (
                "next"
                if kwargs["offset"] is None
                else None
            )

        store = SimpleNamespace(
            client=SimpleNamespace(scroll=scroll),
            collection="test",
        )

        self.assertEqual(
            [hit.id for hit in load_snapshot(store)],
            ["a", "b"],
        )
        self.assertEqual(calls, [None, "next"])

    def test_real_policy_chunks(self):
        hits = offline_hits(48, 8)

        self.assertEqual(len(hits), 15)
        self.assertEqual(len(load_cases()), 7)
        self.assertTrue(
            any(
                hit.document == "Travel_Policy.pdf"
                and hit.page == 3
                and "25,000" in hit.text
                for hit in hits
            )
        )


if __name__ == "__main__":
    unittest.main()
