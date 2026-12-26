"""Compare on Module 1.4 DOCUMENT questions plus three fixed paraphrases.
Page-level metrics: unique source pages count once; unreturned ranks score zero.
Offline: actual PDFs, Module 2.3 chunker with whitespace test tokenizer, lexical only.
Live: same Qdrant chunk snapshot for all configurations; no LLM API required.
"""
import argparse
import re
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from services.advanced_retrieval import BM25, Hit

ROOT = Path(__file__).resolve().parents[1]


def load_cases():
    import json

    cases = [
        case
        for case in json.loads(
            (ROOT / "evaluation" / "questions.json").read_text(
                encoding="utf-8"
            )
        )
        if case["route"] == "DOCUMENT"
    ]
    cases += [
        {
            "id": "D05",
            "question": "How much can I spend on business trips each month?",
            "citations": [
                {"document": "Travel_Policy.pdf", "page": 3}
            ],
        },
        {
            "id": "D06",
            "question": "How many vacation days do staff receive?",
            "citations": [
                {"document": "HR_Policy.pdf", "page": 1}
            ],
        },
        {
            "id": "D07",
            "question": "What is the deadline for submitting reimbursement paperwork?",
            "citations": [
                {"document": "Reimbursement_Policy.pdf", "page": 1}
            ],
        },
    ]
    return cases


def page_metrics(hits, gold, k):
    # K counts chunk slots, not unique pages. Repeated pages do not inflate recall.
    pages = [(hit.document, hit.page) for hit in hits[:k]]
    matched = set(pages) & gold

    return {
        "hit": int(bool(matched)),
        "recall": len(matched) / len(gold),
        "rr": next(
            (
                1 / rank
                for rank, page in enumerate(pages, 1)
                if page in gold
            ),
            0.0,
        ),
    }


class WhitespaceTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, add_special_tokens=False, **kwargs):
        offsets = [
            match.span()
            for match in re.finditer(r"\S+", text)
        ]
        return {
            "offset_mapping": offsets,
            "input_ids": list(
                range(len(offsets) + 2 * add_special_tokens)
            ),
        }


def offline_hits(size, overlap):
    from services.chunking import TokenChunker
    from services.ingestion import build_chunks, parse_pdf

    chunker = TokenChunker(
        WhitespaceTokenizer(),
        256,
        size=size,
        overlap=overlap,
    )
    return [
        Hit(chunk.id, chunk.document, chunk.page, chunk.text)
        for path in sorted(
            (ROOT / "data" / "policies").glob("*.pdf")
        )
        for chunk in build_chunks(parse_pdf(path), chunker)
    ]


class TFIDF:
    def __init__(self, hits):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.hits = hits
        self.model = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.matrix = self.model.fit_transform(
            [hit.text for hit in hits]
        )

    def search(self, query, top_k):
        scores = (
            self.matrix
            @ self.model.transform([query]).T
        ).toarray().ravel()
        order = sorted(
            range(len(scores)),
            key=lambda index: (
                -scores[index],
                self.hits[index].id,
            ),
        )
        return [
            self.hits[index]
            for index in order
            if scores[index] > 0
        ][:top_k]


def evaluate(retrievers, cases, k):
    output = {}

    for name, retriever in retrievers.items():
        rows = []

        for case in cases:
            gold = {
                (source["document"], source["page"])
                for source in case["citations"]
            }
            start = perf_counter()
            hits = retriever.search(case["question"], top_k=k)
            elapsed_ms = (perf_counter() - start) * 1000

            rows.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "results": [
                        {
                            "id": hit.id,
                            "document": hit.document,
                            "page": hit.page,
                            "text": hit.text,
                        }
                        for hit in hits
                    ],
                    "ms": elapsed_ms,
                    **page_metrics(hits, gold, k),
                }
            )

        output[name] = {
            "hit_rate": mean(row["hit"] for row in rows),
            "recall": mean(row["recall"] for row in rows),
            "mrr": mean(row["rr"] for row in rows),
            "median_ms": median(row["ms"] for row in rows),
            "cases": rows,
        }

    return output


def main():
    import json

    from examples.advanced_rag_demo import (
        add_advanced_options,
        make_retriever,
        open_retriever,
    )

    parser = argparse.ArgumentParser(
        description="Compare lexical, dense, hybrid, reranking, and MMR retrieval."
    )
    add_advanced_options(parser)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--skip-cross", action="store_true")
    parser.add_argument(
        "--output",
        default="retrieval_comparison.json",
    )
    args = parser.parse_args()
    cases = load_cases()

    if args.min_score is not None:
        parser.error("Use --dense-min-score, not --min-score")

    if args.offline:
        hits = offline_hits(args.size, args.overlap)
        results = evaluate(
            {
                "tfidf": TFIDF(hits),
                "bm25": BM25(hits),
            },
            cases,
            args.top_k,
        )
    else:
        with open_retriever(args) as (store, hits, validator):
            modes = ["dense", "bm25", "hybrid"]
            if not args.skip_cross:
                modes += ["rerank", "mmr"]

            retrievers = {}
            cross = None

            for mode in modes:
                retriever = make_retriever(
                    args,
                    store,
                    hits,
                    validator,
                    mode,
                    cross,
                )
                cross = retriever.cross_encoder or cross
                retrievers[mode] = retriever

            results = evaluate(retrievers, cases, args.top_k)

    report = {
        "offline": args.offline,
        "chunk_count": len(hits),
        "k": args.top_k,
        "size": args.size,
        "overlap": args.overlap,
        "results": results,
    }
    Path(args.output).write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for name, result in results.items():
        print(
            name,
            {
                key: round(value, 4)
                for key, value in result.items()
                if key != "cases"
            },
        )

    print(
        "Chunks:",
        len(hits),
        "Cases:",
        len(cases),
        "K:",
        args.top_k,
    )


if __name__ == "__main__":
    main()
