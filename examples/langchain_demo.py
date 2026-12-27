"""Run the existing hybrid RAG through LangChain or inspect the retriever/tool."""

import argparse
import json

from examples.advanced_rag_demo import (
    add_advanced_options,
    make_retriever,
    open_retriever,
)
from examples.rag_demo import display
from services.rag import RAGService
from services.langchain_integration import (
    ExistingRetriever,
    make_policy_tool,
    make_rag_chain,
)


def main():
    parser = argparse.ArgumentParser()
    add_advanced_options(parser)
    parser.add_argument("--query", required=True)
    parser.add_argument("--document")
    parser.add_argument(
        "--run",
        choices=["retrieve", "chain", "tool"],
        default="chain",
    )
    args = parser.parse_args()

    if args.min_score is not None:
        parser.error("Use --dense-min-score, not --min-score with the rank adapter")

    with open_retriever(args) as (store, hits, validator):
        retriever = make_retriever(args, store, hits, validator)

        if args.run == "retrieve":
            adapter = ExistingRetriever(
                store=retriever,
                top_k=args.top_k,
                document=args.document,
                query_validator=validator,
            )
            for d in adapter.invoke(args.query):
                print(d.id, d.metadata, d.page_content)
            return

        from services.llm import LLMService

        llm = LLMService()
        try:
            rag = RAGService(
                retriever,
                llm,
                top_k=args.top_k,
                min_score=None,
                max_chars=args.max_chars,
                query_validator=validator,
            )
            if args.run == "tool":
                result = make_policy_tool(rag, document=args.document).invoke(
                    {"question": args.query}
                )
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                display(
                    make_rag_chain(rag, document=args.document).invoke(
                        {"question": args.query}
                    )
                )
        finally:
            llm.close()


if __name__ == "__main__":
    main()
