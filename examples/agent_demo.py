"""Run a single synthetic-company request through either controller."""

import argparse
import json
import os
from dataclasses import asdict

from data_config import DB_PATH
from examples.advanced_rag_demo import (
    add_advanced_options,
    make_retriever,
    open_retriever,
)
from services.enterprise_tools import make_tools
from services.manual_agent import ManualAgent
from services.rag import RAGService


def main():
    parser = argparse.ArgumentParser()
    add_advanced_options(parser)
    parser.add_argument(
        "--engine",
        choices=["manual", "langchain"],
        default="manual",
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--document")
    args = parser.parse_args()

    if not args.query.strip() or len(args.query) > 2000:
        parser.error("Provide a question of 1–2000 characters")
    if args.min_score is not None:
        parser.error("Use --dense-min-score with rank adapter")

    with open_retriever(args) as (store, hits, validator):
        retriever = make_retriever(args, store, hits, validator)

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

            if args.engine == "manual":
                result = ManualAgent(
                    llm,
                    make_tools(rag, DB_PATH, document=args.document),
                ).run(args.query)
                print(
                    json.dumps(
                        asdict(result),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                from langchain_openai import ChatOpenAI
                from langchain_core.messages import AIMessage, ToolMessage

                from services.agent_langchain import make_agent

                model = ChatOpenAI(
                    model=os.environ["COPILOT_LC_MODEL"],
                    timeout=30,
                    max_retries=0,
                )
                agent = make_agent(
                    model,
                    rag,
                    DB_PATH,
                    document=args.document,
                )
                result = agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": args.query,
                            }
                        ]
                    },
                    config={
                        "recursion_limit": 20,
                        "max_concurrency": 2,
                    },
                )
                messages = result["messages"]
                last = messages[-1]

                if (
                    not isinstance(last, AIMessage)
                    or last.tool_calls
                    or not last.content
                ):
                    raise RuntimeError(
                        "Agent did not return a final message"
                    )

                output = {
                    "status": "draft_unverified",
                    "answer": last.content,
                    "observations": [
                        {
                            "tool": message.name,
                            "tool_call_id": message.tool_call_id,
                            "content": message.content,
                            "status": message.status,
                        }
                        for message in messages
                        if isinstance(message, ToolMessage)
                    ],
                }
                print(
                    json.dumps(
                        output,
                        ensure_ascii=False,
                        indent=2,
                    )
                )
        finally:
            llm.close()


if __name__ == "__main__":
    main()
