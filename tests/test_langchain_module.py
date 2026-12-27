import json
import unittest
from types import SimpleNamespace as NS

from services.langchain_bridge import (
    ask_request,
    hit_records,
    tool_payload,
    validate_structured,
)
from services.rag import (
    HistoryTurn,
    RAGError,
    RAGService,
    assemble_context,
)


def hit():
    return NS(
        id="p1",
        document="Travel_Policy.pdf",
        page=3,
        score=0.8,
        text="The monthly travel expense limit is INR 25,000 per employee.",
    )


def response(label="S1", quote="INR 25,000"):
    return json.dumps(
        {
            "status": "answered",
            "claims": [
                {
                    "text": "The limit is INR 25,000.",
                    "citations": [{"id": label, "quote": quote}],
                }
            ],
        }
    )


class Store:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, top_k=5, *, document=None):
        self.calls.append((query, top_k, document))

        return [
            item
            for item in self.hits
            if document is None or item.document == document
        ][:top_k]


class LLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)

        return NS(
            output_text=self.outputs.pop(0),
            status="completed",
            usage=NS(
                input_tokens=10,
                output_tokens=5,
            ),
        )


class BridgeTests(unittest.TestCase):
    def test_existing_service_answer(self):
        result = ask_request(
            RAGService(Store([hit()]), LLM([response()])),
            {"question": "Limit?"},
        )

        self.assertEqual(result.answer, "The limit is INR 25,000. [S1]")
        self.assertEqual(result.model_calls, 1)

    def test_history_and_fixed_scope(self):
        store = Store([hit()])
        llm = LLM(["Travel limit?", response()])
        result = ask_request(
            RAGService(store, llm),
            {
                "question": "What is the limit?",
                "history": [HistoryTurn("Travel?", "Policy.")],
            },
            document="Travel_Policy.pdf",
        )

        self.assertEqual(
            store.calls,
            [("Travel limit?", 5, "Travel_Policy.pdf")],
        )
        self.assertEqual(result.model_calls, 2)

    def test_reject_scope_override(self):
        with self.assertRaises(ValueError):
            ask_request(
                None,
                {"question": "Limit?", "document": "Other.pdf"},
            )

    def test_reject_bad_history(self):
        with self.assertRaises(ValueError):
            ask_request(
                None,
                {"question": "Limit?", "history": ["bad"]},
            )

    def test_empty_context(self):
        llm = LLM([])
        result = ask_request(
            RAGService(Store([]), llm),
            {"question": "Limit?"},
        )

        self.assertEqual(
            tool_payload(result),
            {"status": "insufficient", "claims": []},
        )
        self.assertFalse(llm.calls)

    def test_tool_provenance(self):
        result = ask_request(
            RAGService(Store([hit()]), LLM([response()])),
            {"question": "Limit?"},
        )
        citation = tool_payload(result)["claims"][0]["citations"][0]

        self.assertEqual(
            (
                citation["point_id"],
                citation["document"],
                citation["page"],
                citation["quote"],
            ),
            ("p1", "Travel_Policy.pdf", 3, "INR 25,000"),
        )

    def test_invalid_citation_propagates(self):
        with self.assertRaises(RAGError):
            ask_request(
                RAGService(Store([hit()]), LLM([response("S99")])),
                {"question": "Limit?"},
            )

    def test_hit_metadata_and_order(self):
        h2 = NS(
            id="p2",
            document="Travel_Policy.pdf",
            page=2,
            score=0.4,
            text="Approval",
        )
        records = hit_records(
            Store([hit(), h2]),
            "Travel?",
            document="Travel_Policy.pdf",
        )

        self.assertEqual(
            [record["id"] for record in records],
            ["p1", "p2"],
        )
        self.assertEqual(records[0]["metadata"]["page"], 3)

    def test_out_of_scope_hit(self):
        class Broken:
            def search(self, *args, **kwargs):
                return [hit()]

        with self.assertRaises(RuntimeError):
            hit_records(
                Broken(),
                "Limit?",
                document="HR_Policy.pdf",
            )

    def test_structured_validation(self):
        evidence = assemble_context([hit()])

        self.assertEqual(
            validate_structured(
                NS(model_dump_json=lambda: response()),
                evidence,
            )[0],
            "answered",
        )
        with self.assertRaises(RAGError):
            validate_structured(
                NS(model_dump_json=lambda: response(quote="INR 90,000")),
                evidence,
            )

    def test_dependency_error(self):
        class Broken:
            def search(self, *args, **kwargs):
                raise TimeoutError("offline")

        with self.assertRaises(TimeoutError):
            ask_request(
                RAGService(Broken(), LLM([])),
                {"question": "Limit?"},
            )


try:
    import langchain_core
except ModuleNotFoundError:
    langchain_core = None


@unittest.skipIf(
    langchain_core is None,
    "Install langchain-core to run framework tests",
)
class LangChainTests(unittest.TestCase):
    def test_runnable(self):
        from services.langchain_integration import make_rag_chain

        chain = make_rag_chain(
            RAGService(Store([hit()]), LLM([response()]))
        )

        self.assertEqual(
            chain.invoke({"question": "Limit?"}).status,
            "answered",
        )

    def test_retriever(self):
        from services.langchain_integration import ExistingRetriever

        doc = ExistingRetriever(store=Store([hit()])).invoke("Limit?")[0]

        self.assertEqual(
            (doc.id, doc.metadata["page"]),
            ("p1", 3),
        )

    def test_tool(self):
        from services.langchain_integration import make_policy_tool

        tool = make_policy_tool(
            RAGService(Store([hit()]), LLM([response()]))
        )

        self.assertEqual(tool.name, "lookup_policy")
        self.assertEqual(
            tool.invoke({"question": "Limit?"})["status"],
            "answered",
        )

    def test_lcel_composition(self):
        from langchain_core.runnables import RunnableLambda

        chain = (
            RunnableLambda(lambda x: x + 1)
            | RunnableLambda(lambda x: x * 2)
        )

        self.assertEqual(chain.batch([1, 2, 3]), [4, 6, 8])

    def test_structured_chain(self):
        from langchain_core.runnables import RunnableLambda
        from services.langchain_integration import (
            AnswerDraft,
            make_structured_answer_chain,
        )

        class FakeModel:
            def with_structured_output(self, schema, **kwargs):
                return RunnableLambda(
                    lambda _: schema.model_validate_json(response())
                )

        chain = make_structured_answer_chain(FakeModel())

        self.assertEqual(
            chain.invoke(
                {
                    "question": "Limit?",
                    "evidence": assemble_context([hit()]),
                }
            )[0],
            "answered",
        )
        self.assertEqual(
            chain.invoke(
                {
                    "question": "Limit?",
                    "evidence": (),
                }
            ),
            ("insufficient", ()),
        )


if __name__ == "__main__":
    unittest.main()
