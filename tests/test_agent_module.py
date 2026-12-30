import json
import unittest
from types import SimpleNamespace as NS

from data_config import DB_PATH
from services.enterprise_tools import (
    difference,
    execute_tool,
    expense_total,
    make_tools,
    month_bounds,
)
from services.manual_agent import (
    ManualAgent,
    parse_decision,
    retry_transient,
)
from services.rag import RAGService

class FakeLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.requests = []

    def generate(self, **kwargs):
        self.requests.append(kwargs)
        item = self.outputs.pop(0)
        return NS(
            status="completed",
            output_text=(
                item
                if isinstance(item, str)
                else json.dumps(item)
            ),
        )

class Store:
    def search(self, query, top_k=5, document=None):
        hit = NS(
            id="p3",
            document="Travel_Policy.pdf",
            page=3,
            score=0.9,
            text=(
                "The monthly travel expense limit is "
                "INR 25,000 per employee."
            ),
        )
        return [hit] if document in (None, hit.document) else []

POLICY = {
    "status": "answered",
    "claims": [
        {
            "text": "The limit is INR 25,000 per employee.",
            "citations": [
                {
                    "id": "S1",
                    "quote": "INR 25,000 per employee",
                }
            ],
        }
    ],
}

def batch(*calls):
    return {
        "kind": "tools",
        "calls": [
            {"name": name, "args": args}
            for name, args in calls
        ],
    }

def final(*refs):
    return {
        "kind": "final",
        "answer": "Draft with evidence",
        "references": list(refs),
    }

EXP = (
    "monthly_expense_total",
    {"month": "2026-11", "category": "travel"},
)
POL = (
    "lookup_policy",
    {"question": "What is the travel expense limit?"},
)
DIFF = (
    "difference_inr",
    {"amount_inr": 32000, "reference_inr": 25000},
)

class AgentTests(unittest.TestCase):
    def setUp(self):
        self.rag = RAGService(Store(), FakeLLM(POLICY))
        self.tools = make_tools(self.rag, DB_PATH)

    def test_real_db_total(self):
        total = expense_total(DB_PATH, "2026-11", "travel")
        self.assertEqual(total["total_inr"], 135500)
        self.assertEqual(total["record_count"], 9)

    def test_month_boundary(self):
        self.assertEqual(
            month_bounds("2026-12"),
            ("2026-12-01", "2027-01-01"),
        )
        total = expense_total(DB_PATH, "2026-12", "travel")
        self.assertEqual(total["total_inr"], 35000)

    def test_empty_month(self):
        total = expense_total(DB_PATH, "2025-01", "travel")
        self.assertEqual(total["record_count"], 0)

    def test_bad_date(self):
        result = execute_tool(
            self.tools,
            EXP[0],
            {"month": "2026-13", "category": "travel"},
        )
        self.assertEqual(result["status"], "error")

    def test_injection_category(self):
        result = execute_tool(
            self.tools,
            EXP[0],
            {
                "month": "2026-11",
                "category": "travel' OR 1=1 --",
            },
        )
        self.assertEqual(result["status"], "error")

    def test_extra_fields(self):
        result = execute_tool(
            self.tools,
            EXP[0],
            dict(EXP[1], sql="DROP TABLE expenses"),
        )
        self.assertEqual(result["status"], "error")

    def test_arithmetic(self):
        self.assertEqual(difference(32000, 25000)["difference_inr"], 7000)
        self.assertEqual(difference(0, 5)["difference_inr"], -5)
        with self.assertRaises(ValueError):
            difference(True, 2)

    def test_policy_provenance(self):
        result = execute_tool(self.tools, *POL)
        citation = result["data"]["claims"][0]["citations"][0]
        self.assertEqual(citation["point_id"], "p3")

    def test_unknown(self):
        result = execute_tool(self.tools, "shell", {})
        self.assertEqual(result["code"], "unknown_tool")

    def test_sequential(self):
        llm = FakeLLM(
            batch(POL),
            batch(DIFF),
            final("O1", "O2"),
        )
        result = ManualAgent(llm, self.tools).run(
            "If I spent INR 32,000 on travel, "
            "how far above the monthly limit am I?"
        )

        self.assertEqual(
            (result.status, result.model_calls, result.tool_calls),
            ("draft", 3, 2),
        )
        payload = json.loads(
            llm.requests[1]["messages"][0]["content"]
        )
        self.assertEqual(payload["observations"][0]["id"], "O1")

    def test_independent_batch(self):
        llm = FakeLLM(
            batch(POL, EXP),
            final("O1", "O2"),
        )
        result = ManualAgent(llm, self.tools).run(
            "Policy and aggregate?"
        )
        self.assertEqual(
            (result.model_calls, result.tool_calls),
            (2, 2),
        )

    def test_duplicate(self):
        llm = FakeLLM(
            batch(EXP),
            batch(EXP),
            final("O1"),
        )
        result = ManualAgent(llm, self.tools).run("Total?")
        self.assertEqual(
            result.observations[1]["result"]["code"],
            "duplicate_call",
        )

    def test_fabricated_ref(self):
        llm = FakeLLM(batch(EXP), final("O99"))
        result = ManualAgent(llm, self.tools).run("Total?")
        self.assertEqual(result.status, "error")

    def test_error_ref(self):
        llm = FakeLLM(
            batch(("shell", {})),
            final("O1"),
        )
        result = ManualAgent(llm, self.tools).run("Total?")
        self.assertEqual(result.status, "error")

    def test_abstention(self):
        llm = FakeLLM(
            {
                "kind": "insufficient",
                "answer": "Which month?",
            }
        )
        result = ManualAgent(llm, self.tools).run("Total?")
        self.assertEqual(
            (result.status, result.tool_calls),
            ("insufficient", 0),
        )

    def test_budget(self):
        llm = FakeLLM(batch(EXP, POL))
        result = ManualAgent(
            llm,
            self.tools,
            max_tools=1,
        ).run("Total?")
        self.assertEqual(
            (result.status, result.tool_calls),
            ("limit", 0),
        )

    def test_round_limit(self):
        llm = FakeLLM(batch(EXP))
        result = ManualAgent(
            llm,
            self.tools,
            max_rounds=1,
        ).run("Total?")
        self.assertEqual(
            (result.status, result.model_calls),
            ("limit", 1),
        )

    def test_state_limit(self):
        llm = FakeLLM()
        result = ManualAgent(
            llm,
            self.tools,
            max_state_chars=1,
        ).run("Total?")
        self.assertEqual(
            (result.status, result.model_calls),
            ("limit", 0),
        )

    def test_bad_json(self):
        result = ManualAgent(
            FakeLLM("not JSON"),
            self.tools,
        ).run("Total?")
        self.assertEqual(result.status, "error")

        with self.assertRaises(ValueError):
            parse_decision(
                '{"kind":"final","kind":"tools"}'
            )

    def test_retry_only_transient(self):
        attempts = []

        def fail_once():
            attempts.append(1)
            if len(attempts) == 1:
                raise TimeoutError("temporary")
            return 42

        self.assertEqual(
            retry_transient(
                fail_once,
                sleep=lambda _: None,
            ),
            42,
        )
        self.assertEqual(len(attempts), 2)

        with self.assertRaises(ValueError):
            retry_transient(
                lambda: int("bad"),
                sleep=lambda _: None,
            )

    def test_dependency_error_redacted(self):
        class Broken:
            def ask(self, *args, **kwargs):
                raise RuntimeError("secret path")

        result = execute_tool(
            make_tools(Broken(), DB_PATH),
            *POL,
        )
        self.assertEqual(
            result,
            {"status": "error", "code": "tool_failed"},
        )

    def test_insufficient_is_not_success(self):
        rag = RAGService(
            Store(),
            FakeLLM(
                {
                    "status": "insufficient",
                    "claims": [],
                }
            ),
        )
        result = execute_tool(
            make_tools(rag, DB_PATH),
            *POL,
        )
        self.assertEqual(result["status"], "insufficient")

try:
    import langchain
except ModuleNotFoundError:
    langchain = None

@unittest.skipIf(
    langchain is None,
    "Install LangChain v1 to run native tests",
)
class NativeTests(unittest.TestCase):
    def test_native_policy(self):
        from services.agent_langchain import make_native_tools

        tools = make_native_tools(
            RAGService(Store(), FakeLLM(POLICY)),
            DB_PATH,
        )
        self.assertEqual(
            tools[0].invoke(POL[1])["status"],
            "ok",
        )

    def test_native_expenses(self):
        from services.agent_langchain import make_native_tools

        tools = make_native_tools(None, DB_PATH)
        self.assertEqual(
            tools[1].invoke(EXP[1])["data"]["total_inr"],
            135500,
        )

    def test_native_agent_loop(self):
        from langchain_core.language_models.fake_chat_models import (
            FakeMessagesListChatModel,
        )
        from langchain_core.messages import AIMessage, ToolMessage

        from services.agent_langchain import make_agent

        class ScriptedModel(FakeMessagesListChatModel):
            def bind_tools(self, tools, **kwargs):
                return self

        model = ScriptedModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": EXP[0],
                            "args": EXP[1],
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Draft: INR 135,500"),
            ]
        )
        agent = make_agent(model, None, DB_PATH)
        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "November travel total?",
                    }
                ]
            },
            config={"recursion_limit": 20},
        )

        tool_message = next(
            message
            for message in result["messages"]
            if isinstance(message, ToolMessage)
        )
        self.assertEqual(
            tool_message.tool_call_id,
            "call_1",
        )
        self.assertEqual(
            json.loads(tool_message.content)["data"]["total_inr"],
            135500,
        )
        self.assertEqual(
            result["messages"][-1].content,
            "Draft: INR 135,500",
        )

    def test_native_strict_arguments(self):
        from services.agent_langchain import DifferenceInput

        with self.assertRaises(ValueError):
            DifferenceInput(
                amount_inr="10",
                reference_inr=1,
            )


if __name__ == "__main__":
    unittest.main()
