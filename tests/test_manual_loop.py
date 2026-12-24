from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
import pytest

from experiments.manual_loop import lookup_local_article, run_manual_tool_loop


class ScriptedModel:
    """Scripted chat model for testing raw tool-calling loops."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = iter(responses)

    def bind_tools(self, tools: Sequence[Any], **_kwargs: Any) -> "ScriptedModel":
        del tools
        return self

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        del messages
        return next(self._responses)


def test_manual_loop_executes_tool_and_returns_final_answer():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_local_article",
                        "args": {"article_id": "fastapi_0_168"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(content="FastAPI 0.168.3 improves OpenAPI schema generation."),
        ]
    )

    result = run_manual_tool_loop(
        model,
        [lookup_local_article],
        "What is in fastapi_0_168?",
        max_steps=5,
    )
    assert result["steps"] == 2
    assert "OpenAPI" in result["answer"]
    assert len(result["tool_calls_executed"]) == 1
    assert any(isinstance(msg, ToolMessage) for msg in result["messages"])


def test_manual_loop_stops_at_max_steps_when_tools_never_stop():
    infinite_tool_msgs = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_local_article",
                    "args": {"article_id": "langchain_1_7"},
                    "id": f"call_{i}",
                }
            ],
        )
        for i in range(5)
    ]
    model = ScriptedModel(infinite_tool_msgs)

    result = run_manual_tool_loop(
        model,
        [lookup_local_article],
        "Loop forever",
        max_steps=3,
    )
    assert result["steps"] == 3
    assert len(result["tool_calls_executed"]) == 3
    assert "maximum" in result["answer"].lower()


def test_manual_loop_handles_unknown_tool_gracefully():
    model = ScriptedModel(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "bad_1"}],
            ),
            AIMessage(content="Handled missing tool."),
        ]
    )

    result = run_manual_tool_loop(model, [lookup_local_article], "Test unknown tool")
    assert result["steps"] == 2
    assert result["answer"] == "Handled missing tool."
    assert "unknown tool" in result["tool_calls_executed"][0]["output"].lower()

    with pytest.raises(ValueError):
        run_manual_tool_loop(model, [lookup_local_article], "Invalid", max_steps=0)
