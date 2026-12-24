"""Standalone raw tool-calling loop to understand what create_agent handles under the hood."""

import argparse
from collections.abc import Sequence
import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from config.llm import build_chat_model

_DEMO_ARTICLES: dict[str, dict[str, str]] = {
    "langchain_1_7": {
        "title": "LangChain v1.7 Release Notes",
        "summary": "Introduces create_agent with middleware support and deprecates legacy AgentExecutor.",
    },
    "fastapi_0_168": {
        "title": "FastAPI 0.168.3",
        "summary": "Adds improved OpenAPI schema generation for Pydantic v2 models.",
    },
}


@tool
def lookup_local_article(article_id: str) -> str:
    """Look up a local demo article by its article_id."""
    record = _DEMO_ARTICLES.get(article_id)
    if record is None:
        return json.dumps({"error": f"Unknown article_id: {article_id}"})
    return json.dumps({"article_id": article_id, **record})


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return "" if content is None else str(content)


def run_manual_tool_loop(
    model: Any,
    tools: Sequence[Any],
    question: str,
    *,
    system_prompt: str = (
        "You are a concise assistant. Use the provided local tools to answer "
        "questions accurately."
    ),
    max_steps: int = 5,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute a raw tool-calling loop without create_agent."""
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")

    bound_model = model.bind_tools(list(tools))
    tool_map = {t.name: t for t in tools}
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ]
    executed_calls: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        ai_msg = bound_model.invoke(messages)
        messages.append(ai_msg)

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            answer = _extract_text(getattr(ai_msg, "content", ""))
            if verbose:
                print(f"[Step {step}] Final answer: {answer}")
            return {
                "answer": answer,
                "steps": step,
                "messages": messages,
                "tool_calls_executed": executed_calls,
            }

        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args") or {}
            call_id = tc.get("id") or f"call_{step}_{name}"
            if verbose:
                print(f"[Step {step}] Model requested tool={name} args={args}")

            tool_obj = tool_map.get(name)
            if tool_obj is None:
                observation = f"Error: unknown tool '{name}'"
            else:
                try:
                    observation = str(tool_obj.invoke(args))
                except Exception as exc:
                    observation = f"Error executing '{name}': {exc}"

            if verbose:
                print(f"[Step {step}] ToolMessage ({name}): {observation}")

            executed_calls.append({"step": step, "name": name, "args": args, "output": observation})
            messages.append(ToolMessage(content=observation, tool_call_id=call_id))

    fallback = "Stopped after reaching the maximum number of tool-calling steps."
    if verbose:
        print(f"[Max steps={max_steps}] {fallback}")
    return {
        "answer": fallback,
        "steps": max_steps,
        "messages": messages,
        "tool_calls_executed": executed_calls,
    }


class FakeManualLoopModel:
    """Offline scripted chat model demonstrating a 2-step tool-calling loop."""

    def __init__(self) -> None:
        self._turn = 0

    def bind_tools(self, tools: Sequence[Any], **_kwargs: Any) -> "FakeManualLoopModel":
        del tools
        return self

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        del messages
        self._turn += 1
        if self._turn == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_local_article",
                        "args": {"article_id": "langchain_1_7"},
                        "id": "demo_call_1",
                    }
                ],
            )
        return AIMessage(
            content=(
                "According to the local record [langchain_1_7], LangChain v1.7 "
                "introduces create_agent with middleware support and deprecates "
                "legacy AgentExecutor."
            )
        )


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for the standalone manual tool-calling loop experiment."""
    parser = argparse.ArgumentParser(description="Run standalone manual tool-calling loop.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--demo",
        action="store_true",
        help="Run offline demo with FakeManualLoopModel (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run against Gemini using configured GEMINI_API_KEY.",
    )
    parser.add_argument(
        "--question",
        default="What changed in langchain_1_7?",
        help="Question to ask in the manual loop.",
    )
    args = parser.parse_args(argv)

    model: Any = build_chat_model() if args.live else FakeManualLoopModel()
    result = run_manual_tool_loop(
        model,
        [lookup_local_article],
        args.question,
        max_steps=5,
        verbose=True,
    )
    print(f"\nCompleted in {result['steps']} step(s).")


if __name__ == "__main__":
    main()
