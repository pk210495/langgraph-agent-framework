"""Quant agent: arithmetic is done by code, never by the model.

`OPS` are plain functions. `ClaudeQuantAgent` exposes them to Claude as in-process
MCP tools through the Claude Agent SDK and lets Claude pick and call them;
`LocalQuantAgent` calls them directly, so tests and CI need no model or API key.
Both return the same `QuantResult`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


def pct_change(old: float, new: float) -> float:
    if old == 0:
        raise ValueError("percentage change from zero is undefined")
    return round((new - old) / abs(old) * 100, 2)


def difference(a: float, b: float) -> float:
    return round(a - b, 4)


def ratio(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("division by zero")
    return round(a / b, 4)


def share_pct(part: float, total: float) -> float:
    if total == 0:
        raise ValueError("division by zero")
    return round(part / total * 100, 2)


OPS = {
    "pct_change": (pct_change, "Percentage change from old to new: (new - old) / |old| * 100", ["old", "new"]),
    "difference": (difference, "a minus b", ["a", "b"]),
    "ratio": (ratio, "a divided by b", ["a", "b"]),
    "share_pct": (share_pct, "part as a percentage of total", ["part", "total"]),
}


@dataclass
class QuantResult:
    op: str
    args: dict[str, float]
    value: float
    engine: str
    tool_calls: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "args": self.args, "value": self.value, "engine": self.engine,
                "tool_calls": self.tool_calls}


class LocalQuantAgent:
    name = "local"

    async def compute(self, op: str, args: dict[str, float], question: str = "") -> QuantResult:
        fn, _, params = OPS[op]
        return QuantResult(op, args, fn(*(args[p] for p in params)), self.name)


def quant_tools():
    """The same OPS as Claude Agent SDK tools (in-process MCP)."""
    from claude_agent_sdk import tool

    def make(op_name: str, fn, desc: str, params: list[str]):
        @tool(op_name, desc, {p: float for p in params})
        async def _t(args: dict[str, Any]) -> dict[str, Any]:
            try:
                value = fn(*(float(args[p]) for p in params))
            except (ValueError, KeyError) as e:
                return {"content": [{"type": "text", "text": f"error: {e}"}], "is_error": True}
            return {"content": [{"type": "text", "text": json.dumps({"value": value})}]}
        return _t

    return [make(name, fn, desc, params) for name, (fn, desc, params) in OPS.items()]


def build_mcp_server():
    from claude_agent_sdk import create_sdk_mcp_server
    return create_sdk_mcp_server(name="quant", version="1.0.0", tools=quant_tools())


QUANT_SYSTEM = (
    "You are a quantitative analyst. You never do arithmetic yourself: call exactly one of the quant tools "
    "with the numbers given, then reply with only JSON: {\"op\": <tool name>, \"value\": <tool result>}."
)


class ClaudeQuantAgent:
    """Claude Agent SDK worker. Needs the Claude Code CLI and ANTHROPIC_API_KEY (or a signed-in CLI)."""

    name = "claude-agent-sdk"

    def __init__(self, model: str | None = None, max_turns: int = 4):
        self.model, self.max_turns = model, max_turns

    def options(self):
        from claude_agent_sdk import ClaudeAgentOptions
        return ClaudeAgentOptions(
            system_prompt=QUANT_SYSTEM,
            mcp_servers={"quant": build_mcp_server()},
            allowed_tools=[f"mcp__quant__{n}" for n in OPS],
            tools=[],                       # no built-in tools: no shell, no file access
            max_turns=self.max_turns,
            model=self.model,
            permission_mode="dontAsk",
        )

    @staticmethod
    def prompt(op: str, args: dict[str, float], question: str) -> str:
        return (f"Question: {question}\nPlanned operation: {op}\nInputs: {json.dumps(args)}\n"
                "Call the tool and return the JSON.")

    async def compute(self, op: str, args: dict[str, float], question: str = "") -> QuantResult:
        from claude_agent_sdk import AssistantMessage, ResultMessage, ToolUseBlock, query
        calls, final = 0, None
        async for msg in query(prompt=self.prompt(op, args, question), options=self.options()):
            if isinstance(msg, AssistantMessage):
                calls += sum(isinstance(b, ToolUseBlock) for b in msg.content)
            elif isinstance(msg, ResultMessage):
                final = msg.result
        return self.parse(final, op, args, calls)

    def parse(self, text: str | None, op: str, args: dict[str, float], calls: int) -> QuantResult:
        if not text:
            raise RuntimeError("quant agent returned no result")
        start, end = text.find("{"), text.rfind("}")
        data = json.loads(text[start:end + 1])
        if calls == 0:
            raise RuntimeError("quant agent answered without calling a tool")
        # Trust the tool, not the prose: recompute and compare.
        fn, _, params = OPS[data.get("op", op)]
        expected = fn(*(args[p] for p in params))
        if abs(float(data["value"]) - expected) > 1e-6 * max(1, abs(expected)):
            raise RuntimeError(f"quant agent reported {data['value']}, tool gives {expected}")
        return QuantResult(data.get("op", op), args, expected, self.name, calls)
