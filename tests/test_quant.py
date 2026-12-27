import json

import pytest

from desk.quant import OPS, ClaudeQuantAgent, LocalQuantAgent, build_mcp_server, pct_change, quant_tools


async def test_local_agent_uses_the_same_functions():
    res = await LocalQuantAgent().compute("pct_change", {"old": 1042.0, "new": 1236.0})
    assert res.value == pct_change(1042, 1236) == 18.62


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        pct_change(0, 5)


def test_sdk_options_allow_only_the_quant_tools():
    opts = ClaudeQuantAgent().options()
    assert sorted(opts.allowed_tools) == sorted(f"mcp__quant__{n}" for n in OPS)
    assert opts.tools == []  # no shell or file tools
    assert "quant" in opts.mcp_servers


async def test_mcp_tools_compute_and_report_errors():
    tools = {t.name: t for t in quant_tools()}
    assert set(tools) == set(OPS)
    ok = await tools["ratio"].handler({"a": 1880, "b": 210})
    assert json.loads(ok["content"][0]["text"])["value"] == 8.9524
    bad = await tools["ratio"].handler({"a": 1, "b": 0})
    assert bad["is_error"]
    assert "quant" in str(build_mcp_server())


def test_claude_result_is_checked_against_the_tool():
    agent = ClaudeQuantAgent()
    args = {"old": 81.0, "new": 128.0}
    good = agent.parse('{"op": "pct_change", "value": 58.02}', "pct_change", args, calls=1)
    assert good.value == 58.02
    with pytest.raises(RuntimeError, match="tool gives"):
        agent.parse('{"op": "pct_change", "value": 60.0}', "pct_change", args, calls=1)
    with pytest.raises(RuntimeError, match="without calling a tool"):
        agent.parse('{"op": "pct_change", "value": 58.02}', "pct_change", args, calls=0)
