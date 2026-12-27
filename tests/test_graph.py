import pytest
from pydantic import ValidationError

from desk.graph import ABSTAIN, ask, build_graph
from desk.planner import ClaudePlanner, GoldPlanner, Plan
from desk.quant import LocalQuantAgent


def _close(a, b):
    return abs(a - b) <= 1e-3 * max(1, abs(b))


async def test_golden_set_end_to_end_with_gold_plans(corpus, filings, golden):
    graph = build_graph(GoldPlanner({r["question"]: r["plan"] for r in golden}), filings, LocalQuantAgent(),
                        corpus.companies)
    for row in golden:
        out = await ask(graph, row["question"], row["id"])
        exp = row["expect"]
        if exp.get("abstain"):
            assert out["abstained"] and out["answer"].startswith(ABSTAIN), row["id"]
        else:
            assert not out["abstained"], (row["id"], out["answer"])
            assert _close(out["value"], exp["value"]) and out["unit"] == exp["unit"], (row["id"], out["answer"])
            assert out["citations"], row["id"]


async def test_mixed_currencies_are_refused_not_computed(corpus, filings, golden):
    row = next(r for r in golden if r["id"] == "u1")
    graph = build_graph(GoldPlanner({row["question"]: row["plan"]}), filings, LocalQuantAgent(), corpus.companies)
    out = await ask(graph, row["question"])
    assert "different units" in out["answer"]
    assert "compute" not in out["trace"]


class FlakyPlanner:
    """First plan words the metric badly; the revision fixes it."""

    def __init__(self):
        self.revised = 0

    async def plan(self, question, companies):
        return Plan.model_validate({"lookups": [
            {"name": "fcf", "company": "Kestrel Payments Inc", "metric": "cash generated after capex"}]})

    async def revise(self, question, plan, missing, companies):
        self.revised += 1
        assert missing == ["fcf"]
        return Plan.model_validate({"lookups": [
            {"name": "fcf", "company": "Kestrel Payments Inc", "metric": "free cash flow"}]})


async def test_missing_fact_triggers_one_revision_then_succeeds(corpus, filings):
    planner = FlakyPlanner()
    graph = build_graph(planner, filings, LocalQuantAgent(), corpus.companies)
    out = await ask(graph, "Kestrel free cash flow?")
    assert planner.revised == 1
    assert out["trace"] == ["plan", "fetch", "revise", "fetch", "write"]
    assert out["value"] == 214


async def test_state_is_checkpointed_per_thread(corpus, filings, golden):
    row = golden[0]
    graph = build_graph(GoldPlanner({row["question"]: row["plan"]}), filings, LocalQuantAgent(), corpus.companies)
    await ask(graph, row["question"], thread_id="t-1")
    snap = graph.get_state({"configurable": {"thread_id": "t-1"}})
    assert snap.values["answer"].startswith("214")
    history = list(graph.get_state_history({"configurable": {"thread_id": "t-1"}}))
    assert len(history) >= 4


class FakeAnthropic:
    def __init__(self, text):
        self.text, self.calls = text, []
        self.messages = self

    async def create(self, **kw):
        self.calls.append(kw)

        class B:
            type = "text"
            text = self.text

        class R:
            content = [B()]
        return R()


async def test_claude_planner_parses_json_plan():
    fake = FakeAnthropic('Here you go: {"lookups": [{"name": "x", "company": "Kestrel Payments Inc", '
                         '"metric": "net revenue", "year": "FY2025"}], "compute": null}')
    plan = await ClaudePlanner(client=fake).plan("Kestrel revenue?", ["Kestrel Payments Inc"])
    assert plan.lookups[0].metric == "net revenue"
    assert "Kestrel Payments Inc" in fake.calls[0]["system"]


async def test_claude_planner_rejects_bad_ops():
    fake = FakeAnthropic('{"lookups": [], "compute": {"op": "integrate", "args": {}}}')
    with pytest.raises(ValidationError):
        await ClaudePlanner(client=fake).plan("q", ["A"])
