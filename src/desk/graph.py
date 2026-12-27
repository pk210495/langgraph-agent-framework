"""The supervisor, as a LangGraph state graph.

  plan -> fetch (filings agent over A2A) -> check -> compute (quant agent) -> write
             ^                                 |
             '---- revise (once, if missing) --'--> abstain (missing facts or mixed units)

The model only plans. Numbers come from the filings agent, arithmetic from the quant
agent's tools, and the answer is written from those values with a citation per fact,
so every number in an answer can be traced to a report section or a tool call.
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .planner import Plan

ABSTAIN = "Insufficient evidence"


class DeskState(TypedDict, total=False):
    question: str
    plan: dict
    facts: dict[str, dict]
    missing: list[str]
    revisions: int
    plan_changed: bool
    calc: dict | None
    answer: str
    value: float | None
    unit: str | None
    citations: list[str]
    abstained: bool
    reason: str | None
    trace: list[str]


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x != int(x) else f"{int(x):,}"


def _result_unit(op: str, units: dict[str, str]) -> str:
    if op in ("pct_change", "share_pct"):
        return "%"
    if op == "ratio":
        return "x"
    return next(iter(units.values()))


def build_graph(planner, filings, quant, companies: list[str], max_revisions: int = 1, checkpointer=None):
    async def plan_node(state: DeskState) -> dict:
        plan = await planner.plan(state["question"], companies)
        return {"plan": plan.model_dump(), "revisions": 0, "facts": {}, "trace": ["plan"]}

    async def fetch_node(state: DeskState) -> dict:
        plan = Plan.model_validate(state["plan"])
        facts = dict(state.get("facts", {}))
        todo = [lk.model_dump() for lk in plan.lookups if not facts.get(lk.name, {}).get("found")]
        if todo:
            facts.update(await filings.lookup(todo))
        missing = [lk.name for lk in plan.lookups if not facts.get(lk.name, {}).get("found")]
        return {"facts": facts, "missing": missing, "trace": state["trace"] + ["fetch"]}

    async def revise_node(state: DeskState) -> dict:
        plan = Plan.model_validate(state["plan"])
        new = await planner.revise(state["question"], plan, state["missing"], companies)
        out = {"revisions": state.get("revisions", 0) + 1, "trace": state["trace"] + ["revise"],
               "plan_changed": new is not None and new.model_dump() != state["plan"]}
        if out["plan_changed"]:
            out["plan"] = new.model_dump()
        return out

    def route_after_plan(state: DeskState) -> Literal["fetch", "abstain"]:
        return "fetch" if state["plan"].get("answerable", True) and state["plan"].get("lookups") else "abstain"

    def route_after_fetch(state: DeskState) -> Literal["compute", "write", "revise", "abstain"]:
        if state["missing"]:
            return "revise" if state.get("revisions", 0) < max_revisions else "abstain"
        comp = state["plan"].get("compute")
        if comp:
            units = {state["facts"][n]["unit"] for n in comp["args"].values()}
            if len(units) > 1:
                return "abstain"
            return "compute"
        return "write"

    def route_after_revise(state: DeskState) -> Literal["fetch", "abstain"]:
        if not state.get("plan_changed") or not state["plan"].get("answerable", True):
            return "abstain"
        return "fetch"

    async def compute_node(state: DeskState) -> dict:
        comp = state["plan"]["compute"]
        args = {p: float(state["facts"][n]["value"]) for p, n in comp["args"].items()}
        res = await quant.compute(comp["op"], args, state["question"])
        return {"calc": res.to_dict(), "trace": state["trace"] + ["compute"]}

    def write_node(state: DeskState) -> dict:
        plan, facts = state["plan"], state["facts"]
        used = [facts[lk["name"]] for lk in plan["lookups"]]
        cites = sorted({f"{f['doc_id']} § {f['section']}" for f in used})
        evidence = "; ".join(
            f"{f['metric']}{' ' + f['year'] if f.get('year') else ''} = {_fmt(f['value'])} {f['unit']}".strip()
            for f in used)
        if state.get("calc"):
            c = state["calc"]
            unit = _result_unit(c["op"], {n: facts[n]["unit"] for n in plan["compute"]["args"].values()})
            value = c["value"]
            answer = f"{_fmt(value)}{'' if unit in ('%', 'x') else ' '}{unit} ({c['op']} of {evidence})."
        else:
            f = used[0]
            value, unit = f["value"], f["unit"]
            answer = f"{_fmt(value)}{'' if unit in ('%', 'x') else ' '}{unit} ({evidence})."
        return {"answer": f"{answer} Sources: {', '.join(cites)}", "value": value, "unit": unit,
                "citations": cites, "abstained": False, "trace": state["trace"] + ["write"]}

    def abstain_node(state: DeskState) -> dict:
        plan = state.get("plan", {})
        if not plan.get("answerable", True) or not plan.get("lookups"):
            reason = plan.get("reason") or "the question is outside the reports"
        elif state.get("missing"):
            reason = "not found in the reports: " + ", ".join(state["missing"])
        else:
            comp = plan["compute"]
            units = sorted({state["facts"][n]["unit"] for n in comp["args"].values()})
            reason = "the figures are in different units: " + " vs ".join(units)
        return {"answer": f"{ABSTAIN}: {reason}.", "value": None, "unit": None, "citations": [],
                "abstained": True, "reason": reason, "trace": state.get("trace", []) + ["abstain"]}

    g = StateGraph(DeskState)
    g.add_node("plan", plan_node)
    g.add_node("fetch", fetch_node)
    g.add_node("revise", revise_node)
    g.add_node("compute", compute_node)
    g.add_node("write", write_node)
    g.add_node("abstain", abstain_node)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route_after_plan)
    g.add_conditional_edges("fetch", route_after_fetch)
    g.add_conditional_edges("revise", route_after_revise)
    g.add_edge("compute", "write")
    g.add_edge("write", END)
    g.add_edge("abstain", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


async def ask(graph, question: str, thread_id: str = "default") -> dict[str, Any]:
    return await graph.ainvoke({"question": question}, {"configurable": {"thread_id": thread_id}})
