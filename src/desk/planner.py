"""Planners turn a question into a typed plan. The plan is all the supervisor needs:
which facts to fetch from the filings agent, and which single calculation to hand
to the quant agent.

- `GoldPlanner` replays hand-written plans from the eval set. It needs no model, so
  CI can test fetching, calculation, verification and citations end to end.
- `ClaudePlanner` asks Claude for the plan as JSON and, when a fact is not found,
  for a revised plan with other metric names.
"""
from __future__ import annotations

import json
import os
from typing import Literal

from pydantic import BaseModel, Field

from .quant import OPS


class Lookup(BaseModel):
    name: str = Field(description="short variable name, e.g. rev_fy25")
    company: str
    metric: str = Field(description="metric as the report words it, e.g. 'net revenue'")
    year: str | None = Field(default=None, description="FY2025, FY2024 or null")


class Compute(BaseModel):
    op: Literal["pct_change", "difference", "ratio", "share_pct"]
    args: dict[str, str] = Field(description="op parameter -> lookup name")


class Plan(BaseModel):
    answerable: bool = True
    reason: str | None = None
    lookups: list[Lookup] = []
    compute: Compute | None = None


class GoldPlanner:
    name = "gold"

    def __init__(self, plans: dict[str, dict]):
        self.plans = plans

    async def plan(self, question: str, companies: list[str]) -> Plan:
        return Plan.model_validate(self.plans[question])

    async def revise(self, question: str, plan: Plan, missing: list[str], companies: list[str]) -> Plan | None:
        return None


PLANNER_SYSTEM = """You plan answers to questions about company annual reports.
Companies available: {companies}.
Return only JSON matching this schema:
{schema}
Rules: fetch every number you need as a lookup; never put a number in the plan.
Use at most one compute step, with op one of {ops} and args mapping the op's parameters
({params}) to lookup names. If the question cannot be answered from annual-report facts,
set answerable to false and give a reason."""


class ClaudePlanner:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5", client=None):
        self.model = os.environ.get("DESK_MODEL", model)
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.AsyncAnthropic()
        return self._client

    def system(self, companies: list[str]) -> str:
        return PLANNER_SYSTEM.format(
            companies=", ".join(companies), schema=json.dumps(Plan.model_json_schema()),
            ops=", ".join(OPS), params="; ".join(f"{k}: {', '.join(v[2])}" for k, v in OPS.items()))

    async def _ask(self, system: str, user: str) -> Plan:
        resp = await self.client.messages.create(
            model=self.model, max_tokens=1024, system=system, messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return Plan.model_validate_json(text[text.find("{"): text.rfind("}") + 1])

    async def plan(self, question: str, companies: list[str]) -> Plan:
        return await self._ask(self.system(companies), question)

    async def revise(self, question: str, plan: Plan, missing: list[str], companies: list[str]) -> Plan | None:
        user = (f"Question: {question}\nYour plan: {plan.model_dump_json()}\n"
                f"These lookups found nothing: {', '.join(missing)}. Return a revised plan that words those "
                "metrics differently, or set answerable to false.")
        return await self._ask(self.system(companies), user)
