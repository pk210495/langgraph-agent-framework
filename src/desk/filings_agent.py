"""Filings agent, served over A2A (Agent2Agent protocol, a2a-sdk 1.x).

It owns the filing corpus. A peer sends a JSON lookup request as a data part:
  {"lookups": [{"name": "rev25", "company": "...", "metric": "net revenue", "year": "FY2025"}]}
and gets back one data part per lookup: the fact with its value, unit and source, or
`found: false`. It never guesses a number it cannot point to.
"""
from __future__ import annotations

import json
import time

import httpx
from a2a.client import ClientConfig, create_client
from a2a.helpers.proto_helpers import new_data_part, new_message, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.request_handlers import DefaultRequestHandlerV2
from a2a.server.routes import add_a2a_routes_to_fastapi, create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, Role, SendMessageRequest
from fastapi import FastAPI
from google.protobuf.json_format import MessageToDict

from .corpus import Corpus


def agent_card(url: str) -> AgentCard:
    return AgentCard(
        name="filings-agent",
        description="Looks up facts in company annual reports and returns each with its source section.",
        version="0.2.0",
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(streaming=False),
        skills=[AgentSkill(id="fact-lookup", name="Fact lookup",
                           description="Value, unit and citation for a company metric in a fiscal year",
                           tags=["finance", "retrieval", "citations"])],
        supported_interfaces=[AgentInterface(protocol_binding="JSONRPC", url=url, protocol_version="1.0")],
    )


class FilingsExecutor(AgentExecutor):
    def __init__(self, corpus: Corpus | None = None):
        self.corpus = corpus or Corpus()

    def answer(self, request: dict) -> list[dict]:
        out = []
        for lk in request.get("lookups", []):
            fact = self.corpus.lookup(lk["company"], lk["metric"], lk.get("year"))
            out.append({"name": lk["name"], "found": fact is not None, **(fact.to_dict() if fact else {})})
        return out

    async def execute(self, context: RequestContext, event_queue) -> None:
        request = {}
        for part in context.message.parts:
            if part.HasField("data"):
                request = MessageToDict(part.data)
        if not request:
            request = json.loads(context.get_user_input() or "{}")
        results = self.answer(request)
        await event_queue.enqueue_event(new_message(
            [new_data_part(r) for r in results], context_id=context.context_id, task_id=context.task_id))

    async def cancel(self, context: RequestContext, event_queue) -> None:
        await event_queue.enqueue_event(new_text_message("cancelled", context_id=context.context_id))


def build_app(url: str = "http://localhost:9101/", corpus: Corpus | None = None) -> FastAPI:
    card = agent_card(url)
    handler = DefaultRequestHandlerV2(agent_executor=FilingsExecutor(corpus), task_store=InMemoryTaskStore(),
                                      agent_card=card)
    app = FastAPI(title="filings-agent")
    add_a2a_routes_to_fastapi(app, agent_card_routes=create_agent_card_routes(card),
                              jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/"))
    return app


class FilingsClient:
    """What the supervisor uses: one A2A round trip per batch of lookups."""

    def __init__(self, url: str, httpx_client: httpx.AsyncClient | None = None):
        self.url, self._http, self._client = url, httpx_client, None
        self.latencies_ms: list[float] = []

    async def _get(self):
        if self._client is None:
            http = self._http or httpx.AsyncClient(timeout=30)
            self._client = await create_client(self.url, client_config=ClientConfig(httpx_client=http, streaming=False))
        return self._client

    async def lookup(self, lookups: list[dict]) -> dict[str, dict]:
        client = await self._get()
        msg = new_message([new_data_part({"lookups": lookups})], role=Role.ROLE_USER)
        t0 = time.perf_counter()
        results = {}
        async for resp in client.send_message(SendMessageRequest(message=msg)):
            if resp.HasField("message"):
                for part in resp.message.parts:
                    if part.HasField("data"):
                        d = MessageToDict(part.data)
                        results[d["name"]] = d
        self.latencies_ms.append((time.perf_counter() - t0) * 1000)
        return results


def main() -> None:  # pragma: no cover
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser(description="Serve the filings agent over A2A")
    ap.add_argument("--port", type=int, default=9101)
    a = ap.parse_args()
    uvicorn.run(build_app(f"http://localhost:{a.port}/"), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":  # pragma: no cover
    main()
