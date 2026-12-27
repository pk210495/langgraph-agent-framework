"""`desk ask "question"` runs the full desk with Claude planning.

The filings agent runs in-process unless --filings-url points at a running A2A server
(`filings-agent --port 9101`).
"""
from __future__ import annotations

import argparse
import asyncio
import json

import httpx

from .corpus import Corpus
from .filings_agent import FilingsClient, build_app
from .graph import ask, build_graph
from .planner import ClaudePlanner
from .quant import ClaudeQuantAgent, LocalQuantAgent


def make_filings(url: str | None, corpus: Corpus) -> FilingsClient:
    if url:
        return FilingsClient(url)
    app = build_app("http://filings.local/", corpus)
    return FilingsClient("http://filings.local/",
                         httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://filings.local"))


def main() -> None:
    ap = argparse.ArgumentParser(prog="desk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--filings-url")
    a.add_argument("--quant", choices=["local", "claude"], default="claude")
    a.add_argument("--json", action="store_true")
    args = ap.parse_args()

    corpus = Corpus()
    quant = ClaudeQuantAgent() if args.quant == "claude" else LocalQuantAgent()
    graph = build_graph(ClaudePlanner(), make_filings(args.filings_url, corpus), quant, corpus.companies)
    out = asyncio.run(ask(graph, args.question))
    if args.json:
        keys = ("answer", "value", "unit", "citations", "abstained", "trace", "calc")
        print(json.dumps({k: out.get(k) for k in keys}, indent=2))
    else:
        print(out["answer"])


if __name__ == "__main__":
    main()
