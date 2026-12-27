# Analyst desk: LangGraph + A2A + Claude Agent SDK

[![ci](https://github.com/pk210495/langgraph-agent-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/pk210495/langgraph-agent-framework/actions/workflows/ci.yml)

A multi-agent system that answers numeric questions about company annual reports, built to show three agent stacks working together:

- **LangGraph** runs the supervisor: a typed state graph with conditional routing, one bounded revision loop and per-thread checkpointing.
- **A2A** (Agent2Agent protocol, `a2a-sdk` 1.x) connects the supervisor to a separate **filings agent** that owns the documents. It publishes an agent card and answers JSON lookups over JSON-RPC.
- **Claude Agent SDK** powers the **quant agent**. Its only tools are four arithmetic functions served as in-process MCP tools; shell and file tools are switched off.

The rule that holds it together: **the model plans, but never supplies a number.** Facts come from the filings agent with their source section, arithmetic comes from tool calls, and the answer is written from those values. If a fact is missing or two figures are in different currencies, the desk abstains instead of guessing.

## Architecture

```mermaid
flowchart LR
  Q[Question] --> P[plan<br/>Claude: typed Plan JSON]
  P -->|answerable| F[fetch]
  P -->|not answerable| X[abstain]
  F <-->|A2A JSON-RPC| FA[(Filings agent<br/>separate process<br/>agent card + BM25 + table facts)]
  F -->|fact missing| R[revise plan, once] --> F
  R -->|no better plan| X
  F -->|units differ| X
  F --> C[compute]
  C <-->|Claude Agent SDK<br/>in-process MCP tools| QA[Quant agent]
  C --> W[write: value + unit + citations]
  F -->|single fact| W
```

| Part | File | Notes |
|---|---|---|
| Supervisor graph | [src/desk/graph.py](src/desk/graph.py) | `StateGraph` with plan, fetch, revise, compute, write and abstain nodes; `InMemorySaver` checkpointer |
| Planner | [src/desk/planner.py](src/desk/planner.py) | Pydantic `Plan` schema; `ClaudePlanner` (Messages API) and `GoldPlanner` (hand-written plans for CI) |
| Filings agent | [src/desk/filings_agent.py](src/desk/filings_agent.py) | A2A server (agent card at `/.well-known/agent-card.json`) and the client the supervisor uses |
| Corpus | [src/desk/corpus.py](src/desk/corpus.py) | Section-aware loader, BM25, table cells read with their row, year and unit, prose fallback |
| Quant agent | [src/desk/quant.py](src/desk/quant.py) | `ClaudeQuantAgent` (Agent SDK, MCP tools, result re-checked against the tool) and `LocalQuantAgent` |

## Results

Measured on this repo's CI-sized eval: 19 questions over three fictional annual reports (15 answerable, including growth rates, margins, differences and ratios; 4 that must be refused: a cross-currency comparison, a missing year, a missing metric and a forecast). The filings agent ran as a separate process, so every lookup was a real A2A round trip over HTTP. Full table: [evals/RESULTS.md](evals/RESULTS.md).

| metric | gold plans, local quant |
|---|---|
| answer accuracy | 100% (15/15, 5 runs each) |
| abstention accuracy | 100% (19/19) |
| answers with a citation | 100% |
| A2A round trip, p50 / p95 | 2.3 / 2.9 ms on localhost |
| whole question, p50 / p95 | 4.8 / 5.6 ms |

**What this does and does not show.** The plans in this run are hand-written, so the table tests everything after planning: A2A transport, fact lookup, unit checks, the revision loop, arithmetic, abstention and citations. It says nothing about how well Claude plans. That run (`--planner claude --quant claude`) needs an API key and has not been run yet; its numbers will go in the same file when it is.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q                      # 24 tests, offline
python evals/run.py --write    # starts the filings agent as its own process and runs the eval set
```

With Claude (`ANTHROPIC_API_KEY` set, and the Claude Code CLI for the Agent SDK):

```bash
filings-agent --port 9101 &                     # A2A server in its own process
desk ask "How fast did Aravalli's EBITDA grow in FY2025?" --filings-url http://localhost:9101/
python evals/run.py --planner claude --quant claude --write
```

Example answer (gold plan, from the eval run):

```text
15.4% (pct_change of EBITDA FY2024 = 870 INR crore; EBITDA FY2025 = 1,004 INR crore). Sources: aravalli_fy2025 § Financial Highlights
```

## Design decisions

- **Typed plans instead of free-form tool use in the supervisor.** The plan is a Pydantic model, so a bad plan fails validation before any agent is called, and the graph's routing is plain code you can test.
- **The filings agent is a separate service.** It owns its data and could be run by another team; the supervisor only knows its agent card. Lookups are batched, one A2A round trip per plan.
- **Units are checked before arithmetic.** Subtracting USD from INR is refused, not computed.
- **One revision, then abstain.** When a fact is not found, the planner gets one chance to reword the metric. A loop that keeps trying is how agents end up inventing numbers.
- **The Agent SDK worker is boxed in.** `tools=[]` removes the built-in tools, `allowed_tools` lists only the four MCP tools, and the reported value is recomputed and must match the tool's result.
- **Offline first.** Every component has a model-free path, so CI covers the whole graph without an API key.

## Limitations

- The corpus is three short synthetic reports. Real filings need PDF and table parsing that this repo does not attempt.
- Fact extraction is rule-based: table cells and simple prose patterns. A metric worded differently from the report fails the lookup and relies on the planner's revision.
- One compute step per question; multi-step calculations would need a small program, as in [fin-llm-tune](https://github.com/pk210495/fin-llm-tune).

The earlier Streamlit + Azure version of this repo is in the git history before December 2026.

MIT License.
