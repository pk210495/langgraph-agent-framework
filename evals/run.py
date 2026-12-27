"""Run the golden set against a real A2A server and write evals/RESULTS.md.

    python evals/run.py                                  # gold plans, local quant: no API key
    python evals/run.py --planner claude --quant claude  # Claude plans, Agent SDK quant

The filings agent is started as a separate uvicorn process, so every lookup is a
real HTTP round trip over A2A JSON-RPC.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from desk.corpus import Corpus  # noqa: E402
from desk.filings_agent import FilingsClient  # noqa: E402
from desk.graph import ask, build_graph  # noqa: E402
from desk.planner import ClaudePlanner, GoldPlanner  # noqa: E402
from desk.quant import ClaudeQuantAgent, LocalQuantAgent  # noqa: E402


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def wait_up(url: str) -> None:
    async with httpx.AsyncClient() as c:
        for _ in range(100):
            try:
                if (await c.get(url + ".well-known/agent-card.json")).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.1)
    raise RuntimeError("filings agent did not start")


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


async def run(args) -> dict:
    rows = [json.loads(x) for x in (ROOT / "evals" / "golden.jsonl").read_text().splitlines() if x.strip()]
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    env = {**os.environ, "OTEL_INSTRUMENTATION_A2A_SDK_ENABLED": "false"}
    proc = subprocess.Popen([sys.executable, "-m", "desk.filings_agent", "--port", str(port)],
                            cwd=ROOT / "src", env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        await wait_up(url)
        corpus = Corpus()
        filings = FilingsClient(url)
        planner = GoldPlanner({r["question"]: r["plan"] for r in rows}) if args.planner == "gold" else ClaudePlanner()
        quant = LocalQuantAgent() if args.quant == "local" else ClaudeQuantAgent()
        graph = build_graph(planner, filings, quant, corpus.companies)
        per_q, t_all = [], time.perf_counter()
        for _ in range(args.repeats):
            for r in rows:
                t0 = time.perf_counter()
                out = await ask(graph, r["question"], f"{r['id']}-{time.perf_counter_ns()}")
                exp = r["expect"]
                if exp.get("abstain"):
                    ok = bool(out["abstained"])
                else:
                    ok = (not out["abstained"] and out["unit"] == exp["unit"]
                          and abs(out["value"] - exp["value"]) <= 1e-3 * max(1, abs(exp["value"])))
                per_q.append({"id": r["id"], "ok": ok, "abstain_expected": bool(exp.get("abstain")),
                              "abstained": bool(out["abstained"]), "cited": bool(out["citations"]),
                              "ms": (time.perf_counter() - t0) * 1000, "steps": len(out["trace"])})
        wall = time.perf_counter() - t_all
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    answerable = [p for p in per_q if not p["abstain_expected"]]
    answered = [p for p in per_q if not p["abstained"]]
    return {
        "planner": args.planner, "quant": args.quant, "questions": len(rows), "runs": len(per_q),
        "accuracy": sum(p["ok"] for p in answerable) / len(answerable),
        "abstention_accuracy": sum(p["abstained"] == p["abstain_expected"] for p in per_q) / len(per_q),
        "cited_when_answered": sum(p["cited"] for p in answered) / max(1, len(answered)),
        "a2a_p50_ms": statistics.median(filings.latencies_ms), "a2a_p95_ms": pct(filings.latencies_ms, 0.95),
        "question_p50_ms": statistics.median(p["ms"] for p in per_q),
        "question_p95_ms": pct([p["ms"] for p in per_q], 0.95),
        "a2a_calls": len(filings.latencies_ms), "wall_s": wall,
        "machine": f"{platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["gold", "claude"], default="gold")
    ap.add_argument("--quant", choices=["local", "claude"], default="local")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--write", action="store_true", help="write evals/RESULTS.md")
    args = ap.parse_args()
    res = asyncio.run(run(args))
    print(json.dumps(res, indent=2))
    if args.write:
        (ROOT / "evals" / "RESULTS.md").write_text(
            "# Eval results\n\n"
            f"Measured {time.strftime('%Y-%m-%d')} on {res['machine']}, planner `{res['planner']}`, "
            f"quant `{res['quant']}`, {res['questions']} questions x {args.repeats} runs, filings agent in a "
            "separate process over A2A JSON-RPC on localhost.\n\n"
            "| metric | value |\n|---|---|\n"
            f"| answer accuracy (answerable questions) | {res['accuracy']:.1%} |\n"
            f"| abstention accuracy (all questions) | {res['abstention_accuracy']:.1%} |\n"
            f"| answers with a citation | {res['cited_when_answered']:.1%} |\n"
            f"| A2A round trip p50 / p95 | {res['a2a_p50_ms']:.1f} / {res['a2a_p95_ms']:.1f} ms |\n"
            f"| whole question p50 / p95 | {res['question_p50_ms']:.1f} / {res['question_p95_ms']:.1f} ms |\n"
            f"| A2A calls | {res['a2a_calls']} |\n\n"
            "With gold plans these numbers test fetching, calculation, unit checks, abstention and citations, "
            "not planning: the plans are hand-written. Planning quality needs `--planner claude`.\n")


if __name__ == "__main__":
    main()
