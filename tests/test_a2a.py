import httpx

from desk.filings_agent import FilingsExecutor


async def test_agent_card_is_served_at_the_well_known_path(card_app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=card_app), base_url="http://filings.test") as c:
        r = await c.get("/.well-known/agent-card.json")
    card = r.json()
    assert r.status_code == 200
    assert card["name"] == "filings-agent"
    assert card["skills"][0]["id"] == "fact-lookup"


async def test_lookup_round_trip_over_a2a(filings):
    out = await filings.lookup([
        {"name": "rev", "company": "Kestrel Payments Inc", "metric": "net revenue", "year": "FY2025"},
        {"name": "nope", "company": "Kestrel Payments Inc", "metric": "number of rockets", "year": "FY2025"},
    ])
    assert out["rev"]["found"] and out["rev"]["value"] == 1236 and out["rev"]["section"] == "Results of Operations"
    assert out["nope"] == {"name": "nope", "found": False}
    assert len(filings.latencies_ms) == 1


def test_executor_batches_lookups(corpus):
    res = FilingsExecutor(corpus).answer({"lookups": [
        {"name": "a", "company": "Northwind Turbines Ltd", "metric": "order book"},
        {"name": "b", "company": "Aravalli Foods Ltd", "metric": "EBITDA", "year": "FY2024"}]})
    assert [r["value"] for r in res] == [5.6, 870]
