import json
from pathlib import Path

import httpx
import pytest

from desk.corpus import Corpus
from desk.filings_agent import FilingsClient, build_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def corpus():
    return Corpus()


@pytest.fixture(scope="session")
def golden():
    return [json.loads(line) for line in (ROOT / "evals" / "golden.jsonl").read_text().splitlines() if line.strip()]


@pytest.fixture
def filings(corpus):
    app = build_app("http://filings.test/", corpus)
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://filings.test")
    return FilingsClient("http://filings.test/", http)


@pytest.fixture
def card_app(corpus):
    return build_app("http://filings.test/", corpus)
