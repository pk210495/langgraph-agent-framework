import pytest

from desk.corpus import BM25


@pytest.mark.parametrize("company,metric,year,value,unit", [
    ("Kestrel Payments Inc", "net revenue", "FY2024", 1042, "USD million"),
    ("Kestrel Payments Inc", "net revenue", "FY2025", 1236, "USD million"),
    ("Northwind Turbines Ltd", "Total EBITDA margin", "FY2025", 14.4, "%"),
    ("Aravalli Foods Ltd", "revenue from operations", "FY2025", 6480, "INR crore"),
    ("Northwind Turbines Ltd", "order book", None, 5.6, "GW"),
    ("Aravalli Foods Ltd", "borrowings", None, 210, "INR crore"),
])
def test_lookup_reads_tables_and_prose(corpus, company, metric, year, value, unit):
    fact = corpus.lookup(company, metric, year)
    assert fact is not None
    assert fact.value == value and fact.unit == unit


def test_every_fact_carries_its_source(corpus):
    for f in corpus.facts:
        assert f.doc_id and f.section and f.quote


def test_unknown_metric_and_year_are_not_guessed(corpus):
    assert corpus.lookup("Kestrel Payments Inc", "net revenue", "FY2023") is None
    assert corpus.lookup("Aravalli Foods Ltd", "employees") is None


def test_lookup_never_crosses_companies(corpus):
    fact = corpus.lookup("Kestrel Payments Inc", "EBITDA", "FY2025")
    assert fact.company == "Kestrel Payments Inc"


def test_bm25_ranks_the_matching_section_first():
    bm = BM25(["cash flow and liquidity", "fraud losses basis points", "segment revenue"])
    scores = bm.score("fraud losses")
    assert scores.index(max(scores)) == 1
