"""Filing corpus: section-aware loading, BM25 search and fact extraction.

Facts come from two places. Table rows are read cell by cell, so a number keeps
its row label, column (year) and unit. Prose facts are matched by a phrase and
the first number after it. Every fact carries its document and section, which is
what the supervisor cites and what the verifier checks answers against.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
NUM = r"[-+]?\d[\d,]*(?:\.\d+)?"
TOKEN = re.compile(r"[a-z0-9&]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def to_float(s: str) -> float:
    return float(s.replace(",", "").replace("+", ""))


@dataclass
class Section:
    doc_id: str
    company: str
    title: str
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc_id} § {self.title}"


@dataclass
class Fact:
    company: str
    metric: str
    year: str | None
    value: float
    unit: str
    doc_id: str
    section: str
    quote: str
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"company": self.company, "metric": self.metric, "year": self.year, "value": self.value,
                "unit": self.unit, "doc_id": self.doc_id, "section": self.section, "quote": self.quote}


def _front_matter(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        head, _, text = text[3:].partition("---")
        for line in head.strip().splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta, text


def load_sections(data_dir: Path = DATA_DIR) -> list[Section]:
    sections = []
    for path in sorted(Path(data_dir).glob("*.md")):
        meta, body = _front_matter(path.read_text())
        title, buf = "Overview", []
        for line in body.splitlines():
            if line.startswith("## "):
                if buf:
                    sections.append(Section(meta["doc_id"], meta["company"], title, "\n".join(buf).strip()))
                title, buf = line[3:].strip(), []
            elif not line.startswith("# "):
                buf.append(line)
        if buf:
            sections.append(Section(meta["doc_id"], meta["company"], title, "\n".join(buf).strip()))
    return sections


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.toks = [tokens(d) for d in docs]
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        self.df = Counter(t for doc in self.toks for t in set(doc))
        self.tf = [Counter(doc) for doc in self.toks]
        self.k1, self.b, self.n = k1, b, len(docs)

    def score(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for tf, doc in zip(self.tf, self.toks, strict=False):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (self.n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
            out.append(s)
        return out


def _unit_from(label: str, default: str) -> str:
    m = re.search(r"\(([^)]*)\)", label)
    return m.group(1).strip() if m else default


def table_facts(sec: Section) -> list[Fact]:
    lines = [ln for ln in sec.text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return []
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    facts = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        label = cells[0]
        for col, cell in zip(header[1:], cells[1:], strict=False):
            m = re.fullmatch(rf"({NUM})\s*(%|x)?", cell)
            if not m:
                continue
            year = (re.search(r"FY\d{4}", col) or [None])[0]
            col_metric = re.sub(r"FY\d{4}\s*", "", col).strip()
            metric = f"{label} {col_metric}".strip() if col_metric and col_metric.lower() not in ("change",) else label
            if col_metric.lower() == "change":
                continue
            unit = m.group(2) or _unit_from(col if "(" in col else label, "")
            facts.append(Fact(sec.company, re.sub(r"\s*\([^)]*\)", "", metric).strip(), year, to_float(m.group(1)),
                              unit, sec.doc_id, sec.title, ln.strip()))
    return facts


class Corpus:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.sections = load_sections(data_dir)
        self.bm25 = BM25([f"{s.company} {s.title} {s.text}" for s in self.sections])
        self.facts = [f for s in self.sections for f in table_facts(s)]
        self.companies = sorted({s.company for s in self.sections})

    def search(self, query: str, k: int = 3, company: str | None = None) -> list[tuple[Section, float]]:
        scores = self.bm25.score(query)
        ranked = sorted(zip(self.sections, scores, strict=False), key=lambda x: -x[1])
        if company:
            ranked = [r for r in ranked if r[0].company == company]
        return [r for r in ranked[:k] if r[1] > 0]

    def lookup(self, company: str, metric: str, year: str | None = None) -> Fact | None:
        """Best fact for (company, metric, year): table cells first, then prose."""
        want = set(tokens(metric))
        best, best_score = None, 0.0
        for f in self.facts:
            if f.company != company or (year and f.year and f.year != year):
                continue
            have = set(tokens(f.metric))
            score = len(want & have) / len(want | have) if want else 0
            if f.year is None and year:
                score *= 0.9
            if score > best_score:
                best, best_score = f, score
        if best and best_score >= 0.5:
            return best
        return self._prose_lookup(company, metric, year)

    def _prose_lookup(self, company: str, metric: str, year: str | None) -> Fact | None:
        pattern = re.compile(rf"{re.escape(metric)}[^.\d]*?(?:of|was|were|to|at|reached|stood at)?\s*"
                             rf"(USD|INR)?\s*({NUM})\s*(%|GW|crore|million|billion|basis points|x)?", re.I)
        for sec, _ in self.search(f"{company} {metric}", k=6, company=company):
            for sentence in re.split(r"(?<=[.])\s+", sec.text):
                m = pattern.search(sentence)
                if not m:
                    continue
                if year and re.search(r"FY\d{4}|fiscal \d{4}", sentence) and year[2:] not in sentence:
                    continue
                unit = " ".join(x for x in (m.group(1), m.group(3)) if x)
                return Fact(company, metric, year, to_float(m.group(2)), unit, sec.doc_id, sec.title, sentence.strip())
        return None
