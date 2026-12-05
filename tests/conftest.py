"""Doubles de test : faux LLM scripte et faux retriever (aucun reseau, aucun modele)."""
import re

import pytest

from finresearch.schemas import Chunk

INCOME = """Consolidated Statements of Income
| (In millions) | 2022 | 2021 |
| --- | --- | --- |
| Net sales | 1,200.5 | 1,000.0 |
| Net income | 150.2 | 100.0 |"""


def make_chunk(text=INCOME, company="ACME", fy=2022, page=41, kind="table", doc="ACME_2022_10K", n=0):
    return Chunk(chunk_id=f"{doc}::p{page}::c{n}", doc_name=doc, company=company, fiscal_year=fy, page=page,
                 kind=kind, section="income statement", text=text)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search_multi(self, queries, k=6, filters=None, rerank_query=None):
        out = [c for c in self.chunks if not filters or filters.get("company") in (None, c.company)]
        if filters and filters.get("doc_name"):
            out = [c for c in out if c.doc_name == filters["doc_name"]]
        return out[:k]

    def search(self, query, k=5, filters=None):
        return self.search_multi([query], k, filters)

    def resolve_company(self, name):
        n = re.sub(r"[^a-z0-9]", "", name.lower())
        for c in {c.company for c in self.chunks}:
            if re.sub(r"[^a-z0-9]", "", c.lower()) in n or n in re.sub(r"[^a-z0-9]", "", c.lower()):
                return c
        return None

    def latest_year(self, company):
        ys = [c.fiscal_year for c in self.chunks if c.company == company]
        return max(ys) if ys else None


class FakeLLM:
    """Repond selon le role (planner / extracteur / redacteur). `hallucinate` : valeur fausse tant qu'il n'y a pas de retour du Verifier."""

    def __init__(self, plan=None, hallucinate=False, always_wrong=False):
        self.plan = plan or {"entities": ["ACME"], "fiscal_years": [2022], "metrics": ["revenue", "net_income"],
                             "computations": ["yoy_growth:revenue", "net_margin"], "answer_unit": "%", "question_type": "comparison"}
        self.hallucinate, self.always_wrong = hallucinate, always_wrong
        self.calls = 0

    def complete_json(self, system, user, **kw):
        self.calls += 1
        if "financial retrieval relevance grader" in system.lower():
            return {
                "accepted": [1],
                "reason": "Mock grader: relevant test evidence"
            }
        if "PLANNER" in system:
            return self.plan
        if "extract figures" in system:
            retry = "Previous attempt failed" in user
            wrong = self.always_wrong or (self.hallucinate and not retry)
            year = int(re.search(r"Fiscal year: (\d+)", user).group(1))
            vals = []
            table = {2022: {"revenue": 1200.5, "net_income": 150.2}, 2021: {"revenue": 1000.0}}[year]
            for m, v in table.items():
                if f"- {m}:" in user:
                    if wrong and m == "revenue" and year == 2022:
                        v = 1250.0  # hallucination : absent du passage
                    vals.append({"metric": m, "value": v, "scale": "millions", "period": year, "source": "S1", "quote": f"{m} {v}"})
            return {"values": vals, "not_found": []}
        if "WRITER" in system:
            if "Revenue" in user or "revenue" in user:
                return {"answer": "ACME's net sales rose 20.05% to 1,200.5 M in 2022 [S1], with a net margin of 12.51% [S1].",
                        "analysis": "Growth and profitability both improved.", "limitations": []}
        return {"answer": "Pas de donnees.", "analysis": "", "limitations": []}


@pytest.fixture
def chunk():
    return make_chunk()
