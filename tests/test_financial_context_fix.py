"""Regression tests for financial table context (no API or embeddings)."""
from types import SimpleNamespace

import pytest

from finresearch.schemas import Chunk, Plan
from finresearch.agents.common import AgentContext
from finresearch.agents.extractor import extract_node
from finresearch.agents.calculator import compute_calcs
from finresearch.agents.verifier import check
from finresearch.retrieval.financial_context import table_scale, is_pro_forma


def _chunk(doc, company, idx, kind, text):
    return Chunk(chunk_id=f"{doc}::p0::c{idx}", doc_name=doc,
                 company=company, fiscal_year=2024, page=0, kind=kind,
                 section="income statement", text=text)


def _fixture():
    a = "AAPL_2024_10K"
    m = "MSFT_2024_10K"
    chunks = [
        _chunk(a, "Apple", 151, "text",
               "CONSOLIDATED STATEMENTS OF OPERATIONS\n"
               "(In millions, except number of shares, which are reflected in thousands, and per-share amounts)"),
        _chunk(a, "Apple", 152, "table",
               "| Years ended |\n| September 28, 2024 | September 30, 2023 | September 24, 2022 |\n"
               "| Total net sales | 391,035 | 383,285 | 394,328 |"),
        _chunk(m, "Microsoft", 270, "text",
               "ITEM 8. FINANCIAL STATE MENTS AND SUPPLEMENTARY DATA\nINC OME STATEMENTS"),
        _chunk(m, "Microsoft", 271, "table",
               "| (In millions, except per share amounts) |\n| Year Ended June 30, | 2024 | 2023 | 2022 |\n"
               "| Total revenue | 245,122 | 211,915 | 198,270 |"),
        _chunk(m, "Microsoft", 364, "text",
               "Following are the supplemental consolidated financial results on an unaudited pro forma basis:"),
        _chunk(m, "Microsoft", 365, "table",
               "| (In millions, except per share amounts) |\n| Year Ended June 30, | 2024 | 2023 |\n"
               "| Revenue | 247,442 | 219,790 |"),
    ]
    corpus = SimpleNamespace(chunks=chunks, by_id={c.chunk_id: c for c in chunks},
                             resolve_company=lambda x: x)
    retriever = SimpleNamespace(corpus=corpus, resolve_company=lambda x: x)
    ctx = AgentContext(llm=None, retriever=retriever)
    plan = Plan(entities=["Apple", "Microsoft"], fiscal_years=[2023, 2024],
                metrics=["revenue"], computations=["yoy_growth:revenue"])
    state = {"question": "Compare Apple and Microsoft revenue growth from 2023 to 2024",
             "plan": plan, "scope": {}}
    return corpus, ctx, state


def test_neighbor_unit_and_pro_forma():
    corpus, _, _ = _fixture()
    assert table_scale(corpus, corpus.by_id["AAPL_2024_10K::p0::c152"]) == "millions"
    assert is_pro_forma(corpus, corpus.by_id["MSFT_2024_10K::p0::c365"])


def test_reported_revenue_and_growth():
    corpus, ctx, state = _fixture()
    extracted = extract_node(state, ctx)
    assert len(extracted["values"]) == 4
    assert not check({**state, **extracted}, ctx)
    calcs = compute_calcs(state["plan"], extracted["values"])
    actual = {c.entity: c.value for c in calcs if c.status == "ok"}
    assert actual["Apple"] == pytest.approx(2.021994077514121)
    assert actual["Microsoft"] == pytest.approx(15.66996201307128)


def test_verifier_rejects_both_regressions():
    corpus, ctx, state = _fixture()
    extracted = extract_node(state, ctx)
    values = dict(extracted["values"])
    values["Apple|2024|revenue"] = values["Apple|2024|revenue"].model_copy(
        update={"scale": "units"})
    cid = "MSFT_2024_10K::p0::c365"
    values["Microsoft|2024|revenue"] = values["Microsoft|2024|revenue"].model_copy(
        update={"value": 247442, "chunk_id": cid})
    bad_state = {**state, **extracted, "values": values,
                 "chunks": {**extracted["chunks"], cid: corpus.by_id[cid]}}
    codes = {i.code for i in check(bad_state, ctx)}
    assert {"UNIT_MISMATCH", "PRO_FORMA", "REPORTED_REVENUE_MISMATCH"} <= codes
