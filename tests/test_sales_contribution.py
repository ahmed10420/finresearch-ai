from types import SimpleNamespace
from finresearch.schemas import Chunk, Plan
from finresearch.agents.sales_contribution import contribution_calcs


def scenario(context="CONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)", total="300", source=True):
    prefix = "ACME_2024_10K::p0::c"
    prev = Chunk(chunk_id=prefix+"10", doc_name="ACME_2024_10K", company="ACME", fiscal_year=2024,
                 page=0, kind="text", text=context)
    ch = Chunk(chunk_id=prefix+"11", doc_name=prev.doc_name, company="ACME", fiscal_year=2024,
               page=0, kind="table", text="| Years ended | 2024 | 2023 |\n| Products | $ | 180 | $ | 200 |\n| Services | 120 | 80 |\n| Total net sales | "+total+" | 280 |")
    corpus = SimpleNamespace(by_id={prev.chunk_id:prev, ch.chunk_id:ch})
    ctx = SimpleNamespace(retriever=SimpleNamespace(corpus=corpus))
    state = {"question":"Explain the increase in net sales from FY2023 to FY2024 and the contribution of products and services.",
             "plan":Plan(entities=["ACME"], fiscal_years=[2024], question_type="qualitative"),
             "scope":{"company":"ACME","fiscal_year":2024}, "passages":[ch],
             "qualitative_evidence":[{"company":"ACME","year":2024,"chunk_ids":[ch.chunk_id] if source else []}]}
    return state,ctx,ch


def test_sales_contribution_uses_signed_verified_differences():
    state,ctx,ch = scenario()
    out = contribution_calcs(state,ctx)
    assert {c.name:c.value for c in out} == {"sales_change:products":-20_000_000,"sales_change:services":40_000_000,"sales_change:total":20_000_000}
    assert all(c.unit == "USD" and set(c.input_sources.values()) == {ch.chunk_id} for c in out)


def test_sales_contribution_abstains_without_valid_evidence():
    for kwargs in ({"context":"CONSOLIDATED STATEMENTS OF OPERATIONS"}, {"context":"unaudited pro forma\nCONSOLIDATED STATEMENTS OF OPERATIONS\n(In millions)"}, {"total":"999"}, {"source":False}):
        state,ctx,_ = scenario(**kwargs)
        assert contribution_calcs(state,ctx) == []
    state,ctx,_ = scenario()
    state["question"] = "Explain the contribution of products and services to revenue in FY2024."
    assert contribution_calcs(state,ctx) == []
