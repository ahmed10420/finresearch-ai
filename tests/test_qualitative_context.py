from types import SimpleNamespace
from finresearch.schemas import Chunk, Plan
from finresearch.agents.qualitative import retrieve_qualitative, topics_for
from finresearch.agents.common import AgentContext
from finresearch.agents.extractor import extract_node
from finresearch.agents.verifier import check

class Retriever:
    def __init__(self): self.calls=[]
    def resolve_company(self, s): return s
    def search_multi(self, queries, k, filters, rerank_query):
        self.calls.append((queries, filters))
        return [Chunk(chunk_id=f"{co}-{yr}", doc_name=f"{co}_{yr}", company=co, fiscal_year=yr, page=0, text="Business risks") for co,yr in [("Apple",2024),("Apple",2025),("Microsoft",2024)]]

def test_strict_scope_and_topics():
    ctx=AgentContext(llm=None,retriever=Retriever())
    plan=Plan(entities=["Apple"],fiscal_years=[2024],question_type="qualitative")
    st={"plan":plan,"question":"Explain revenue growth drivers and foreign exchange and supply chain risks", "scope":{"company":"Apple","fiscal_year":2024}}
    result=extract_node(st,ctx)
    assert len(ctx.retriever.calls)>=3
    assert all(f["fiscal_year"]==2024 for _,f in ctx.retriever.calls)
    assert [c.chunk_id for c in result["passages"]]==["Apple-2024"]
    assert not check({**st,**result},ctx)

def test_mixed_topics_and_entities():
    ctx=AgentContext(llm=None,retriever=Retriever())
    plan=Plan(entities=["Apple","Microsoft"], fiscal_years=[2024], metrics=["revenue"],qualitative_queries=["business strategy"])
    st={"plan":plan,"question":"Compare revenue and business strategy", "scope":{}}
    passages, evidence=retrieve_qualitative(st,ctx)
    assert {c.company for c in passages}=={"Apple","Microsoft"}
    assert len(evidence)==2
    assert topics_for(Plan(metrics=["revenue"]),"Compare revenue growth of Apple and Microsoft")==[]

def test_verifier_flags_out_of_scope_and_missing():
    ctx=AgentContext(llm=None,retriever=Retriever())
    plan=Plan(entities=["Apple"], fiscal_years=[2024],question_type="qualitative")
    st={"plan":plan,"question":"Risks", "chunks":{},"qualitative_evidence":[{"company":"Apple","year":2024,"topic":"risk","chunk_ids":["bad"]},{"company":"Apple","year":2024,"topic":"strategy","chunk_ids":[]}]}
    assert {i.code for i in check(st,ctx)} >= {"QUAL_SCOPE_MISMATCH","QUAL_EVIDENCE_MISSING"}
