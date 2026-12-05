from types import SimpleNamespace
from finresearch.agents.retrieval_grader import grade, rewrite_query
from finresearch.agents.qualitative import topics_for
from finresearch.schemas import Plan

class LLM:
    def __init__(self, ids): self.ids=ids
    def complete_json(self,*a,**kw): return {"accepted": self.ids,"reason":"test"}

def test_grader_rejects_irrelevant_and_invalid_ids():
    hits=[SimpleNamespace(text="generic innovation"),SimpleNamespace(text="services sales increased")]
    ctx=SimpleNamespace(llm=LLM([2]))
    assert grade(ctx,"revenue growth drivers","ACME",2024,hits)[0]==hits[1:]
    ctx.llm=LLM([99])
    assert grade(ctx,"revenue growth drivers","ACME",2024,hits)[0]==[]

def test_rewrite_growth_target():
    q=rewrite_query("ACME",2024,"revenue growth drivers","old","missing",retry=True)
    assert "ACME" in q and "2024" in q and "segment" in q and "prior year" in q

def test_explicit_topics_not_collapsed():
    plan=Plan(qualitative_queries=["growth drivers and financial risks"],question_type="qualitative")
    topics=topics_for(plan,"Explain factors driving revenue growth and foreign exchange, supply chain and competition risks")
    assert len(topics)==4
