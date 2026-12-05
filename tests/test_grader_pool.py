"""Retrieval Grader V2 : jugement groupe, pool partage entre sujets, rejet reel vs erreur technique, retry borne."""
import json

import pytest

from finresearch.agents.common import AgentContext
from finresearch.agents.qualitative import retrieve_qualitative
from finresearch.agents.retrieval_grader import grade_topics, GRADER_SYSTEM
from finresearch.schemas import Chunk, Plan

from conftest import FakeRetriever

TABLE = "| Years ended | 2024 | 2023 |\n| Products | 294,866 | 298,085 |\n| Services | 96,169 | 85,200 |\n| Total net sales | 391,035 | 383,285 |"


def ck(n, text, fy=2024, company="Zeta", kind="text"):
    return Chunk(chunk_id=f"Zeta_{fy}_10K::p0::c{n}", doc_name=f"Zeta_{fy}_10K", company=company, fiscal_year=fy, page=0, kind=kind, text=text)


MDNA = ck(1, "Total net sales increased 2% during 2024 compared to 2023, driven by Services.")
TAB = ck(2, TABLE, kind="table")
RISK = ck(3, "Competition and supply chain concentration are risk factors.")
OLD = ck(4, "FY2023 narrative about net sales.", fy=2023)
TOPICS = ["factors behind increase in total net sales", "contribution of product sales to net sales growth", "contribution of service sales to net sales growth"]


class GraderLLM:
    """Repond au role grader avec un script(user, n_call) -> dict ; compte les appels."""

    def __init__(self, script):
        self.script, self.calls = script, 0

    def complete_json(self, system, user, **kw):
        assert system == GRADER_SYSTEM
        self.calls += 1
        out = self.script(user, self.calls)
        if isinstance(out, Exception):
            raise out
        return out


def state(topics=TOPICS):
    plan = Plan(entities=["Zeta"], fiscal_years=[2024], qualitative_queries=list(topics), question_type="qualitative")
    return {"question": "Explain the increase in Zeta's net sales and the contribution of products and services.", "plan": plan,
            "scope": {"company": "Zeta", "fiscal_year": 2024}}


def ctx(llm, chunks=(MDNA, TAB, RISK, OLD)):
    return AgentContext(llm=llm, retriever=FakeRetriever(list(chunks)))


def by_topic(evidence):
    return {g["topic"]: g for g in evidence}


def test_one_grouped_call_and_shared_chunk_keeps_its_association_to_several_topics(capsys):
    # excerpts retenus (ordre MDNA, TAB, RISK) : le tableau [2] est utile aux sujets 2 ET 3 ; le texte [1] au sujet 1
    llm = GraderLLM(lambda u, n: {"topics": {"1": [1, 2], "2": [2], "3": [2]}, "reason": "table has products, services, total"})
    passages, ev = retrieve_qualitative(state(), ctx(llm))
    g = by_topic(ev)
    assert llm.calls == 1                                                    # 1 appel Grader pour 3 sujets
    assert TAB.chunk_id in g[TOPICS[1]]["chunk_ids"] and TAB.chunk_id in g[TOPICS[2]]["chunk_ids"]
    assert [c.chunk_id for c in passages].count(TAB.chunk_id) == 1           # dedoublonne dans les passages
    assert all(g[t]["searches"] == 1 and g[t]["status"] == "accepted" for t in TOPICS)
    assert OLD.chunk_id not in {c.chunk_id for c in passages}                # contrainte d'exercice


def test_acceptance_for_one_topic_is_never_automatic_for_another():
    llm = GraderLLM(lambda u, n: {"topics": {"1": [1], "2": [2], "3": []}, "reason": "no service evidence"} if n == 1
                    else {"topics": {"1": []}, "reason": "still nothing"})
    _, ev = retrieve_qualitative(state(), ctx(llm))
    g = by_topic(ev)
    assert g[TOPICS[2]]["chunk_ids"] == [] and g[TOPICS[2]]["status"] == "rejected"
    assert g[TOPICS[0]]["chunk_ids"] == [MDNA.chunk_id]


def test_real_rejection_triggers_exactly_one_targeted_retry_on_rejected_topics_only():
    def script(user, n):
        if n == 1:
            return {"topics": {"1": [1], "2": [2], "3": []}, "reason": "nothing for services"}
        assert "contribution of service sales" in user and "contribution of product sales" not in user   # relance ciblee
        return {"topics": {"1": [2]}, "reason": "the consolidated table covers services"}                 # pool deja vu re-juge
    llm = GraderLLM(script)
    _, ev = retrieve_qualitative(state(), ctx(llm))
    g = by_topic(ev)
    assert llm.calls == 2
    assert g[TOPICS[2]]["searches"] == 2 and g[TOPICS[0]]["searches"] == 1 and g[TOPICS[1]]["searches"] == 1
    assert g[TOPICS[2]]["chunk_ids"] == [TAB.chunk_id] and g[TOPICS[2]]["status"] == "accepted"


def test_persistent_rejection_stops_after_one_retry():
    llm = GraderLLM(lambda u, n: {"topics": {"1": []}, "reason": "no"} if n > 1 else {"topics": {"1": [], "2": [], "3": []}, "reason": "no"})
    _, ev = retrieve_qualitative(state(), ctx(llm))
    assert llm.calls == 2 and all(g["status"] == "rejected" and g["chunk_ids"] == [] for g in ev)


@pytest.mark.parametrize("failure", [ValueError("Reponse non JSON"), RuntimeError("timeout"), "bad_ids", "no_topics"])
def test_technical_failure_is_not_a_rejection_and_retries_are_bounded(failure):
    def script(user, n):
        if failure == "bad_ids":
            return {"topics": {"1": [99]}}
        if failure == "no_topics":
            return {"reason": "oops"}
        return failure
    llm = GraderLLM(script)
    passages, ev = retrieve_qualitative(state(), ctx(llm))
    assert llm.calls == 2                                                    # 1 essai + 1 retry technique, pas plus
    assert all(g["status"] == "ungraded" for g in ev)                        # ni « rejected » ni « accepted »
    assert all(g["searches"] == 1 for g in ev)                               # pas de re-recherche pour une panne technique
    assert passages and all(len(g["chunk_ids"]) <= 2 for g in ev)
    assert all("grader unavailable" in g["grading_reason"] for g in ev)


def test_grade_topics_error_without_fallback_reports_error_status():
    llm = GraderLLM(lambda u, n: ValueError("x"))
    res = grade_topics(AgentContext(llm=llm, retriever=None), ["t"], "Zeta", 2024, [MDNA], retries=1)
    assert res["t"].status == "error" and res["t"].accepted == [] and llm.calls == 2


def test_company_and_year_constraints_are_enforced_even_if_the_grader_accepts_everything():
    other = ck(5, "Other company text", company="Omega")
    llm = GraderLLM(lambda u, n: {"topics": {str(i): [1, 2, 3, 4, 5, 6] for i in range(1, 4)}, "reason": "all"})
    res = grade_topics(AgentContext(llm=llm, retriever=None), TOPICS[:1], "Zeta", 2024, [other, OLD, MDNA])
    assert [c.chunk_id for c in res[TOPICS[0]].accepted] == [] or res[TOPICS[0]].status == "error"   # ids hors bornes => erreur technique
    llm2 = GraderLLM(lambda u, n: {"topics": {"1": [1]}, "reason": "ok"})
    res2 = grade_topics(AgentContext(llm=llm2, retriever=None), TOPICS[:1], "Zeta", 2024, [other, OLD, MDNA])
    assert [c.chunk_id for c in res2[TOPICS[0]].accepted] == [MDNA.chunk_id]     # seul candidat dans le perimetre


def test_verifier_distinguishes_rejection_from_grader_failure():
    from finresearch.agents.verifier import verify_node
    st = {**state(), "values": {}, "calcs": [], "chunks": {}, "passages": [MDNA], "attempt": 0, "trace": [],
          "qualitative_evidence": [
              {"company": "Zeta", "year": 2024, "topic": "a", "chunk_ids": [], "status": "rejected"},
              {"company": "Zeta", "year": 2024, "topic": "b", "chunk_ids": [], "status": "error"},
              {"company": "Zeta", "year": 2024, "topic": "c", "chunk_ids": [MDNA.chunk_id], "status": "ungraded"}]}
    st["plan"] = Plan(entities=["Zeta"], fiscal_years=[2024], qualitative_queries=["a", "b", "c"], question_type="qualitative")
    codes = {i.code for i in verify_node(st, ctx(None))["issues"]}
    assert {"QUAL_EVIDENCE_MISSING", "QUAL_GRADER_ERROR", "QUAL_UNGRADED"} <= codes
