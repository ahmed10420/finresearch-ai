"""Tests de bout en bout du graphe multi-agents avec faux LLM / faux retriever."""
import pytest

from finresearch.agents.common import AgentContext, plan_targets
from finresearch.agents.planner import sanitize
from finresearch.graph import run_graph
from finresearch.reporting.pdf import report_to_pdf

from conftest import FakeLLM, FakeRetriever, make_chunk

Q = "Compare ACME revenue growth and net margin in 2022"


def _ctx(llm, **kw):
    return AgentContext(llm=llm, retriever=FakeRetriever([make_chunk()]), **kw)


def test_happy_path_values_calcs_and_citations():
    st = run_graph(_ctx(FakeLLM()), Q)
    rep = st["report"]
    calcs = {c.name: c.value for c in st["calcs"]}
    assert calcs["yoy_growth:revenue"] == pytest.approx(20.05, abs=1e-3)
    assert calcs["net_margin"] == pytest.approx(12.511, abs=1e-3)
    assert not [i for i in rep.issues if i.severity == "error"]
    assert rep.sources and rep.sources[0].page == 42          # page affichee = index + 1
    assert "[S1]" in rep.answer and any(t.title.startswith("Calculs") for t in rep.tables)
    assert st["attempt"] == 0                                  # aucun reessai necessaire


def test_plan_targets_adds_prior_year_for_growth():
    plan = sanitize(FakeLLM().plan)
    assert ("ACME", 2021, "revenue") in plan_targets(plan) and ("ACME", 2021, "net_income") not in plan_targets(plan)


def test_verifier_catches_hallucination_and_retry_fixes_it():
    llm = FakeLLM(hallucinate=True)
    st = run_graph(_ctx(llm), Q)
    assert st["attempt"] >= 1                                  # le Verifier a declenche un reessai
    assert st["values"]["ACME|2022|revenue"].value == 1200.5   # valeur corrigee, ancree dans le passage
    assert any(t.startswith("VERIFIER") and "reessai" in t for t in st["trace"])


def test_persistent_hallucination_is_dropped_not_published():
    st = run_graph(_ctx(FakeLLM(always_wrong=True), max_retries=1), Q)
    assert "ACME|2022|revenue" not in st["values"]            # jamais de chiffre non prouve dans le rapport
    rep = st["report"]
    assert any("UNGROUNDED" in x or "MISSING_VALUE" in x for x in rep.limitations)
    growth = [c for c in st["calcs"] if c.name == "yoy_growth:revenue"][0]
    assert growth.status == "missing" and growth.value is None


def test_without_verifier_hallucination_passes_through():
    st = run_graph(_ctx(FakeLLM(always_wrong=True), use_verifier=False), Q)
    assert st["values"]["ACME|2022|revenue"].value == 1250.0  # c'est precisement ce que le Verifier evite (config E_noverify)


def test_wrong_entity_is_flagged():
    other = make_chunk(company="OTHERCO", doc="OTHERCO_2022_10K")
    ctx = AgentContext(llm=FakeLLM(), retriever=FakeRetriever([other, make_chunk()]), max_retries=0)
    # le faux retriever renvoie d'abord OTHERCO (S1) alors qu'on demande ACME
    ctx.retriever.search_multi = lambda *a, **k: [other]
    st = run_graph(ctx, Q)
    assert any(i.code == "ENTITY_MISMATCH" for i in st["issues"])


def test_pdf_export_and_qualitative_path():
    st = run_graph(_ctx(FakeLLM()), Q)
    pdf = report_to_pdf(st["report"])
    assert pdf.startswith(b"%PDF") and len(pdf) > 1500
    qual = FakeLLM(plan={"entities": ["ACME"], "fiscal_years": [2022], "metrics": [], "question_type": "qualitative"})
    st2 = run_graph(_ctx(qual), "What drives ACME's strategy?")
    assert st2["passages"] and st2["report"].sources


def test_planner_failure_falls_back_to_generic_extraction():
    class Boom(FakeLLM):
        def complete_json(self, system, user, **kw):
            if "PLANNER" in system:
                raise ValueError("bad json")
            return super().complete_json(system, user, **kw)
    st = run_graph(_ctx(Boom()), Q, scope={"company": "ACME", "fiscal_year": 2022})
    assert st["plan"].metrics == ["answer_value"] and st["report"] is not None
