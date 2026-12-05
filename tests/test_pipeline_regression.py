"""Bout en bout sur une societe fictive : memes resultats pour toute classification valide, reprise sur erreurs du Writer et du Grader."""
import pytest

from finresearch.graph import run_graph
from scripted_pipeline import GOOD, PLAN_NUM, PLAN_QUAL, Q, PipelineLLM, make_ctx, TABLE


def final(plan, writer=GOOD, **kw):
    llm = PipelineLLM(plan, writer)
    st = run_graph(make_ctx(llm, **kw), Q)
    return llm, st, st["report"]


@pytest.mark.parametrize("plan", [PLAN_QUAL, PLAN_NUM], ids=["classee-qualitative", "classee-numerique"])
def test_same_question_same_verified_answer_for_both_classifications(plan):
    llm, st, rep = final(plan)
    got = {c.name: round(c.value / 1e6) for c in st["calcs"] if c.value is not None}
    assert got["sales_change:products"] == -3219 and got["sales_change:services"] == 10969 and got["sales_change:total"] == 7750
    assert got["yoy_change:revenue"] == 7750
    assert "declined by 3,219" in rep.answer and "10,969" in rep.answer and "7,750" in rep.answer
    assert "Zeta" in rep.answer and rep.limitations == []
    assert llm.roles.count("grader") == 1 and llm.roles.count("writer") == 1     # 1 appel Grader pour 3 sujets, 1 appel Writer
    assert not [i for i in rep.issues if i.severity == "error"]


def test_both_classifications_cost_no_more_than_necessary_searches():
    for plan in (PLAN_QUAL, PLAN_NUM):
        _, st, _ = final(plan)
        assert any("3 recherches" in t for t in st["trace"])                       # 1 recherche par sujet, aucun doublon FY2023


def test_wrong_sign_draft_is_repaired_with_one_retry_and_no_wrong_figure_leaks():
    drafts = lambda sid, n: ("Zeta's product sales increased by 3,219 million USD " + sid + "." if n == 1 else GOOD(sid, n))
    llm, _, rep = final(PLAN_NUM, drafts)
    assert llm.roles.count("writer") == 2 and "increased by 3,219" not in rep.answer and "declined by 3,219" in rep.answer


def test_persistently_wrong_writer_still_returns_verified_figures_with_citations():
    llm, _, rep = final(PLAN_QUAL, lambda sid, n: f"Zeta's net sales rose by 9,999 million USD {sid}.")
    assert "9,999" not in rep.answer
    for figure in ("7,750", "3,219", "10,969"):
        assert figure in rep.answer
    assert "[S1]" in rep.answer and rep.limitations                                 # reponse fiable, signalee comme deterministe


def test_writer_exception_gives_deterministic_answer_not_a_block():
    def boom(sid, n):
        raise RuntimeError("provider down")
    llm = PipelineLLM(PLAN_QUAL, boom)
    rep = run_graph(make_ctx(llm), Q)["report"]
    assert "10,969" in rep.answer and any("narration unavailable" in x for x in rep.limitations)


def test_grader_outage_keeps_the_answer_and_is_flagged(monkeypatch):
    import finresearch.agents.retrieval_grader as rg
    llm = PipelineLLM(PLAN_QUAL, GOOD)
    real = llm.complete_json

    def flaky(system, user, **kw):
        if system == rg.GRADER_SYSTEM:
            raise TimeoutError("grader down")
        return real(system, user, **kw)
    llm.complete_json = flaky
    st = run_graph(make_ctx(llm), Q)
    codes = {i.code for i in st["report"].issues}
    assert "QUAL_UNGRADED" in codes and "QUAL_EVIDENCE_MISSING" not in codes       # panne technique != absence de preuve
    assert "10,969" in st["report"].answer                                          # les chiffres verifies survivent
    assert any(g["status"] == "ungraded" for g in st["qualitative_evidence"])


def test_pdf_export_still_works_with_partial_reports():
    from finresearch.reporting.pdf import report_to_pdf
    _, _, rep = final(PLAN_QUAL, lambda sid, n: f"Zeta's net sales rose by 9,999 million USD {sid}.")
    assert report_to_pdf(rep)[:4] == b"%PDF"
