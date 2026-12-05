"""Writer V2 : validation liee aux faits, signes, unites, citations, reponses partielles, multi-entreprises."""
import re
from types import SimpleNamespace

import pytest

from finresearch.agents.common import AgentContext
from finresearch.agents.facts import build_facts, is_french, render_facts
from finresearch.agents.narrative_validator import validate_narrative
from finresearch.agents.writer import write_node
from finresearch.schemas import CalcResult, Chunk, ExtractedValue, Issue, Plan
from finresearch.tools.numeric_policy import NumericFact


def chunk(cid, company="Zeta", fy=2024, text="Products 294,866 298,085 Services 96,169 85,200 Total net sales 391,035 383,285"):
    return Chunk(chunk_id=cid, doc_name=f"{company}_{fy}_10K", company=company, fiscal_year=fy, page=0, kind="table", text=text)


def change(name, entity, value_musd, cid, year=2024, start=2023):
    return CalcResult(name=name, entity=entity, fiscal_year=year, period_start=start, unit="USD", value=value_musd * 1e6,
                      program="subtract(cur, prev)", inputs={"cur": 1.0, "prev": 1.0}, input_sources={"cur": cid, "prev": cid})


class ScriptedWriter:
    """LLM minimal : ne repond qu'au role WRITER, avec une liste de brouillons successifs."""

    def __init__(self, *drafts, raises=None):
        self.drafts, self.raises, self.users = list(drafts), raises, []

    def complete_json(self, system, user, **kw):
        assert "WRITER" in system
        self.users.append(user)
        if self.raises:
            raise self.raises
        d = self.drafts[min(len(self.users) - 1, len(self.drafts) - 1)]
        return {"answer": d, "analysis": "", "limitations": []}


def state_for(calcs, question, plan=None, chunks=None, evidence=None, issues=None, values=None):
    chunks = chunks or {c.chunk_id: c for c in {cid: chunk(cid) for cid in {x for k in calcs for x in k.input_sources.values()}}.values()}
    plan = plan or Plan(entities=sorted({c.entity for c in calcs}) or ["Zeta"], fiscal_years=[2023, 2024], metrics=["revenue"],
                        computations=sorted({c.name for c in calcs}), question_type="comparison")
    return {"question": question, "plan": plan, "calcs": calcs, "values": values or {}, "chunks": chunks,
            "passages": list(chunks.values()), "qualitative_evidence": evidence or [], "issues": issues or [], "trace": []}


def run(llm, **kw):
    return write_node(state_for(**kw), AgentContext(llm=llm, retriever=None))["report"]


CID = "Zeta_2024_10K::p0::c1"
SALES = [change("sales_change:products", "Zeta", -3219, CID), change("sales_change:services", "Zeta", 10969, CID),
         change("sales_change:total", "Zeta", 7750, CID)]
Q = "What explains the change in Zeta's net sales from FY2023 to FY2024 and the contribution of products and services?"
PLAN = Plan(entities=["Zeta"], fiscal_years=[2023, 2024], metrics=[], computations=["yoy_change:product_sales"], question_type="calculation")


# ----------------------------------------------------------------- signes, unites, arrondis (probleme C)
@pytest.mark.parametrize("sentence", [
    "Product sales declined by 3,219 million USD [S1], services rose by 10,969 million USD [S1] and total net sales rose by 7,750 million USD [S1].",
    "Product sales changed by -3,219 M USD [S1] while service sales increased by 10,969 M USD [S1].",
    "Zeta: les ventes de services ont augmenté de 10,97 milliards USD [S1] et les produits ont reculé de 3 219 M USD [S1].",
    "Product sales fell 3.22 billion USD [S1].",
])
def test_signed_and_rounded_figures_are_accepted(sentence):
    llm = ScriptedWriter(sentence)
    rep = run(llm, calcs=list(SALES), question=Q)
    assert len(llm.users) == 1                                       # aucune relance necessaire
    assert sentence.split("[S1]")[0].strip() in rep.answer          # la narration LLM est conservee
    assert not any("retir" in x or "removed" in x for x in rep.limitations)


@pytest.mark.parametrize("bad,why", [
    ("Product sales increased by 3,219 million USD [S1].", "negative"),                 # signe contraire
    ("Service sales declined by 10,969 million USD [S1].", "decline"),                  # direction contraire
    ("Total net sales rose by 7,790 million USD [S1].", "not found"),                   # chiffre inventé proche (0,5 %)
    ("Total net sales rose by 7.8 billion USD [S1].", None),                            # arrondi correct (7.75 -> 7.8) : accepte
    ("Total net sales rose by 8 billion USD [S1].", "not found"),                       # arrondi trop grossier (> 1 %)
    ("Total net sales rose by 7,750 million USD.", "cite"),                             # sans citation
    ("Total net sales rose by 7,750 million USD [S9].", "unknown citation"),            # citation inexistante
    ("Services declined by 3,219 million USD [S1].", "different metric"),               # bon chiffre, mauvaise metrique
])
def test_validator_rejects_wrong_sign_invented_uncited_and_misattributed(bad, why):
    facts = build_facts({}, list(SALES), {CID: "S1"})
    v = validate_narrative({"answer": bad}, facts, {"S1": chunk(CID).text})
    if why is None:
        assert v.ok
    else:
        assert not v.ok and why in " ".join(r for s in v.sentences for r in s.reasons) + " ".join(v.bad_citations)


def test_wrong_first_draft_is_repaired_by_one_retry_with_concrete_feedback():
    llm = ScriptedWriter("Product sales increased by 3,219 million USD [S1].",
                         "Product sales declined by 3,219 million USD [S1].")
    rep = run(llm, calcs=list(SALES), question=Q)
    assert len(llm.users) == 2 and "was rejected" in llm.users[1] and "decline wording" in llm.users[1]
    assert "declined by 3,219" in rep.answer


def test_invented_number_never_reaches_the_report_and_verified_figures_are_kept():
    llm = ScriptedWriter("Total net sales rose by 9,999 million USD [S1]; services rose by 10,969 million USD [S1].")
    rep = run(llm, calcs=list(SALES), question=Q)
    assert "9,999" not in rep.answer
    assert "10,969" in rep.answer and "7,750" in rep.answer and "3,219" in rep.answer   # completes with verified figures
    assert any("failed validation" in x or "removed" in x for x in rep.limitations)   # le rejet est signale, jamais silencieux


def test_nonexistent_citation_is_dropped():
    rep = run(ScriptedWriter("Total net sales rose by 7,750 million USD [S9]."), calcs=list(SALES), question=Q)
    assert "[S9]" not in rep.answer and "7,750" in rep.answer


def test_llm_technical_failure_falls_back_to_deterministic_text_not_to_a_block():
    rep = run(ScriptedWriter(raises=RuntimeError("boom")), calcs=list(SALES), question=Q)
    assert "10,969" in rep.answer and "decreased by 3,219" in rep.answer
    assert any("narration unavailable" in x for x in rep.limitations)


# ----------------------------------------------------------------- sortie deterministe : generique et auto-validee
@pytest.mark.parametrize("question", [Q, "Quelle est la variation des ventes de Zeta entre FY2023 et FY2024 ?"])
def test_deterministic_output_passes_its_own_validator_in_en_and_fr(question):
    facts = build_facts({}, list(SALES), {CID: "S1"})
    text = render_facts(facts, is_french(question))
    v = validate_narrative({"answer": text}, facts, {"S1": chunk(CID).text})
    assert v.ok, [s.reasons for s in v.sentences if not s.ok]
    assert ("recul" in text or "baisse" in text) if is_french(question) else "decreased by 3,219" in text
    assert "offset" in text or "compensé" in text                    # reconciliation produits / services


def test_rendering_is_generic_for_any_company_and_calculation():
    c = [CalcResult(name="cagr:revenue", entity="Orion", fiscal_year=2024, period_start=2022, unit="%", value=-0.4184,
                    input_sources={"end": "o1", "start": "o2"}),
         CalcResult(name="gross_margin", entity="Orion", fiscal_year=2024, unit="%", value=46.2064, input_sources={"a": "o1"})]
    facts = build_facts({}, c, {"o1": "S1", "o2": "S2"})
    text = render_facts(facts, False)
    assert "-0.42%" in text and "46.21%" in text and "FY2022 to FY2024" in text and "Orion" in text
    v = validate_narrative({"answer": text}, facts, {"S1": "x", "S2": "y"})
    assert v.ok, [s.reasons for s in v.sentences if not s.ok]


# ----------------------------------------------------------------- reponses partielles (probleme D)
def test_failed_qualitative_part_does_not_erase_verified_numbers():
    ev = [{"company": "Zeta", "year": 2024, "topic": "financial risks", "chunk_ids": [], "status": "rejected"}]
    llm = ScriptedWriter("Service sales rose by 10,969 million USD [S1]; no risk evidence was retrieved.")
    rep = run(llm, calcs=list(SALES), question=Q, evidence=ev)
    assert "10,969" in rep.answer
    assert any("financial risks" in x for x in rep.limitations)


def test_scope_mismatch_or_contribution_mismatch_discards_only_the_affected_items():
    issues = [Issue(code="QUAL_CALC_MISMATCH", message="x")]
    ok = change("yoy_change:revenue", "Zeta", 7750, CID)
    rep = run(ScriptedWriter("Total net sales rose by 7,750 million USD [S1]."), calcs=list(SALES) + [ok], question=Q, issues=issues)
    assert "7,750" in rep.answer and "10,969" not in rep.answer       # contributions ecartees, calcul du plan conserve
    assert rep.limitations


def test_missing_expected_calculation_is_reported_but_other_results_survive():
    plan = Plan(entities=["Zeta", "Orion"], fiscal_years=[2024], metrics=["revenue"], computations=["gross_margin"])
    gm = CalcResult(name="gross_margin", entity="Zeta", fiscal_year=2024, unit="%", value=46.2064, input_sources={"a": CID})
    miss = CalcResult(name="gross_margin", entity="Orion", fiscal_year=2024, unit="%", status="missing", note="valeurs manquantes: gross_profit")
    rep = run(ScriptedWriter("Zeta's gross margin was 46.21% [S1]."), calcs=[gm, miss], question="Compare gross margins in FY2024", plan=plan)
    assert "46.21%" in rep.answer
    assert any("Orion" in x and "gross_margin" in x for x in rep.limitations)


def test_blocks_only_when_nothing_verified_exists():
    rep = write_node({"question": "q", "plan": Plan(entities=["Zeta"]), "calcs": [], "values": {}, "chunks": {}, "passages": [],
                      "qualitative_evidence": [], "issues": [], "trace": []}, AgentContext(llm=ScriptedWriter("x"), retriever=None))["report"]
    assert "insuffisantes" in rep.answer or "Insufficient" in rep.answer


# ----------------------------------------------------------------- multi-entreprises, homonymes, sources contradictoires
def test_figures_must_be_attached_to_the_right_company():
    ca = CalcResult(name="gross_margin", entity="Apple", fiscal_year=2024, unit="%", value=46.2064, input_sources={"a": "a1"})
    cm = CalcResult(name="gross_margin", entity="Microsoft", fiscal_year=2024, unit="%", value=69.7644, input_sources={"a": "m1"})
    facts = build_facts({}, [ca, cm], {"a1": "S1", "m1": "S2"})
    txt = {"S1": "x", "S2": "y"}
    good = "Apple's gross margin was 46.21% [S1], while Microsoft's gross margin was 69.76% [S2]."
    swapped = "Apple's gross margin was 69.76% [S2], while Microsoft's gross margin was 46.21% [S1]."
    nameless = "The gross margin was 46.21% [S1]."
    assert validate_narrative({"answer": good}, facts, txt).ok
    assert not validate_narrative({"answer": swapped}, facts, txt).ok
    assert not validate_narrative({"answer": nameless}, facts, txt).ok


def test_contradictory_sources_each_figure_must_cite_its_own_source():
    v1 = ExtractedValue(entity="Zeta", fiscal_year=2024, metric="revenue", value=100.0, scale="millions", period=2024, chunk_id="d1", doc_name="a", page=1, quote="100")
    f = build_facts({"k": v1}, [], {"d1": "S1", "d2": "S2"})
    f.append(NumericFact("X", "Zeta", 2024, "revenue", "revenue", "level", 105e6, "USD", (1e6,), frozenset({"S2"})))
    txt = {"S1": "a", "S2": "b"}
    assert validate_narrative({"answer": "Zeta's revenue was 100 M USD [S1]."}, f, txt).ok
    assert validate_narrative({"answer": "Zeta's revenue was 105 M USD [S2]."}, f, txt).ok
    assert not validate_narrative({"answer": "Zeta's revenue was 100 M USD [S2]."}, f, txt).ok     # chiffre de S1 attribue a S2


def test_same_number_for_two_metrics_is_disambiguated_by_wording():
    f = [NumericFact("A", "Zeta", 2024, "gross_profit", "gross_profit", "level", 100e6, "USD", (1e6,), frozenset({"S1"})),
         NumericFact("B", "Zeta", 2024, "net_income", "net_income", "level", 100e6, "USD", (1e6,), frozenset({"S1"}))]
    v = validate_narrative({"answer": "Zeta's gross profit was 100 M USD [S1]."}, f, {"S1": "t"})
    assert v.ok and v.bound == {"A"}


def test_passage_numbers_are_accepted_only_if_printed_in_the_cited_passage():
    sid_text = {"S1": "Net sales increased 4% due to higher iPhone sales of 201,183 in 2024.", "S2": "Other text."}
    f = []
    assert validate_narrative({"answer": "iPhone sales were 201,183 [S1]."}, f, sid_text).ok
    assert not validate_narrative({"answer": "iPhone sales were 201,183 [S2]."}, f, sid_text).ok     # present ailleurs, pas dans S2
    assert not validate_narrative({"answer": "iPhone sales were 201.2 billion [S1]."}, f, sid_text).ok  # conversion non autorisee


def test_prompt_budget_caps_total_passage_characters():
    big = {f"c{i}": chunk(f"c{i}", text="word " * 2000) for i in range(30)}
    llm = ScriptedWriter("Service sales rose by 10,969 million USD [S1].")
    st = state_for(list(SALES), Q, chunks=big, evidence=[{"company": "Zeta", "year": 2024, "topic": "t", "chunk_ids": list(big), "status": "accepted"}])
    st["chunks"]["Zeta_2024_10K::p0::c1"] = chunk(CID)
    write_node(st, AgentContext(llm=llm, retriever=None))
    from finresearch.agents.writer import MAX_CONTEXT_CHARS
    assert len(llm.users[0]) < MAX_CONTEXT_CHARS + 6000
