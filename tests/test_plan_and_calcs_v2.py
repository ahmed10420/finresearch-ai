"""Planner / normalisation / calculs : stabilite face a la classification du LLM, portee des annees, variations."""
import pytest

from finresearch.agents.calc_plan import expand_jobs, expected_calcs, required_targets
from finresearch.agents.calculator import compute_calcs
from finresearch.agents.common import AgentContext, plan_targets
from finresearch.agents.plan_normalizer import normalize_plan, question_years
from finresearch.agents.planner import sanitize
from finresearch.graph import run_graph
from finresearch.schemas import ExtractedValue, Plan
from finresearch.tools.financial_calc import resolve_computation, split_scope

from conftest import FakeLLM, FakeRetriever, make_chunk

Q_APPLE = ("According to Apple's FY2024 annual report, what were the main factors behind the increase in total net sales from FY2023 "
           "to FY2024? Explain the contribution of product and service sales and cite the annual report.")
Q_CMP = ("Compare Apple and Microsoft's revenue CAGR from FY2022 to FY2024, their gross profit margins and net profit margins in FY2024. "
         "Explain their main revenue growth drivers and financial risks, using citations.")


def val(e, y, m, v, scale="millions"):
    return ExtractedValue(entity=e, fiscal_year=y, metric=m, value=v, scale=scale, period=y, chunk_id=f"{e}{y}{m}", doc_name="d", page=1, quote=str(v))


# --------------------------------------------------------------------------- probleme A : classification instable
@pytest.mark.parametrize("plan", [
    Plan(entities=["Apple"], fiscal_years=[2024], question_type="qualitative"),
    Plan(entities=["Apple"], fiscal_years=[2023, 2024], metrics=["revenue", "product_sales", "service_sales"], question_type="comparison"),
    Plan(entities=["Apple"], fiscal_years=[2023, 2024], metrics=["revenue"], question_type="calculation"),
], ids=["qualitative", "mixte-3-metriques", "numerique-1-metrique"])
def test_same_question_yields_a_change_calculation_whatever_the_classification(plan):
    p, _ = normalize_plan(plan, Q_APPLE)
    assert p.fiscal_years == [2023, 2024]
    assert "yoy_change:revenue" in p.computations
    assert p.question_type != "qualitative"
    assert p.qualitative_queries                                   # une preuve de contribution est recherchee
    assert not any(c.startswith(("yoy_growth", "cagr")) for c in p.computations)   # aucun pourcentage non demande


def test_no_unrequested_calculations():
    for q, plan in [("What was Apple's revenue in FY2024?", Plan(entities=["Apple"], fiscal_years=[2024], metrics=["revenue"])),
                    ("What were Apple's revenue and net income in FY2023 and FY2024?", Plan(entities=["Apple"], fiscal_years=[2023, 2024], metrics=["revenue", "net_income"])),
                    ("What were the main drivers of Apple's revenue growth from FY2023 to FY2024?", Plan(entities=["Apple"], fiscal_years=[2024], question_type="qualitative"))]:
        p, _ = normalize_plan(plan, q)
        assert p.computations == [], q
    p, _ = normalize_plan(Plan(entities=["Apple"], fiscal_years=[2024], question_type="qualitative"),
                          "What were the main drivers of Apple's revenue growth from FY2023 to FY2024?")
    assert p.fiscal_years == [2024] and p.question_type == "qualitative"      # question qualitative pure inchangee


def test_percentage_and_amount_cues_select_the_right_calculation():
    pct, _ = normalize_plan(Plan(entities=["A"], fiscal_years=[2023, 2024], metrics=["revenue"]), "What was A's revenue growth rate from FY2023 to FY2024?")
    amt, _ = normalize_plan(Plan(entities=["A"], fiscal_years=[2023, 2024], metrics=["revenue"]), "By how much did A's revenue change from FY2023 to FY2024?")
    assert pct.computations == ["yoy_growth:revenue"] and amt.computations == ["yoy_change:revenue"]
    far, _ = normalize_plan(Plan(entities=["A"], fiscal_years=[2022, 2024], metrics=["revenue"]), "By how much did A's revenue change from FY2022 to FY2024?")
    assert far.computations == ["period_change:revenue"]                       # exercices non consecutifs


def test_variation_values_are_exact_signed_and_use_the_right_years():
    plan = Plan(entities=["A"], fiscal_years=[2023, 2024], metrics=["product_sales"], computations=["yoy_change:product_sales", "yoy_growth:product_sales"])
    vals = {"A|2023|product_sales": val("A", 2023, "product_sales", 298085), "A|2024|product_sales": val("A", 2024, "product_sales", 294866)}
    r = {c.name: c for c in compute_calcs(plan, vals)}
    assert r["yoy_change:product_sales"].value == pytest.approx(-3219e6) and r["yoy_change:product_sales"].unit == "USD"
    assert r["yoy_change:product_sales"].period_start == 2023 and r["yoy_change:product_sales"].fiscal_year == 2024
    assert r["yoy_growth:product_sales"].value == pytest.approx(-1.0799, abs=1e-3)


def test_period_change_compares_first_and_last_exercise():
    plan = Plan(entities=["A"], fiscal_years=[2022, 2024], metrics=["revenue"], computations=["period_change:revenue", "period_growth:revenue"])
    vals = {"A|2022|revenue": val("A", 2022, "revenue", 100), "A|2024|revenue": val("A", 2024, "revenue", 130)}
    r = {c.name: c for c in compute_calcs(plan, vals)}
    assert r["period_change:revenue"].value == pytest.approx(30e6) and r["period_change:revenue"].period_start == 2022
    assert r["period_growth:revenue"].value == pytest.approx(30.0)


# --------------------------------------------------------------------------- probleme D : annees par calcul
def test_complex_question_yields_exactly_the_six_expected_calculations():
    bad = Plan(entities=["Apple", "Microsoft"], fiscal_years=[2022, 2023, 2024], metrics=["revenue", "gross_profit", "net_income"],
               computations=["cagr:revenue", "gross_margin", "net_margin"], question_type="comparison",
               qualitative_queries=["revenue growth drivers", "financial risks"])
    p, notes = normalize_plan(bad, Q_CMP)
    assert p.fiscal_years == [2022, 2024]
    assert p.computations == ["cagr:revenue", "gross_margin@2024", "net_margin@2024"]
    exp = expected_calcs(p)
    assert len(exp) == 6 and {y for _, n, y in exp if "margin" in n} == {2024}
    req = {(e, y, m) for e, y, m in required_targets(p) if e == "Apple"}
    assert req == {("Apple", 2022, "revenue"), ("Apple", 2024, "revenue"), ("Apple", 2024, "gross_profit"), ("Apple", 2024, "net_income")}
    assert ("Apple", 2022, "gross_profit") in plan_targets(p)        # extrait au mieux, mais non requis


def test_calculator_computes_six_not_ten_and_matches_reference_results():
    p = Plan(entities=["Apple", "Microsoft"], fiscal_years=[2022, 2024], metrics=["revenue"],
             computations=["cagr:revenue", "gross_margin@2024", "net_margin@2024"])
    vals = {}
    data = {"Apple": (394328, 391035, 180683, 93736), "Microsoft": (198270, 245122, 171008, 88136)}
    for e, (r22, r24, gp, ni) in data.items():
        vals.update({f"{e}|2022|revenue": val(e, 2022, "revenue", r22), f"{e}|2024|revenue": val(e, 2024, "revenue", r24),
                     f"{e}|2024|gross_profit": val(e, 2024, "gross_profit", gp), f"{e}|2024|net_income": val(e, 2024, "net_income", ni)})
    calcs = compute_calcs(p, vals)
    assert len(calcs) == 6 and all(c.status == "ok" for c in calcs)
    got = {(c.entity, c.name): c.value for c in calcs}
    assert got[("Apple", "cagr:revenue")] == pytest.approx(-0.4184, abs=1e-3)
    assert got[("Apple", "gross_margin")] == pytest.approx(46.2064, abs=1e-3)
    assert got[("Microsoft", "cagr:revenue")] == pytest.approx(11.1892, abs=1e-3)
    assert got[("Microsoft", "net_margin")] == pytest.approx(35.956, abs=1e-3)


def test_scope_syntax_and_year_extraction():
    assert split_scope("net_margin@2023,2024") == ("net_margin", (2023, 2024))
    assert resolve_computation("gross_margin@2024")[3]["years"] == (2024,)
    years, ranges, _ = question_years(Q_CMP)
    assert years == [2022, 2024] and ranges == [(2022, 2024)]
    jobs, errs = expand_jobs(Plan(entities=["A"], fiscal_years=[2023, 2024], computations=["gross_margin@2024", "bogus("]))
    assert [(j.name, j.year) for j in jobs] == [("gross_margin", 2024)] and len(errs) == 1


def test_ratio_without_own_year_next_to_a_comparison_is_limited_to_latest_year_and_flagged():
    p, notes = normalize_plan(Plan(entities=["A"], fiscal_years=[2022, 2024], metrics=["revenue", "net_income"], computations=["cagr:revenue", "net_margin"]),
                              "What was A's revenue CAGR from FY2022 to FY2024 and its net margin?")
    assert "net_margin@2024" in p.computations and any("net_margin" in n for n in notes)


# --------------------------------------------------------------------------- bout en bout : meme question, 3 classifications
class WriterLLM(FakeLLM):
    def complete_json(self, system, user, **kw):
        if "WRITER" in system:
            return {"answer": "ACME's revenue increased by 200.5 M USD from FY2021 to FY2022 [S1].", "analysis": "", "limitations": []}
        return super().complete_json(system, user, **kw)


Q_CHANGE = "By how much did ACME's revenue change from FY2021 to FY2022?"


@pytest.mark.parametrize("plan", [
    {"entities": ["ACME"], "fiscal_years": [2022], "metrics": [], "computations": [], "question_type": "qualitative"},
    {"entities": ["ACME"], "fiscal_years": [2021, 2022], "metrics": ["revenue"], "computations": [], "question_type": "extraction"},
    {"entities": ["ACME"], "fiscal_years": [2022], "metrics": ["revenue"], "computations": ["yoy_change:revenue"], "question_type": "calculation"},
], ids=["qualitative", "extraction", "calculation"])
def test_end_to_end_same_calculation_for_every_valid_classification(plan):
    ctx = AgentContext(llm=WriterLLM(plan=plan), retriever=FakeRetriever([make_chunk()]))
    st = run_graph(ctx, Q_CHANGE)
    calc = {c.name: c for c in st["calcs"]}["yoy_change:revenue"]
    assert calc.status == "ok" and calc.value == pytest.approx(200.5e6) and calc.period_start == 2021
    rep = st["report"]
    assert "200.5" in rep.answer and "[S1]" in rep.answer
    assert not [i for i in rep.issues if i.severity == "error"]


def test_sanitize_keeps_scoped_specs_and_caps_computations():
    p = sanitize({"entities": ["A"], "fiscal_years": [2024], "computations": ["gross_margin@2024"] * 3 + [f"yoy_change:m{i}" for i in range(12)]})
    assert p.computations[0] == "gross_margin@2024" and len(p.computations) <= 8
