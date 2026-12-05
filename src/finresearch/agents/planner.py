"""Agent PLANIFIER : decompose la question en entites, exercices, indicateurs et calculs."""
from __future__ import annotations

from ..schemas import Plan
from ..tools.financial_calc import FORMULAS
from ..tools.metrics import METRICS
from .common import AgentContext, State
from .plan_normalizer import normalize_plan

PLANNER_SYSTEM = f"""You are the PLANNER of a financial-report analysis system (annual reports / 10-K only).
Decompose the user's question. Return ONLY a JSON object:
{{"entities": [company names as written in the question],
 "fiscal_years": [integers],
 "metrics": [metric names to extract],
 "metric_descriptions": {{"<custom_metric>": "how the line item is called in a 10-K"}},
 "computations": [list of computations to run in Python],
 "qualitative_queries": [short independent search topics for requested explanations, risks or strategy],
 "qualitative_years": [report years explicitly requested for qualitative evidence],
 "answer_unit": "e.g. 'USD millions', '%', 'ratio'",
 "question_type": "extraction | calculation | comparison | qualitative"}}

Canonical metrics: {", ".join(METRICS)}.
For any other figure, invent a snake_case name AND describe it in metric_descriptions.
Computations can be: a named formula among [{", ".join(FORMULAS)}]; "yoy_growth:<metric>" (% change vs prior year);
"yoy_change:<metric>" (absolute change vs prior year); "period_growth:<metric>" / "period_change:<metric>" (first to last
fiscal year of the plan); "cagr:<metric>"; or a flat program using metric names as variables, e.g.
"subtract(a, b), divide(#0, b)" (allowed ops: add subtract multiply divide exp pct pct_change avg greater).
Append "@<years>" to restrict a computation to the fiscal years the question really asks about, e.g.
"gross_margin@2024" or "net_margin@2023,2024". A ratio asked only for FY2024 must not be computed for other years.
Rules:
- If the question only asks for one figure, leave computations empty.
- If the question asks how a figure changed, increased, decreased or contributed between fiscal years, plan the matching
  "yoy_change:<metric>" (amount) and/or "yoy_growth:<metric>" (percent). Do not plan a change calculation for a figure
  that is only used as an input of another computation.
- Never compute anything yourself: Python will do it. Do not add the prior year for growth (handled automatically).
- If no fiscal year is given, return an empty fiscal_years list.
- Use question_type "qualitative" when the answer is textual (strategy, risks, drivers) with no figure to compute.
- For mixed questions, keep numeric metrics and computations AND list each requested qualitative topic separately.
- For purely numeric questions leave qualitative_queries empty.
- Do not treat a request to compare numeric results as a separate qualitative topic.
- Never plan trading, price prediction or investment recommendations."""


def sanitize(data: dict) -> Plan:
    def _list(x):
        return [x] if isinstance(x, (str, int)) else list(x or [])

    years = []
    for y in _list(data.get("fiscal_years")):
        try:
            years.append(int(y))
        except (TypeError, ValueError):
            pass
    descs = data.get("metric_descriptions") or {}
    return Plan(
        entities=[str(e) for e in _list(data.get("entities"))][:5],
        fiscal_years=sorted(set(years))[:6],
        metrics=[str(m).strip().lower().replace(" ", "_") for m in _list(data.get("metrics"))][:10],
        metric_descriptions={str(k).lower().replace(" ", "_"): str(v) for k, v in descs.items()} if isinstance(descs, dict) else {},
        computations=[str(c).strip() for c in _list(data.get("computations"))][:8],
        qualitative_queries=[str(x).strip() for x in _list(data.get("qualitative_queries")) if str(x).strip()][:8],
        qualitative_years=[int(x) for x in _list(data.get("qualitative_years")) if str(x).isdigit() and 1900 <= int(x) <= 2100][:6],
        answer_unit=str(data.get("answer_unit") or ""),
        question_type=str(data.get("question_type") or "extraction"),
    )


def plan_node(state: State, ctx: AgentContext) -> dict:
    q, scope = state["question"], state.get("scope") or {}
    try:
        plan = sanitize(ctx.llm.complete_json(PLANNER_SYSTEM, f"Question: {q}", tag="planner"))
    except Exception:  # plan de secours : extraction generique pilotee par la question
        plan = Plan(question_type="extraction")
    if not plan.entities:
        plan.entities = [scope.get("company") or "company"]
    plan, notes = normalize_plan(plan, q)   # coherence deterministe, independante de la classification du LLM
    if not plan.metrics and plan.question_type != "qualitative":
        plan.metrics = ["answer_value"]
        plan.metric_descriptions["answer_value"] = q
    if not plan.fiscal_years:
        if scope.get("fiscal_year"):
            plan.fiscal_years = [int(scope["fiscal_year"])]
        else:
            comp = ctx.retriever.resolve_company(plan.entities[0]) if hasattr(ctx.retriever, "resolve_company") else None
            ly = ctx.retriever.latest_year(comp) if comp and hasattr(ctx.retriever, "latest_year") else None
            plan.fiscal_years = [ly] if ly else []
    trace = state.get("trace", []) + [f"PLANNER: {plan.entities} x {plan.fiscal_years} x {plan.metrics} | calc={plan.computations}"]
    if notes:
        trace.append("PLANNER[normalisation]: " + " ; ".join(notes))
    return {"plan": plan, "trace": trace, "attempt": 0, "values": {}, "chunks": {}, "issues": [], "pending": []}
