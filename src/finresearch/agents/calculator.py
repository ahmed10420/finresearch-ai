"""Agent CALCULER : execute les formules en Python (aucune arithmetique par le LLM)."""
from __future__ import annotations

from ..schemas import CalcResult, ExtractedValue, Plan
from ..tools.financial_calc import CalcError, run_program
from .calc_plan import expand_jobs
from .common import AgentContext, State, base_value, vkey
from .sales_contribution import contribution_calcs

AMOUNT_SCALES = {"units", "thousands", "millions", "billions"}


def _change_unit(v: ExtractedValue | None, fallback: str) -> str:
    """Unite d'une variation absolue, d'apres l'echelle des valeurs lues (jamais devinee par le LLM)."""
    if v is None:
        return fallback
    if v.scale in AMOUNT_SCALES:
        return "USD"
    return {"per_share": "USD/share", "percent": "pp", "ratio": "x"}.get(v.scale, fallback)


def compute_calcs(plan: Plan, values: dict[str, ExtractedValue]) -> list[CalcResult]:
    results: list[CalcResult] = []
    jobs, errors = expand_jobs(plan)
    for e in plan.entities:
        for spec, msg in errors:
            results.append(CalcResult(name=spec, entity=e, fiscal_year=0, status="error", note=msg))
        for job in jobs:
            vs = {var: values.get(vkey(e, y, metric)) for var, metric, y in job.inputs}
            unit = job.unit
            if job.kind in {"yoy", "period"} and job.variant == "change":
                unit = _change_unit(vs.get("cur"), unit)
            res = CalcResult(name=job.name, entity=e, fiscal_year=job.year, period_start=job.period_start,
                             program=job.program, unit=unit)
            missing = [n for n, v in vs.items() if v is None]
            if missing:
                res.status, res.note = "missing", "valeurs manquantes: " + ", ".join(missing)
                results.append(res)
                continue
            variables = {n: base_value(v) for n, v in vs.items()}
            if job.n is not None:
                variables["n"] = job.n
            res.inputs = variables
            res.input_sources = {n: v.chunk_id for n, v in vs.items()}
            try:
                out, _ = run_program(job.program, variables)
                res.value = float(out) if not isinstance(out, str) else None
                res.note = out if isinstance(out, str) else ""
            except CalcError as ex:
                res.status, res.note = "error", str(ex)
            results.append(res)
    return results


def compute_all(state: State, ctx: AgentContext, values: dict[str, ExtractedValue] | None = None) -> list[CalcResult]:
    """Calculs du plan + calculs contextuels de contribution, calcules a partir du MEME etat."""
    vals = state.get("values", {}) if values is None else values
    return compute_calcs(state["plan"], vals) + contribution_calcs(state, ctx)


def calc_node(state: State, ctx: AgentContext) -> dict:
    calcs = compute_all(state, ctx)
    ok = sum(c.status == "ok" for c in calcs)
    return {"calcs": calcs, "trace": state.get("trace", []) + [f"CALCULATOR: {ok}/{len(calcs)} calculs executes"]}
