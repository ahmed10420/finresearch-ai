"""Source unique de verite : quels calculs un plan demande, pour quels exercices, avec quelles entrees.

Planner, Extractor, Calculator, Verifier et Writer s'appuient tous sur `expand_jobs`. Il n'existe donc
plus de definition parallele de « ce qui est attendu » (cause des ecarts 6 vs 10 calculs).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..schemas import Plan
from ..tools.financial_calc import CalcError, program_variables, resolve_computation

NON_ENTITY_KINDS = {"yoy", "period", "cagr", "free", "named"}


@dataclass(frozen=True)
class CalcJob:
    name: str                                  # nom du calcul (sans portee d'annees)
    spec: str                                  # specification d'origine du plan
    program: str
    unit: str
    kind: str                                  # yoy | period | cagr | free | named
    variant: str                               # growth | change | "" (pour yoy / period)
    year: int                                  # exercice du resultat (0 si aucun exercice)
    period_start: int | None                   # exercice de depart (variations, CAGR)
    inputs: tuple[tuple[str, str, int], ...]   # (variable, indicateur, exercice)
    n: float | None = None                     # nombre d'annees pour le CAGR


def _scope(meta: dict, candidates: list[int]) -> list[int]:
    years = meta.get("years")
    if not years:
        return candidates
    return [y for y in years if y in candidates] if candidates else list(years)


def expand_jobs(plan: Plan) -> tuple[list[CalcJob], list[tuple[str, str]]]:
    """Retourne (jobs, erreurs[(spec, message)]). Les jobs sont independants de l'entreprise."""
    jobs: list[CalcJob] = []
    errors: list[tuple[str, str]] = []
    plan_years = sorted(set(plan.fiscal_years))
    years = plan_years or [0]
    for spec in plan.computations:
        try:
            name, prog, unit, meta = resolve_computation(spec)
        except CalcError as ex:
            errors.append((spec, str(ex)))
            continue
        kind, variant, metric = meta.get("kind", "named"), meta.get("variant", ""), meta.get("metric", "")
        if kind == "yoy":
            base = plan_years[1:] if len(plan_years) > 1 else plan_years
            targets = [y for y in meta["years"]] if meta.get("years") else base
            for y in targets:
                jobs.append(CalcJob(name, spec, prog, unit, kind, variant, y, y - 1,
                                    (("cur", metric, y), ("prev", metric, y - 1))))
        elif kind in {"period", "cagr"}:
            ys = sorted(meta["years"]) if meta.get("years") else plan_years
            if len(ys) < 2:
                errors.append((spec, "CAGR requiert au moins deux exercices" if kind == "cagr"
                               else "Variation de periode : deux exercices requis"))
                continue
            first, last = ys[0], ys[-1]
            inputs = (("end", metric, last), ("start", metric, first)) if kind == "cagr" else (("cur", metric, last), ("prev", metric, first))
            jobs.append(CalcJob(name, spec, prog, unit, kind, variant, last, first, inputs,
                                n=float(last - first) if kind == "cagr" else None))
        else:
            try:
                names = program_variables(prog)
            except CalcError as ex:
                errors.append((spec, str(ex)))
                continue
            for y in _scope(meta, years):
                jobs.append(CalcJob(name, spec, prog, unit, "free" if kind == "free" else "named", "", y, None,
                                    tuple((n, n, y) for n in names)))
    return list(dict.fromkeys(jobs)), errors


def expected_calcs(plan: Plan) -> list[tuple[str, str, int]]:
    """(entite, nom, exercice) que le plan exige, pour toutes les entreprises."""
    jobs, _ = expand_jobs(plan)
    return list(dict.fromkeys((e, j.name, j.year) for e in plan.entities for j in jobs))


def required_targets(plan: Plan) -> list[tuple[str, int, str]]:
    """(entite, exercice, indicateur) INDISPENSABLES : entrees des calculs + indicateurs demandes seuls."""
    jobs, _ = expand_jobs(plan)
    needed = {(m, y) for j in jobs for _, m, y in j.inputs}
    input_metrics = {m for m, _ in needed}
    years = plan.fiscal_years or [0]
    standalone = [(m, y) for m in plan.metrics if m not in input_metrics for y in years]
    pairs = list(dict.fromkeys(sorted(needed, key=lambda t: (t[0], t[1])) + standalone))
    return [(e, y, m) for e in plan.entities for m, y in pairs]


def optional_targets(plan: Plan) -> list[tuple[str, int, str]]:
    """Indicateurs listes par le plan pour tous ses exercices : extraits au mieux, jamais bloquants."""
    years = plan.fiscal_years or [0]
    return [(e, y, m) for e in plan.entities for m in plan.metrics for y in years]
