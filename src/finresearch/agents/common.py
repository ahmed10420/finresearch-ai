"""Etat partage du graphe, contexte des agents et utilitaires de planification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from ..llm import LLM
from ..schemas import CalcResult, Chunk, ExtractedValue, Issue, Plan, Report
from ..tools.metrics import is_amount


class State(TypedDict, total=False):
    question: str
    scope: dict                      # {'doc_name':..., 'company':..., 'fiscal_year':...}
    plan: Plan
    values: dict[str, ExtractedValue]
    chunks: dict[str, Chunk]         # tous les passages recuperes (preuves)
    qualitative_evidence: list[dict]
    passages: list[Chunk]            # questions qualitatives
    calcs: list[CalcResult]
    issues: list[Issue]
    pending: list[tuple]             # (entite, annee, indicateur) a (re)extraire
    attempt: int
    report: Report
    trace: list[str]


@dataclass
class AgentContext:
    llm: LLM
    retriever: object
    max_retries: int = 2
    use_verifier: bool = True
    k: int = 6


def vkey(entity: str, year: int, metric: str) -> str:
    return f"{entity}|{year}|{metric}"


def yoy_years(plan: Plan) -> list[int]:
    ys = sorted(plan.fiscal_years)
    return ys[1:] if len(ys) > 1 else ys


def required_metrics(plan: Plan) -> list[str]:
    """Indicateurs du plan + variables referencees par les calculs (deduplique, ordre stable)."""
    from .calc_plan import expand_jobs

    jobs, _ = expand_jobs(plan)
    out = list(plan.metrics) + [m for j in jobs for _, m, _ in j.inputs]
    return list(dict.fromkeys(out))


def plan_targets(plan: Plan) -> list[tuple[str, int, str]]:
    """Cibles d'extraction (au mieux) : indispensables + indicateurs listes par le plan pour tous ses exercices.

    Les exercices N-1 des croissances et les exercices limites par une portee '@' viennent des calculs eux-memes.
    """
    from .calc_plan import optional_targets, required_targets

    return list(dict.fromkeys(required_targets(plan) + optional_targets(plan)))


def base_value(v: ExtractedValue) -> float:
    from ..tools.financial_calc import to_base

    return to_base(v.value, v.scale) if is_amount(v.metric) else v.value
