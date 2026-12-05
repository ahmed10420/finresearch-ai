"""Agent VERIFIER : controles deterministes (entite, periode, unite, ancrage, recalcul) + boucle de reessai."""
from __future__ import annotations

import math

from ..ingestion.docmeta import normalize_name
from ..retrieval.financial_context import table_scale, is_pro_forma, ordinary_revenue, reported_revenue
from ..schemas import CalcResult, ExtractedValue, Issue
from ..tools.financial_calc import REFERENCE_IMPL
from ..tools.metrics import is_amount
from ..tools.numbers import financial_table_value, number_in_text
from .calculator import compute_all
from .sales_contribution import contribution_calcs
from .calc_plan import required_targets
from .common import AgentContext, State, vkey

RETRYABLE = {
    "MISSING_VALUE", "UNGROUNDED", "PERIOD_MISMATCH", "NO_EVIDENCE",
    "UNIT_UNKNOWN", "DOC_YEAR", "TABLE_VALUE_MISMATCH",
    "UNIT_MISMATCH", "PRO_FORMA", "REPORTED_REVENUE_MISMATCH", "NONFINITE",
}
VALID_SCALES = {"units", "thousands", "millions", "billions"}


def check(state: State, ctx: AgentContext) -> list[Issue]:
    plan, scope = state["plan"], state.get("scope") or {}
    values: dict[str, ExtractedValue] = state.get("values", {})
    chunks = state.get("chunks", {})
    issues: list[Issue] = []
    corpus = getattr(ctx.retriever, "corpus", None)

    # 1. Preuves manquantes
    for (e, y, m) in required_targets(plan):   # seules les valeurs INDISPENSABLES aux calculs / a la question
        if vkey(e, y, m) not in values:
            issues.append(Issue(code="MISSING_VALUE", entity=e, fiscal_year=y, metric=m,
                                message=f"Aucune valeur trouvee pour {m} ({e}, {y or 'n/a'})"))

    # 2. Controles par valeur
    for v in values.values():
        ref = dict(entity=v.entity, fiscal_year=v.fiscal_year, metric=v.metric)
        ch = chunks.get(v.chunk_id)
        if ch is None:
            issues.append(Issue(code="NO_EVIDENCE", message="Valeur sans passage source", **ref))
            continue
        if not math.isfinite(v.value):
            issues.append(Issue(code="NONFINITE", message="Non-finite value", **ref))
            continue
        if not number_in_text(v.value, ch.text):  # ancrage : le nombre existe dans le passage cite
            issues.append(Issue(code="UNGROUNDED", message=f"Le nombre {v.value:g} ne figure pas dans le passage cite "
                                                          f"(p.{ch.page + 1}) : possible hallucination", **ref))
        if v.fiscal_year and v.period and v.period != v.fiscal_year:
            issues.append(Issue(code="PERIOD_MISMATCH", message=f"Colonne lue = {v.period}, exercice demande = {v.fiscal_year}", **ref))
        if v.fiscal_year and ch.fiscal_year:
            if ch.fiscal_year < v.fiscal_year:
                issues.append(Issue(code="DOC_YEAR", message=f"Document FY{ch.fiscal_year} anterieur a l'exercice {v.fiscal_year}", **ref))
            elif ch.fiscal_year > v.fiscal_year + 2:
                issues.append(Issue(severity="warning", code="DOC_YEAR_FAR", message=f"Valeur issue d'un document FY{ch.fiscal_year} (comparatif)", **ref))
        if not scope.get("doc_name"):  # en mode document impose, le document fait foi
            want = ctx.retriever.resolve_company(v.entity) if hasattr(ctx.retriever, "resolve_company") else None
            if want and normalize_name(ch.company) != normalize_name(want):
                issues.append(Issue(code="ENTITY_MISMATCH", message=f"Passage de {ch.company}, entreprise demandee {want}", **ref))
        if is_amount(v.metric) and v.scale not in VALID_SCALES:
            issues.append(Issue(code="UNIT_UNKNOWN", message=f"Echelle d'unite non identifiee ({v.scale!r})", **ref))

        if is_amount(v.metric):
            scale = table_scale(corpus, ch)
            if scale and scale != v.scale:
                issues.append(Issue(code="UNIT_MISMATCH", message=f"Table unit {scale}, extracted {v.scale}", **ref))
        if v.metric == "revenue" and ordinary_revenue(state.get("question", ""), plan.metric_descriptions.get("revenue", "")):
            if corpus is not None and ch.kind == "table" and table_scale(corpus, ch) is None:
                issues.append(Issue(code="UNIT_UNKNOWN", message="Revenue table has no evidenced scale", **ref))
            if is_pro_forma(corpus, ch):
                issues.append(Issue(code="PRO_FORMA", message="Use actual consolidated revenue, not pro forma", **ref))
            canonical = reported_revenue(corpus, v.entity, v.fiscal_year, scope)
            if canonical:
                _, expected, scale, _ = canonical
                from ..tools.financial_calc import to_base
                if v.scale in VALID_SCALES and not math.isclose(
                    to_base(v.value, v.scale), to_base(expected, scale), rel_tol=1e-9, abs_tol=1e-6
                ):
                    issues.append(Issue(code="REPORTED_REVENUE_MISMATCH", message="Value differs from primary reported income statement", **ref))

        # Validation année-valeur pour les tableaux reconnus
        # Première version : chiffre d'affaires uniquement
        if v.metric == "revenue" and v.fiscal_year:
            expected = financial_table_value(
                ch.text,
                v.fiscal_year,
                "Total net sales",
            )
            if expected is not None and not math.isclose(
                v.value, expected, rel_tol=1e-9, abs_tol=1e-6,
            ):
                issues.append(Issue(
                    code="TABLE_VALUE_MISMATCH",
                    message=(
                        f"Valeur extraite = {v.value:g}, "
                        f"valeur du tableau FY{v.fiscal_year} = {expected:g}"
                    ),
                    **ref,
                ))

    # Qualitative evidence: check scope and retrieval coverage, not semantic entailment.
    from .qualitative import norm
    for group in state.get("qualitative_evidence", []):
        ids = group["chunk_ids"]
        status = group.get("status", "rejected")
        if status == "error":
            issues.append(Issue(severity="warning", code="QUAL_GRADER_ERROR",
                                message=f"Evidence grading failed (technical error, not a rejection): {group['topic']} / {group['company']} FY{group['year']}"))
        elif status == "ungraded" and ids:
            issues.append(Issue(severity="warning", code="QUAL_UNGRADED",
                                message=f"Evidence kept without relevance grading (grader unavailable): {group['topic']} / {group['company']} FY{group['year']}"))
        elif not ids:
            issues.append(Issue(severity="warning", code="QUAL_EVIDENCE_MISSING",
                                message=f"No evidence retrieved: {group['topic']} / {group['company']} FY{group['year']}"))
        for cid in ids:
            ch = chunks.get(cid)
            if (ch is None or norm(ch.company) != norm(group["company"])
                    or (group["year"] and ch.fiscal_year != group["year"])
                    or (group.get("doc_name") and ch.doc_name != group["doc_name"])):
                issues.append(Issue(code="QUAL_SCOPE_MISMATCH", metric=cid, message=f"Invalid qualitative source: {cid}"))

    # Recompute contextual contribution results from accepted source tables.
    expected_deltas = {(c.entity, c.fiscal_year, c.name): c for c in contribution_calcs(state, ctx)}
    actual_deltas = [c for c in state.get("calcs", []) if c.name.startswith("sales_change:")]
    actual_keys = {(c.entity, c.fiscal_year, c.name) for c in actual_deltas}
    if actual_keys != set(expected_deltas) or len(actual_keys) != len(actual_deltas):
        issues.append(Issue(code="QUAL_CALC_MISMATCH", message="Contextual sales calculations are missing or unexpected"))
    for c in actual_deltas:
        expected = expected_deltas.get((c.entity, c.fiscal_year, c.name))
        if (expected is None or c.status != "ok" or c.unit != "USD" or c.value is None
                or c.inputs != expected.inputs or c.input_sources != expected.input_sources
                or not math.isclose(c.value, expected.value, rel_tol=1e-9, abs_tol=1e-6)):
            issues.append(Issue(code="QUAL_CALC_MISMATCH", message=f"Invalid source-based change: {c.name}"))

    # 3. Controles des calculs : recalcul independant + plausibilite
    for c in state.get("calcs", []):
        ref = dict(entity=c.entity, fiscal_year=c.fiscal_year, metric=c.name)
        if c.status == "error":
            issues.append(Issue(code="CALC_FAILED", message=c.note, **ref))
        if c.status != "ok" or c.value is None:
            continue
        base = c.name.split(":")[0]
        impl = REFERENCE_IMPL.get(base if base in {"yoy_growth", "yoy_change", "period_growth", "period_change", "sales_change"} else c.name)
        if impl:
            try:
                expected = impl(c.inputs)
                if not math.isclose(expected, c.value, rel_tol=1e-9, abs_tol=1e-9):
                    issues.append(Issue(code="RECOMPUTE_MISMATCH", message=f"Recalcul {expected:.6g} != {c.value:.6g}", **ref))
            except (KeyError, ZeroDivisionError):
                pass
        if (c.unit == "%" and abs(c.value) > 1000) or (c.unit == "x" and abs(c.value) > 1000):
            issues.append(Issue(severity="warning", code="CALC_SANITY", message=f"Resultat atypique ({c.value:.4g} {c.unit}) : verifier unites/periodes", **ref))
    return issues


def verify_node(state: State, ctx: AgentContext) -> dict:
    issues = check(state, ctx)
    attempt = state.get("attempt", 0)
    retry = list(dict.fromkeys(
        (i.entity, i.fiscal_year, i.metric) for i in issues
        if i.severity == "error" and i.code in RETRYABLE and i.metric and i.fiscal_year is not None
    ))
    trace = state.get("trace", []) + [
        f"VERIFIER[{attempt}]: {sum(i.severity == 'error' for i in issues)} erreurs, {sum(i.severity == 'warning' for i in issues)} alertes"]
    if retry and attempt < ctx.max_retries:
        return {"issues": issues, "pending": retry, "attempt": attempt + 1, "trace": trace + [f"VERIFIER: reessai sur {len(retry)} cible(s)"]}

    # Etat final : on ecarte les valeurs invalides et on recalcule pour ne jamais publier de chiffre non prouve.
    bad = {vkey(i.entity, i.fiscal_year, i.metric) for i in issues
           if i.severity == "error" and i.code in (RETRYABLE - {"MISSING_VALUE"} | {"ENTITY_MISMATCH"})}
    values = {k: v for k, v in state.get("values", {}).items() if k not in bad}
    calcs = compute_all(state, ctx, values)
    return {"issues": issues, "values": values, "calcs": calcs, "pending": [], "trace": trace}


def route_after_verify(state: State) -> str:
    return "extract" if state.get("pending") else "write"
