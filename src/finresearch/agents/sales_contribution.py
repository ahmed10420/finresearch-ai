"""Compute changes from accepted, unambiguous consolidated annual tables."""
from __future__ import annotations
import math
import re

from ..schemas import CalcResult
from ..retrieval.financial_context import primary_statement, table_scale, _annual_value
from ..tools.financial_calc import to_base, run_program

# Recognized complete product/service breakdowns, not company-specific values.
ROWS = (
    ("Products", "Services", "Total net sales"),
    ("Product", "Service and other", "Total revenue"),
    ("Product", "Services", "Total revenue"),
    ("Products", "Services", "Total revenue"),
)


def contribution_calcs(state, ctx):
    # Le declenchement depend de la QUESTION et des PREUVES acceptees, jamais de la classification du plan
    # (qualitative / numerique / mixte) : toutes les classifications valides donnent les memes calculs.
    question = state["question"]
    q = question.lower()
    if not (re.search(r"\bproducts?\b", q) and re.search(r"\bservices?\b", q)
            and re.search(r"\b(?:growth|increase|decrease|decline|change|contribution|contribute)\b", q)
            and re.search(r"\b(?:revenue|sales)\b", q)):
        return []
    years = sorted({int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question)})
    if len(years) != 2 or years[1] != years[0] + 1:
        return []  # Do not infer a missing or ambiguous comparison period.
    prev_year, cur_year = years
    corpus = getattr(ctx.retriever, "corpus", None)
    if corpus is None:
        return []
    scope = state.get("scope") or {}
    groups = state.get("qualitative_evidence", [])
    accepted = {cid for g in groups if g.get("year") == cur_year for cid in g.get("chunk_ids", [])}
    candidates = {}
    for ch in state.get("passages", []):
        if ch.chunk_id not in accepted or ch.fiscal_year != cur_year or ch.kind != "table":
            continue
        if scope.get("fiscal_year") and int(scope["fiscal_year"]) != cur_year:
            continue
        if scope.get("doc_name") and ch.doc_name != scope["doc_name"]:
            continue
        if not any(ch.chunk_id in g.get("chunk_ids", []) and g.get("company") == ch.company
                   and g.get("year") == cur_year for g in groups):
            continue
        if not primary_statement(corpus, ch) or "$" not in ch.text:
            continue
        scale = table_scale(corpus, ch)
        if scale not in {"units", "thousands", "millions", "billions"}:
            continue
        for labels in ROWS:
            pairs = [(_annual_value(ch.text, cur_year, label), _annual_value(ch.text, prev_year, label)) for label in labels]
            if any(v is None or not math.isfinite(v) or v < 0 for pair in pairs for v in pair):
                continue
            # A complete consolidated breakdown must reconcile to the total in BOTH years.
            if not all(math.isclose(pairs[0][i] + pairs[1][i], pairs[2][i], rel_tol=0, abs_tol=1e-6) for i in (0, 1)):
                continue
            values = tuple((to_base(cur, scale), to_base(prev, scale)) for cur, prev in pairs)
            candidates.setdefault(ch.company, []).append((ch, labels, values))
            break
    results = []
    for company, found in sorted(candidates.items()):
        ch, labels, pairs = found[0]
        if any(other[2] != pairs for other in found[1:]):
            continue  # Conflicting tables: abstain.
        for metric, label, (cur, prev) in zip(("products", "services", "total"), labels, pairs):
            inputs = {"cur": cur, "prev": prev}
            value, _ = run_program("subtract(cur, prev)", inputs)
            results.append(CalcResult(name=f"sales_change:{metric}", entity=company,
                fiscal_year=cur_year, program="subtract(cur, prev)", inputs=inputs,
                input_sources={"cur": ch.chunk_id, "prev": ch.chunk_id}, value=float(value), unit="USD",
                note=f"Reported {label}: FY{cur_year} minus FY{prev_year}; signed change in USD"))
    return results
