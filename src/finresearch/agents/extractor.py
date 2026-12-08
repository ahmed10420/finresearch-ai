"""Agents RECHERCHER (RAG) + EXTRAIRE : retrouvent les passages/tableaux et en extraient des valeurs ancrees."""
from __future__ import annotations

from collections import defaultdict
import math
import re

from ..retrieval.financial_context import (preceding_text, table_scale, is_pro_forma, ordinary_revenue, reported_revenue)

from ..schemas import ExtractedValue
from ..tools.financial_calc import to_float, CalcError
from ..tools.metrics import METRICS, retrieval_queries
from .common import AgentContext, State, plan_targets, vkey

EXTRACT_SYSTEM = """You extract figures from excerpts of annual reports (10-K). Return ONLY JSON:
{"values": [{"metric": "...", "value": <number exactly as printed; negative if in parentheses>,
 "scale": "units|thousands|millions|billions|percent|ratio|per_share",
 "period": <fiscal year of the column you read, integer>,
 "source": "S2", "quote": "<verbatim snippet, max 200 chars, that contains the number>"}],
 "not_found": ["metric", ...]}
Rules:
- Use ONLY the excerpts. Copy numbers exactly as printed. Do NOT compute, convert or round.
- "scale" is the unit stated in the table header or text (e.g. "(In millions)" -> "millions").
- Read the column of the requested fiscal year, and the requested company only.
- Context before a table can identify its units and whether it is pro forma. Never assume units when no unit is stated.
- For total reported revenue, use actual consolidated results, not pro forma, segment or acquisition-only results unless explicitly requested.
- If the figure is absent or ambiguous, list the metric in "not_found"."""


def _render_chunks(hits, limit: int = 2500, corpus=None) -> str:
    return "\n\n".join(
        f"[S{i + 1}] ({c.company}, FY{c.fiscal_year} {c.doc_type}, page {c.page + 1}, {c.kind})\n{c.text[:limit]}"
        + (f"\n[Preceding table context; metadata only]\n{preceding_text(corpus, c)}" if preceding_text(corpus, c) else "")
        for i, c in enumerate(hits)
    )


def extract_node(state: State, ctx: AgentContext) -> dict:
    plan, scope, attempt = state["plan"], state.get("scope") or {}, state.get("attempt", 0)
    values = dict(state.get("values", {}))
    chunks = dict(state.get("chunks", {}))
    issues_by_target = {i.target: i.message for i in state.get("issues", [])}
    trace = list(state.get("trace", []))
    corpus = getattr(ctx.retriever, "corpus", None)
    k = ctx.k + 4 * attempt  # elargit la recherche a chaque reessai

    from .qualitative import retrieve_qualitative
    passages = list(state.get("passages", []))
    evidence = list(state.get("qualitative_evidence", []))
    if not evidence:
        passages, evidence = retrieve_qualitative(state, ctx)
        for c in passages:
            chunks[c.chunk_id] = c
        if evidence:
            trace.append(f"EXTRACTOR: {len(passages)} passages qualitatifs / {sum(g.get('searches', 1) for g in evidence)} recherches")
    if not plan.metrics and not plan.computations:
        return {"passages": passages, "qualitative_evidence": evidence, "chunks": chunks, "trace": trace, "pending": []}

    pending = state.get("pending") or plan_targets(plan)
    for t in pending:
        values.pop(vkey(*t), None)  # on remplace les valeurs rejetees
    groups: dict[tuple, list[str]] = defaultdict(list)
    for e, y, m in pending:
        groups[(e, y)].append(m)

    for (entity, year), metrics in groups.items():
        # Prefer explicit primary-statement evidence for ordinary total revenue.
        # This is an evidence lookup, not a hard-coded company answer.
        metrics = list(metrics)
        plain_revenue = ordinary_revenue(state["question"], plan.metric_descriptions.get("revenue", ""))
        if "revenue" in metrics and plain_revenue:
            found = reported_revenue(corpus, entity, year, scope)
            if found:
                ch, amount, scale, label = found
                chunks[ch.chunk_id] = ch
                row = next((line for line in ch.text.splitlines()
                            if line.startswith("|") and line.split("|")[1].strip().lower() == label.lower()), "")
                values[vkey(entity, year, "revenue")] = ExtractedValue(
                    entity=entity, fiscal_year=year, metric="revenue", value=amount,
                    scale=scale, period=year, chunk_id=ch.chunk_id, doc_name=ch.doc_name,
                    page=ch.page, quote=row[:300])
                metrics.remove("revenue")
                trace.append(f"EXTRACTOR[{attempt}]: {entity} FY{year} revenue -> primary statement")
        if not metrics:
            continue
        queries = []
        for m in metrics:
            queries += retrieval_queries(entity, year or None, m, plan.metric_descriptions.get(m))
        if attempt and plain_revenue and "revenue" in metrics:
            queries.append(f"{entity} fiscal year {year} reported total revenue consolidated income statements actual GAAP")
        rq = queries[0] if len(queries) == 1 else f"{entity} {year} " + ", ".join(metrics)
        if hasattr(ctx.retriever, "search_planned"):
            hits = ctx.retriever.search_planned(queries, metrics=metrics, k=k,
                                                filters=_filters(ctx, entity, scope), rerank_query=rq)
        else:
            hits = ctx.retriever.search_multi(queries, k=k, filters=_filters(ctx, entity, scope), rerank_query=rq)
        if plain_revenue and metrics == ["revenue"]:
            hits = [c for c in hits if not is_pro_forma(corpus, c)]
        for c in hits:
            chunks[c.chunk_id] = c
        spec = "\n".join(
            f"- {m}: {plan.metric_descriptions.get(m) or METRICS.get(m, {}).get('syn', [m])[0]}" for m in metrics
        )
        feedback = ""
        if attempt:
            feedback = "\nPrevious attempt failed: " + "; ".join(
                issues_by_target.get((entity, year, m), "no value") for m in metrics) + ". Look more carefully."
        user = (f"Company: {entity}\nFiscal year: {year or 'as asked in the question'}\nMetrics to extract:\n{spec}"
                f"{feedback}\n\nExcerpts:\n{_render_chunks(hits, corpus=corpus)}")
        try:
            data = ctx.llm.complete_json(EXTRACT_SYSTEM, user, max_tokens=1200, tag="extractor")
        except Exception as e:  # reponse non exploitable -> les cibles resteront « manquantes »
            trace.append(f"EXTRACTOR: echec JSON ({e})")
            continue
        for item in data.get("values", []):
            m = str(item.get("metric", "")).strip().lower()
            if m not in metrics:
                continue
            try:
                source = re.fullmatch(r"[Ss](\d+)", str(item.get("source", "")))
                if not source:
                    continue
                src = int(source.group(1)) - 1
                if not 0 <= src < len(hits):
                    continue
                ch = hits[src]
                if m == "revenue" and plain_revenue and is_pro_forma(corpus, ch):
                    continue

                # Refuser les unités absentes ou inconnues
                scale = str(item.get("scale") or "").strip().lower()
                valid_scales = {
                    "units", "thousands", "millions",
                    "billions", "percent", "ratio", "per_share",
                }
                if scale not in valid_scales:
                    continue

                # Vérifier que l'année extraite correspond à l'année demandée
                period = item.get("period")
                if year and (period is None or int(period) != year):
                    continue

                # Use explicit table scale instead of an unsupported LLM guess.
                from ..tools.metrics import is_amount
                evidenced_scale = table_scale(corpus, ch) if is_amount(m) else None
                if evidenced_scale:
                    scale = evidenced_scale
                elif corpus is not None and m == "revenue" and plain_revenue and ch.kind == "table":
                    continue  # never guess an amount scale for a revenue table
                amount = to_float(item["value"])
                if not math.isfinite(amount):
                    continue
                v = ExtractedValue(
                    entity=entity, fiscal_year=year, metric=m, value=amount,
                    scale=scale,
                    period=int(period) if period is not None else None,
                    chunk_id=ch.chunk_id, doc_name=ch.doc_name, page=ch.page, quote=str(item.get("quote", ""))[:300],
                )
            except (ValueError, IndexError, KeyError, TypeError, CalcError):
                continue
            values.setdefault(vkey(entity, year, m), v)
        trace.append(f"EXTRACTOR[{attempt}]: {entity} FY{year} -> {sum(1 for m in metrics if vkey(entity, year, m) in values)}/{len(metrics)} valeurs")
    return {"values": values, "chunks": chunks, "trace": trace, "pending": [],
            "passages": passages, "qualitative_evidence": evidence}


def _filters(ctx: AgentContext, entity: str, scope: dict) -> dict | None:
    if scope.get("doc_name"):
        return {"doc_name": scope["doc_name"]}
    comp = scope.get("company") or (ctx.retriever.resolve_company(entity) if hasattr(ctx.retriever, "resolve_company") else None)
    return {"company": comp} if comp else None
