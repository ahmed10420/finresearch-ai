"""Topic-specific retrieval with explicit document scope; no index mutations."""
from __future__ import annotations
import re
from .retrieval_grader import grade_topics, rewrite_query, is_growth_topic


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def topics_for(plan, question):
    topics = list(plan.qualitative_queries)
    q = question.lower()
    # Backstop when the planner omits an explicit narrative requirement.
    rules = [
        (r"(?:drivers|factors|why|causes|facteurs|pourquoi).{0,80}(?:growth|increase|revenue|croissance|sales)|(?:growth|revenue|sales).{0,50}(?:drivers|factors|causes)", "business drivers of revenue growth management discussion net sales by product and services"),
        (r"foreign.exchange|exchange.rate|currency risk|risque de change", "foreign exchange currency risks"),
        (r"supply.chain|manufacturing risks|chaîne d.approvisionnement", "supply chain manufacturing disruption risks"),
        (r"competition|competitive risks|concurrence", "competition pricing and competitive risks"),
        (r"\b(?:risks?|risques?)\b", "key risk factors business financial risks"),
    ]
    # Split explicit compound requests into independent retrieval targets.
    explicit = [topic for pattern, topic in rules[:4] if re.search(pattern, q)]
    if len(explicit) > 1:
        topics = explicit + [t for t in topics if not any(re.search(p, t.lower()) for p, _ in rules)]
    # Use specific risk topics rather than a redundant general one when appropriate.
    for pattern, topic in rules:
        if re.search(pattern, q) and not any(norm(topic)==norm(t) for t in topics):
            if topic.startswith("key risk") and any(re.search(p,q) for p,_ in rules[1:4]):
                continue
            # Planner topics already cover the same topic? Keep its wording.
            if any(re.search(pattern, t.lower()) for t in topics):
                continue
            topics.append(topic)
    if not topics and plan.question_type == "qualitative":
        topics = [question]
    return topics[:8]


def retrieve_qualitative(state, ctx):
    """Recherche par sujet + jugement GROUPE par (entreprise, exercice) avec pool de candidats partage.

    - 1 recherche par sujet, dedoublonnage des chunks par chunk_id, sans perdre leur association a plusieurs sujets ;
    - 1 appel Grader pour tous les sujets (chaque sujet est juge explicitement : un passage accepte pour un sujet
      n'est JAMAIS accepte automatiquement pour un autre) ;
    - 1 seule relance, uniquement pour les sujets reellement rejetes, sur (nouveaux resultats + pool deja vu) ;
    - une erreur technique du Grader n'est pas un rejet : statut "error"/"ungraded", signale par le Verifier.
    """
    plan = state["plan"]
    scope = state.get("scope") or {}
    topics = topics_for(plan, state["question"])
    if not topics:
        return [], []
    passages, evidence = {}, []
    entities = plan.entities or [scope.get("company") or "company"]
    for entity in entities:
        company = (ctx.retriever.resolve_company(entity) if hasattr(ctx.retriever, "resolve_company") else None) or entity
        if scope.get("company"):
            scoped = (ctx.retriever.resolve_company(scope["company"]) if hasattr(ctx.retriever, "resolve_company") else None) or scope["company"]
            if norm(company) != norm(scoped):
                continue
        years = [int(scope["fiscal_year"])] if scope.get("fiscal_year") else (plan.qualitative_years or plan.fiscal_years)
        if not years:
            latest = ctx.retriever.latest_year(company) if hasattr(ctx.retriever, "latest_year") else None
            years = [latest] if latest else [None]
        for year in sorted(set(years), key=lambda y: y or 0):
            filters = {"company": company}
            if year:
                filters["fiscal_year"] = year
            if scope.get("doc_name"):
                filters["doc_name"] = scope["doc_name"]
            cache: dict[str, list] = {}

            def search(q, _f=filters, _c=company, _y=year):
                if q not in cache:
                    hits = ctx.retriever.search_multi([q], k=min(ctx.k, 4), filters=_f, rerank_query=q)
                    cache[q] = [c for c in hits if norm(c.company) == norm(_c)
                                and (not _y or c.fiscal_year == _y)
                                and (not scope.get("doc_name") or c.doc_name == scope["doc_name"])]
                return cache[q]

            queries, pool, searches = {}, {}, {}
            for topic in topics:
                q = f"{company} FY{year or ''} annual report {topic}"
                if is_growth_topic(topic):
                    q = rewrite_query(company, year, topic, q, "actual year-over-year drivers")
                queries[topic] = q
                searches[topic] = 1
                for c in search(q):
                    pool.setdefault(c.chunk_id, c)
            grades = grade_topics(ctx, topics, company, year, list(pool.values()), fallback_ungraded=True)
            llm_on = getattr(ctx, "llm", None) is not None
            redo = [t for t in topics if grades[t].status == "rejected"] if llm_on else []
            if redo:
                for t in redo:
                    searches[t] += 1
                    for c in search(rewrite_query(company, year, t, queries[t], grades[t].reason, retry=True)):
                        pool.setdefault(c.chunk_id, c)
                again = grade_topics(ctx, redo, company, year, list(pool.values()), fallback_ungraded=True)
                grades.update(again)
            for topic in topics:
                g = grades[topic]
                print(f"[GRADER] {company} FY{year} | {topic} | {g.status} accepted={len(g.accepted)} searches={searches[topic]} | {g.reason}")
                ids = list(dict.fromkeys(c.chunk_id for c in g.accepted))
                for c in g.accepted:
                    passages[c.chunk_id] = c
                evidence.append({"company": company, "year": year, "topic": topic, "chunk_ids": ids,
                                 "doc_name": scope.get("doc_name"), "searches": searches[topic],
                                 "grading_reason": g.reason, "status": g.status})
    return list(passages.values()), evidence
