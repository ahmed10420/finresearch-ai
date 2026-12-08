"""Les configurations de l'ablation scientifique.

A  LLM seul                         (aucune recherche)
B  RAG classique                    (dense uniquement, sans reranking)
C  RAG avance                       (hybride BM25+dense, RRF, boost tableaux, reranker)
D  C + calculateur Python           (le LLM propose un programme, Python l'execute)
E  Systeme multi-agents complet     (Planner, Extractor, Calculator, Verifier avec reessais, Writer)
E_noverify  E sans Verifier         (ablation supplementaire : isole l'apport du Verifier)
"""
from __future__ import annotations

from .agents.common import AgentContext
from .graph import run_graph
from .llm import LLM
from .schemas import Chunk
from .tools.financial_calc import CalcError, SCALES, run_program, to_base

CONFIGS = ["A", "B", "C", "D", "E", "E_noverify"]

ANSWER_SYSTEM = """You answer questions about companies' annual reports (10-K). Be concise and give figures with their unit.
If sources are provided, use ONLY them and add a tag like [S1] after each sentence containing a figure or fact;
if they are insufficient, say so. Do not give investment advice."""

D_SYSTEM = """You answer a financial question from 10-K excerpts, but you NEVER do arithmetic: a Python tool will.
Return ONLY JSON:
{"variables": {"<name>": {"value": <number exactly as printed>, "scale": "units|thousands|millions|billions|percent|ratio", "source": "S2"}},
 "program": "flat program over variable names, e.g. subtract(a, b), divide(#0, b) -- or empty if no computation is needed",
 "result_scale": "units|thousands|millions|billions|percent|ratio",
 "answer": "final answer sentence with [S#] tags; write {RESULT} where the computed number goes"}
Allowed ops: add subtract multiply divide exp pct pct_change avg greater. Copy numbers exactly; do not convert or round."""


def _filters(scope: dict | None) -> dict | None:
    scope = scope or {}
    if scope.get("doc_name"):
        return {"doc_name": scope["doc_name"]}
    if scope.get("company"):
        return {"company": scope["company"]}
    return None


def _render(chunks: list[Chunk], limit: int = 2500) -> str:
    return "\n\n".join(f"[S{i + 1}] ({c.company}, FY{c.fiscal_year}, page {c.page + 1})\n{c.text[:limit]}" for i, c in enumerate(chunks))


def _result(answer: str, sources: list[Chunk], retrieved: list[Chunk], derived=None, report=None, issues=None, trace=None) -> dict:
    return {
        "answer": answer,
        "sources": {f"S{i + 1}": c.model_dump() for i, c in enumerate(sources)},
        "retrieved": [{"chunk_id": c.chunk_id, "doc_name": c.doc_name, "page": c.page} for c in retrieved],
        "derived": derived or [], "report": report, "issues": issues or [], "trace": trace or [],
    }


def make_pipeline(config: str, llm: LLM, corpus, *, rag_k: int = 6, retriever_mode: str | None = None):
    """Retourne fn(question, scope=None) -> dict(answer, sources, retrieved, derived, report, issues, trace)."""
    from .retrieval.hybrid import Retriever

    if config == "A":
        def run_a(question, scope=None):
            return _result(llm.complete("Answer concisely from your own knowledge of public companies' annual reports.", question), [], [])
        return run_a

    if config == "B":
        retriever = Retriever(corpus, mode="dense", rerank=False, table_boost=0)
    else:
        from .retrieval.r2b import make_retriever
        retriever = make_retriever(corpus, mode=retriever_mode)

    if config in {"B", "C"}:
        def run_rag(question, scope=None):
            hits = retriever.search(question, k=rag_k, filters=_filters(scope))
            ans = llm.complete(ANSWER_SYSTEM, f"Question: {question}\n\nSources:\n{_render(hits)}")
            return _result(ans, hits, hits)
        return run_rag

    if config == "D":
        def run_d(question, scope=None):
            hits = retriever.search(question, k=rag_k, filters=_filters(scope))
            data = llm.complete_json(D_SYSTEM, f"Question: {question}\n\nSources:\n{_render(hits)}", max_tokens=900)
            derived, answer, trace = [], str(data.get("answer", "")), []
            prog = str(data.get("program") or "").strip()
            if prog:
                try:
                    variables = {}
                    for name, v in (data.get("variables") or {}).items():
                        sc = str(v.get("scale") or "units").lower()
                        variables[name] = to_base(float(str(v["value"]).replace(",", "")), sc) if sc in {"units", "thousands", "millions", "billions"} else float(str(v["value"]).replace(",", ""))
                    res, _ = run_program(prog, variables)
                    rs = str(data.get("result_scale") or "").lower()
                    if isinstance(res, float) and rs in {"units", "thousands", "millions", "billions"}:
                        res = res / SCALES[rs]
                    derived = [res] if isinstance(res, float) else []
                    answer = answer.replace("{RESULT}", f"{res:,.2f}" if isinstance(res, float) else str(res))
                    trace.append(f"PYTHON: {prog} = {res}")
                except (CalcError, KeyError, ValueError, TypeError) as e:
                    trace.append(f"PYTHON: echec ({e})")
            return _result(answer, hits, hits, derived=derived, trace=trace)
        return run_d

    if config in {"E", "E_noverify"}:
        ctx = AgentContext(llm=llm, retriever=retriever, max_retries=2, use_verifier=(config == "E"), k=rag_k)

        def run_e(question, scope=None):
            st = run_graph(ctx, question, scope)
            rep = st["report"]
            chunks = st.get("chunks", {})
            return _result(
                (rep.answer + " " + rep.analysis).strip(),
                [chunks[s.chunk_id] for s in rep.sources if s.chunk_id in chunks], list(chunks.values()),
                derived=[c.value for c in st.get("calcs", []) if c.value is not None], report=rep, issues=rep.issues, trace=st.get("trace", []),
            ) | {"sources": {s.sid: chunks[s.chunk_id].model_dump() for s in rep.sources if s.chunk_id in chunks}}
        return run_e

    raise ValueError(f"Configuration inconnue: {config}")
