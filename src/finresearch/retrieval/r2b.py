"""R2b hybrid retrieval with multi-query integration for the financial agents."""
from __future__ import annotations

from ..config import settings
from ..tools.profiling import PROFILE
from .query_rewrite import rewrite_financial_query
from .hybrid import Retriever, Reranker, has_numeric_intent, rrf

N = 50
RERANK_N = 20
TABLE_BOOST = .004


class R2bRetriever:
    """Same public interface as legacy Retriever; caller k and scopes are retained."""
    def __init__(self, corpus, *, mode="r2b", reranker=None):
        if mode != "r2b":
            raise ValueError(f"Unsupported R2b mode: {mode}")
        self.corpus = corpus
        self.retriever_mode = mode
        self.mode = "hybrid"
        self.rerank_enabled = True
        self.candidates = N
        self.table_boost = TABLE_BOOST
        self.reranker = reranker or Reranker()
        self.last_branch = None
        self.route_counts = {"R2b": 0}

    def resolve_company(self, name):
        return self.corpus.resolve_company(name)

    def latest_year(self, company):
        return self.corpus.latest_year(company)

    def _r2b_candidates(self, query, filters):
        dense = [c for c, _ in self.corpus.dense_search(query, N, filters)]
        bm = [c for c, _ in self.corpus.bm25_search(query, N, filters)]
        boosts = {c.chunk_id: TABLE_BOOST for c in dense + bm if c.kind == 'table' or
                  c.section in {'income statement', 'balance sheet', 'cash flow statement'}} if has_numeric_intent(query) else None
        return rrf([dense, bm], boosts=boosts)

    def _run(self, queries, k, filters, rq):
        if not queries or k <= 0:
            return []
        branch = 'R2b'
        self.last_branch = branch
        self.route_counts[branch] += 1
        PROFILE.add('retrieval.route.' + branch, 0.0)
        qs = list(dict.fromkeys(rewrite_financial_query(q) for q in queries))
        lists = [self._r2b_candidates(q, filters) for q in qs]
        # Singleton: exact benchmark fusion. Multiple: original agent-style RRF across formulations.
        fused = (lists[0] if len(lists) == 1 else rrf(lists))[:RERANK_N]
        if not settings.use_reranker:
            return fused[:k]
        query = rewrite_financial_query(rq)
        return self.reranker.rerank(query, fused, k)

    def search(self, query, k=5, filters=None):
        with PROFILE.stage('retrieval.search'):
            return self._run([query], k, filters, query)

    def search_multi(self, queries, k=6, filters=None, rerank_query=None):
        if not queries:
            return []
        rq = rerank_query or queries[0]
        with PROFILE.stage('retrieval.search_multi'):
            return self._run(queries, k, filters, rq)

    def search_planned(self, queries, *, metrics, k=6, filters=None, rerank_query=None):
        """Preserve the agent interface, caller filters and requested result count."""
        return self.search_multi(queries, k=k, filters=filters, rerank_query=rerank_query)


def make_retriever(corpus, *, mode=None):
    mode = (mode if mode is not None else settings.retriever_mode).strip().lower()
    if mode == 'legacy':
        return Retriever(corpus, mode='hybrid', rerank=True)
    return R2bRetriever(corpus, mode=mode)
