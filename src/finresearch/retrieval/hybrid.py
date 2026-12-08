"""Recherche hybride : dense (Qdrant) + BM25, fusion RRF, boost tableaux, reranking cross-encoder."""
from __future__ import annotations

import re
import json
from collections import OrderedDict, defaultdict

from ..config import settings
from ..schemas import Chunk
from ..tools.metrics import NUMERIC_INTENT_WORDS
from ..tools.profiling import PROFILE


class Reranker:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.rerank_model
        self._model = None

    def ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            import torch

            gpu = torch.cuda.is_available()

            self._model = CrossEncoder(
                self.model_name,
                device="cuda" if gpu else "cpu",
                max_length=512,
                model_kwargs={"torch_dtype": torch.float16} if gpu else {}
            )

            print("[RERANKER] Device:", self._model.device)
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top_k: int) -> list[Chunk]:
        if not chunks:
            return []
        self.ensure_model()
        with PROFILE.stage("retrieval.rerank", pairs=len(chunks)):
            scores = self._model.predict([(query, c.contextual()[:2000]) for c in chunks], batch_size=1 if str(self._model.device).startswith("cuda") else 32,
                                         show_progress_bar=False)
        ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
        return [c for c, _ in ranked[:top_k]]


def rrf(rankings: list[list[Chunk]], k: int = 60, boosts: dict[str, float] | None = None) -> list[Chunk]:
    """Reciprocal Rank Fusion : score(d) = sum 1 / (k + rang)."""
    score: dict[str, float] = defaultdict(float)
    keep: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, c in enumerate(ranking):
            score[c.chunk_id] += 1.0 / (k + rank + 1)
            keep[c.chunk_id] = c
    for cid, b in (boosts or {}).items():
        if cid in score:
            score[cid] += b
    return [keep[cid] for cid in sorted(score, key=lambda x: -score[x])]


def has_numeric_intent(query: str) -> bool:
    q = query.lower()
    return any(w in q for w in NUMERIC_INTENT_WORDS) or bool(re.search(r"\d", q))


class Retriever:
    """Modes : 'dense' (RAG classique) | 'bm25' | 'hybrid'. Options : rerank, table_boost."""

    def __init__(self, corpus, reranker: Reranker | None = None, *, mode: str = "hybrid",
                 rerank: bool = True, table_boost: float = 0.004, candidates: int = 30):
        self.corpus = corpus
        self.reranker = reranker or Reranker()
        self.mode, self.rerank_enabled, self.table_boost, self.candidates = mode, rerank, table_boost, candidates
        self._cache: OrderedDict = OrderedDict()      # recherches identiques reutilisees (sujets, retries, verifier)
        self._cache_max = 128

    def _cached(self, key, compute):
        key = key + (self.mode, self.rerank_enabled, len(getattr(self.corpus, "chunks", []) or []))
        if key in self._cache:
            self._cache.move_to_end(key)
            PROFILE.add("retrieval.cache_hit", 0.0)
            return list(self._cache[key])
        out = compute()
        self._cache[key] = list(out)
        if len(self._cache) > self._cache_max:
            self._cache.popitem(last=False)
        return out

    # delegations pour les agents
    def resolve_company(self, name): return self.corpus.resolve_company(name)
    def latest_year(self, company): return self.corpus.latest_year(company)

    def _candidates(self, query: str, filters: dict | None) -> list[Chunk]:
        n = self.candidates
        if self.mode == "dense":
            return [c for c, _ in self.corpus.dense_search(query, n, filters)]
        if self.mode == "bm25":
            return [c for c, _ in self.corpus.bm25_search(query, n, filters)]
        dense = [c for c, _ in self.corpus.dense_search(query, n, filters)]
        lex = [c for c, _ in self.corpus.bm25_search(query, n, filters)]
        boosts = None
        if self.table_boost and has_numeric_intent(query):  # recherche « table-aware »
            boosts = {c.chunk_id: self.table_boost for c in dense + lex if c.kind == "table"
                      or c.section in {"income statement", "balance sheet", "cash flow statement"}}
        return rrf([dense, lex], boosts=boosts)

    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list[Chunk]:
        def run():
            with PROFILE.stage("retrieval.search"):
                cands = self._candidates(query, filters)
                if self.rerank_enabled and settings.use_reranker:
                    return self.reranker.rerank(query, cands[: self.candidates], k)
                return cands[:k]
        return self._cached(("s", query, k, json.dumps(filters, sort_keys=True, default=str)), run)

    def search_multi(self, queries: list[str], k: int = 6, filters: dict | None = None,
                     rerank_query: str | None = None) -> list[Chunk]:
        """Plusieurs reformulations -> fusion RRF -> reranking unique sur la requete principale."""
        def run():
            with PROFILE.stage("retrieval.search_multi"):
                lists = [self._candidates(q, filters) for q in queries]
                fused = rrf(lists)[: self.candidates]
                if self.rerank_enabled and settings.use_reranker:
                    return self.reranker.rerank(rerank_query or queries[0], fused, k)
                return fused[:k]
        return self._cached(("m", tuple(queries), k, json.dumps(filters, sort_keys=True, default=str), rerank_query), run)
