"""Instrumentation et reutilisation des recherches (probleme E)."""
from types import SimpleNamespace

from finresearch.retrieval.hybrid import Retriever
from finresearch.schemas import Chunk
from finresearch.tools.profiling import PROFILE


class CountingCorpus:
    def __init__(self):
        self.chunks = [Chunk(chunk_id=f"c{i}", doc_name="d", company="Z", fiscal_year=2024, page=0, kind="text", text="t") for i in range(3)]
        self.dense = self.lex = 0

    def dense_search(self, q, k, filters=None):
        self.dense += 1
        return [(c, 1.0) for c in self.chunks]

    def bm25_search(self, q, k, filters=None):
        self.lex += 1
        return [(c, 1.0) for c in self.chunks]


def test_identical_searches_are_served_from_cache_and_filters_are_part_of_the_key():
    corpus = CountingCorpus()
    r = Retriever(corpus, reranker=SimpleNamespace(rerank=lambda q, c, k: c[:k]), rerank=False)
    PROFILE.reset()
    a = r.search_multi(["q"], k=2, filters={"company": "Z"})
    b = r.search_multi(["q"], k=2, filters={"company": "Z"})
    c = r.search_multi(["q"], k=2, filters={"company": "Y"})
    assert [x.chunk_id for x in a] == [x.chunk_id for x in b] and corpus.dense == 2 and corpus.lex == 2
    assert PROFILE.snapshot()["retrieval.cache_hit"]["calls"] == 1 and PROFILE.snapshot()["retrieval.search_multi"]["calls"] == 2


def test_cache_returns_copies_and_is_invalidated_when_the_corpus_changes():
    corpus = CountingCorpus()
    r = Retriever(corpus, reranker=SimpleNamespace(rerank=lambda q, c, k: c[:k]), rerank=False)
    first = r.search_multi(["q"], k=3)
    first.clear()                                                  # la mutation par l'appelant ne corrompt pas le cache
    assert len(r.search_multi(["q"], k=3)) == 3
    corpus.chunks.append(Chunk(chunk_id="new", doc_name="d", company="Z", fiscal_year=2024, page=0, kind="text", text="t"))
    r.search_multi(["q"], k=3)
    assert corpus.dense == 2                                       # nouveau chunk => recherche refaite


def test_profile_snapshot_and_summary():
    PROFILE.reset()
    with PROFILE.stage("agent.x"):
        pass
    PROFILE.add("llm.grader", 1.5, prompt_tokens=100, completion_tokens=20)
    snap = PROFILE.snapshot()
    assert snap["llm.grader"]["completion_tokens"] == 20 and "llm.grader" in PROFILE.summary(total=3.0)


def test_graph_records_per_agent_and_llm_timings():
    from scripted_pipeline import GOOD, PLAN_QUAL, Q, PipelineLLM, make_ctx
    from finresearch.graph import run_graph
    PROFILE.reset()
    run_graph(make_ctx(PipelineLLM(PLAN_QUAL, GOOD)), Q)
    assert {"agent.planner", "agent.extractor", "agent.calculator", "agent.verifier", "agent.writer"} <= set(PROFILE.snapshot())
