"""Services partages par l'API FastAPI, Streamlit et la CLI (singletons paresseux)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .config import settings
from .ingestion.chunker import chunk_document
from .ingestion.docmeta import parse_doc_name
from .ingestion.parser import parse_document
from .llm import LLM, USAGE
from .pipelines import make_pipeline


@lru_cache(maxsize=1)
def get_corpus():
    from .indexing.store import Corpus

    return Corpus()


@lru_cache(maxsize=1)
def get_llm() -> LLM:
    return LLM()


def ingest_pdf(path: Path, company: str | None = None, fiscal_year: int | None = None, doc_type: str | None = None,
               url: str = "", parser: str | None = None) -> int:
    """Parse -> chunk -> embed -> index. Retourne le nombre de nouveaux chunks."""
    path = Path(path)
    meta = parse_doc_name(path.stem)
    meta.update({k: v for k, v in dict(company=company, fiscal_year=fiscal_year, doc_type=doc_type).items() if v})
    meta.update(doc_name=path.stem, url=url)
    chunks = chunk_document(meta, parse_document(path, parser=parser))
    return get_corpus().add_chunks(chunks)


def analyze(question: str, scope: dict | None = None, config: str = "E", *, retriever_mode: str | None = None):
    """Execute une configuration et retourne (resultat, usage)."""
    fn = make_pipeline(config, get_llm(), get_corpus(), retriever_mode=retriever_mode)
    from .tools.profiling import PROFILE
    import time as _time

    PROFILE.reset()
    before = USAGE.snapshot()
    _t0 = _time.perf_counter()
    res = fn(question, scope)
    wall = _time.perf_counter() - _t0
    after = USAGE.snapshot()
    usage = {k: round(after[k] - before[k], 4) for k in after}
    usage["wall_s"] = round(wall, 3)
    usage["retriever_mode"] = "none" if config == "A" else "dense" if config == "B" else (retriever_mode or settings.retriever_mode)
    usage["profile"] = PROFILE.snapshot()
    if res.get("report") is not None:
        res["report"].usage = usage
    return res, usage
