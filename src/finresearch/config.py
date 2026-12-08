"""Configuration centralisee (variables d'environnement / .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


def _bool(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


class Settings:
    root = ROOT
    data_dir = Path(os.getenv("DATA_DIR", ROOT / "data"))
    raw_pdfs = data_dir / "raw_pdfs"
    parsed_dir = data_dir / "parsed"
    eval_dir = data_dir / "eval"
    qdrant_path = data_dir / "qdrant"
    results_dir = ROOT / "eval" / "results"

    # LLM
    llm_provider = os.getenv("LLM_PROVIDER", "openai")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY")
    llm_base_url = os.getenv("LLM_BASE_URL") or None
    judge_model = os.getenv("JUDGE_MODEL") or llm_model
    price_in = float(os.getenv("LLM_PRICE_IN", "0"))
    price_out = float(os.getenv("LLM_PRICE_OUT", "0"))

    # Retrieval
    retriever_mode = os.getenv("RETRIEVER_MODE", "r2b").strip().lower()
    embed_model = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    query_prefix = os.getenv("EMBED_QUERY_PREFIX", "")      # ex: "query: " pour e5
    passage_prefix = os.getenv("EMBED_PASSAGE_PREFIX", "")  # ex: "passage: " pour e5
    rerank_model = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
    use_reranker = _bool("USE_RERANKER", "1")
    qdrant_url = os.getenv("QDRANT_URL") or None
    collection = os.getenv("QDRANT_COLLECTION", "finresearch")

    # Ingestion
    pdf_parser = os.getenv("PDF_PARSER", "pymupdf")
    page_offset = int(os.getenv("PAGE_OFFSET", "0"))

    # Agents
    max_retries = int(os.getenv("MAX_RETRIES", "2"))
    seed = 42


settings = Settings()
for _d in (settings.raw_pdfs, settings.parsed_dir, settings.eval_dir, settings.results_dir):
    _d.mkdir(parents=True, exist_ok=True)
