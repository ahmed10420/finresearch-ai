"""Chargement, inspection et decoupage de FinanceBench (echantillon public de 150 questions)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import requests

from ..config import settings

RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QA_FILE = settings.eval_dir / "financebench_open_source.jsonl"
DOCINFO_FILE = settings.eval_dir / "financebench_document_information.jsonl"


def _get(url: str, dest: Path) -> None:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)


def download() -> None:
    _get(f"{RAW}/data/financebench_open_source.jsonl", QA_FILE)
    _get(f"{RAW}/data/financebench_document_information.jsonl", DOCINFO_FILE)


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def load() -> list[dict]:
    if not QA_FILE.exists():
        download()
    return _jsonl(QA_FILE)


def doc_info() -> dict[str, dict]:
    if not DOCINFO_FILE.exists():
        download()
    return {d["doc_name"]: d for d in _jsonl(DOCINFO_FILE)}


def split(rows: list[dict], per_type_dev: int = 5, seed: int = settings.seed) -> tuple[list[dict], list[dict]]:
    """Dev = 5 questions par type (15 au total) pour regler prompts/seuils ; test = les 135 autres, JAMAIS utilises pour regler."""
    rnd = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["financebench_id"]):
        by_type.setdefault(r["question_type"], []).append(r)
    dev_ids = set()
    for items in by_type.values():
        dev_ids |= {r["financebench_id"] for r in rnd.sample(items, min(per_type_dev, len(items)))}
    dev = [r for r in rows if r["financebench_id"] in dev_ids]
    test = [r for r in rows if r["financebench_id"] not in dev_ids]
    return dev, test


def gold_pages(row: dict) -> set[tuple[str, int]]:
    """Pages preuves annotees ; evidence_page_num est indexe a partir de 0 (verifie sur 3M_2018_10K)."""
    return {(e["doc_name"], int(e["evidence_page_num"]) - settings.page_offset) for e in row.get("evidence", [])}


def scope_for(row: dict, scope: str, info: dict[str, dict] | None = None) -> dict:
    if scope == "all":
        return {}
    s = {"company": row["company"]}
    if scope == "doc":
        s["doc_name"] = row["doc_name"]
        if info and row["doc_name"] in info:
            s["fiscal_year"] = info[row["doc_name"]].get("doc_period")
    return s


def download_pdfs(doc_names: list[str]) -> list[Path]:
    paths = []
    for name in doc_names:
        dest = settings.raw_pdfs / f"{name}.pdf"
        if not dest.exists():
            _get(f"{RAW}/pdfs/{name}.pdf", dest)
        paths.append(dest)
    return paths


def inspect(rows: list[dict]) -> dict:
    """Resume du schema : champs, types de questions, nombre de documents/entreprises, evidences par question."""
    from collections import Counter

    return {
        "n_questions": len(rows),
        "fields": sorted(rows[0].keys()),
        "evidence_fields": sorted(rows[0]["evidence"][0].keys()),
        "question_types": dict(Counter(r["question_type"] for r in rows)),
        "reasoning_types": dict(Counter(r["question_reasoning"] for r in rows)),
        "n_docs": len({r["doc_name"] for r in rows}),
        "n_companies": len({r["company"] for r in rows}),
        "evidence_per_question": dict(Counter(len(r["evidence"]) for r in rows)),
    }
