"""API FastAPI : ingestion, listing, analyse, export PDF.

Lancer : uvicorn finresearch.api.main:app --reload
"""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from .. import __version__
from ..config import settings
from ..pipelines import CONFIGS
from ..reporting.pdf import report_to_pdf
from ..schemas import Report

app = FastAPI(title="FinResearch AI", version=__version__,
              description="Assistant multi-agents d'analyse de rapports annuels (10-K). Pas de conseil en investissement.")
_REPORTS: dict[str, Report] = {}


class AskRequest(BaseModel):
    question: str
    config: str = "E"
    doc_name: str | None = None
    company: str | None = None
    retriever_mode: Literal["legacy", "r2b"] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "llm_model": settings.llm_model, "embed_model": settings.embed_model}


@app.get("/documents")
def documents():
    from ..services import get_corpus

    return list(get_corpus().docs().values())


@app.post("/ingest")
async def ingest(file: UploadFile = File(...), company: str | None = Form(None), fiscal_year: int | None = Form(None),
                 doc_type: str | None = Form(None), url: str = Form("")):
    from ..services import ingest_pdf

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Un fichier PDF est attendu")
    dest = settings.raw_pdfs / Path(file.filename).name
    dest.write_bytes(await file.read())
    n = ingest_pdf(dest, company=company, fiscal_year=fiscal_year, doc_type=doc_type, url=url)
    return {"doc_name": dest.stem, "new_chunks": n}


@app.post("/analyze")
def analyze_endpoint(req: AskRequest):
    from ..services import analyze

    if req.config not in CONFIGS:
        raise HTTPException(400, f"config doit etre dans {CONFIGS}")
    scope = {k: v for k, v in {"doc_name": req.doc_name, "company": req.company}.items() if v}
    res, usage = analyze(req.question, scope, req.config, retriever_mode=req.retriever_mode)
    rid = uuid.uuid4().hex[:12]
    if res.get("report"):
        _REPORTS[rid] = res["report"]
    return {"report_id": rid if res.get("report") else None, "answer": res["answer"], "usage": usage, "trace": res["trace"],
            "report": res["report"].model_dump() if res.get("report") else None,
            "sources": {k: {x: v[x] for x in ("company", "doc_name", "page", "text")} for k, v in res["sources"].items()}}


@app.get("/reports/{report_id}.pdf")
def report_pdf(report_id: str):
    rep = _REPORTS.get(report_id)
    if rep is None:
        raise HTTPException(404, "Rapport introuvable (config E uniquement)")
    return Response(report_to_pdf(rep), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="finresearch_{report_id}.pdf"'})
