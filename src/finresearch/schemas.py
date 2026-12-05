"""Modeles de donnees partages entre ingestion, agents, evaluation et API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    doc_name: str
    company: str
    fiscal_year: Optional[int] = None
    doc_type: str = "10K"
    page: int                      # index de page a partir de 0 (convention FinanceBench)
    kind: Literal["text", "table"] = "text"
    section: str = ""
    text: str
    url: str = ""

    @property
    def display_page(self) -> int:
        return self.page + 1

    def contextual(self) -> str:
        """Texte enrichi du contexte (entreprise, exercice, page) pour embeddings / BM25 / reranker."""
        return f"[{self.company} | FY{self.fiscal_year} {self.doc_type} | p.{self.page + 1} | {self.section}]\n{self.text}"


class Plan(BaseModel):
    entities: list[str] = Field(default_factory=list)
    fiscal_years: list[int] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    metric_descriptions: dict[str, str] = Field(default_factory=dict)
    computations: list[str] = Field(default_factory=list)
    qualitative_queries: list[str] = Field(default_factory=list)
    qualitative_years: list[int] = Field(default_factory=list)
    answer_unit: str = ""
    question_type: str = "extraction"   # extraction | calculation | comparison | qualitative


class ExtractedValue(BaseModel):
    entity: str
    fiscal_year: int                 # exercice demande
    metric: str
    value: float                     # tel qu'imprime dans le rapport
    scale: str = "units"             # units | thousands | millions | billions | percent | ratio
    period: Optional[int] = None     # exercice de la colonne lue, d'apres l'extracteur
    chunk_id: str = ""
    doc_name: str = ""
    page: Optional[int] = None
    quote: str = ""


class CalcResult(BaseModel):
    name: str
    entity: str
    fiscal_year: int
    period_start: Optional[int] = None   # exercice de depart pour une variation/CAGR (fiscal_year = exercice d'arrivee)
    program: str = ""
    inputs: dict[str, float] = Field(default_factory=dict)       # valeurs en unites de base
    input_sources: dict[str, str] = Field(default_factory=dict)  # metrique -> chunk_id
    value: Optional[float] = None
    unit: str = ""
    status: Literal["ok", "missing", "error"] = "ok"
    note: str = ""


class Issue(BaseModel):
    severity: Literal["error", "warning"] = "error"
    code: str
    message: str
    entity: str = ""
    fiscal_year: Optional[int] = None
    metric: str = ""

    @property
    def target(self) -> tuple[str, int | None, str]:
        return (self.entity, self.fiscal_year, self.metric)


class Source(BaseModel):
    sid: str
    chunk_id: str
    company: str
    doc_name: str
    fiscal_year: Optional[int]
    page: int            # numero de page 1-indexe (affichage)
    quote: str = ""
    url: str = ""


class Table(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[str]]


class Report(BaseModel):
    question: str
    answer: str = ""
    analysis: str = ""
    limitations: list[str] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    plan: Optional[Plan] = None
    usage: dict = Field(default_factory=dict)
