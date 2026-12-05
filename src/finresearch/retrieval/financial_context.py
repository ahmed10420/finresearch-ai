"""Conservative table context and reported total-revenue evidence.

Read-only enrichment: does not change chunks, Qdrant or embeddings.
"""
from __future__ import annotations

import math
import re

_SCALE = re.compile(r"\bin\s+(thousands|millions|billions|units)\b", re.I)
_SPECIAL = re.compile(r"\b(?:pro[ -]?forma|non[ -]?gaap|adjusted|segment|quarter(?:ly)?|acquisition|acquired|geographic|constant currency|forecast|projected|product revenue|service revenue|cloud revenue)\b", re.I)
_PRO_FORMA = re.compile(r"\bpro[ -]?forma\b", re.I)
_LABELS = ("Total revenue", "Total revenues", "Total net sales", "Total net revenues", "Net sales", "Net revenue", "Net revenues", "Revenue", "Revenues")
_PRIMARY = re.compile(r"^(?:consolidated\s+)?(?:statements?\s+of\s+(?:operations|income|earnings)|income\s+statements?|statements?\s+of\s+income\s+and\s+comprehensive\s+income)$", re.I)


def preceding_text(corpus, chunk):
    """Only the immediately preceding text in the same document/page."""
    if corpus is None or chunk.kind != "table":
        return ""
    m = re.fullmatch(r"(.*::p\d+::c)(\d+)", chunk.chunk_id)
    if not m or int(m.group(2)) == 0:
        return ""
    prev = corpus.by_id.get(m.group(1) + str(int(m.group(2))-1))
    if prev is None or prev.doc_name != chunk.doc_name or prev.kind != "text":
        return ""
    return prev.text[-1800:]


def table_scale(corpus, chunk):
    # Only header declarations; never infer a unit from a magnitude.
    if chunk.kind != "table":
        return None
    header = "\n".join(chunk.text.splitlines()[:3])
    own = {m.lower() for m in _SCALE.findall(re.split(r"\bexcept\b", header, maxsplit=1, flags=re.I)[0])}
    if len(own) == 1:
        return next(iter(own))
    if own:
        return None
    prev = preceding_text(corpus, chunk)
    # A standalone unit line immediately before the table, not prose
    # mentioning amounts (e.g. a risk discussion).
    for line in reversed(prev.splitlines()[-5:]):
        if re.match(r"^\s*\(?\s*(?:amounts?\s+)?(?:expressed\s+)?in\s+", line, re.I):
            found = {m.lower() for m in _SCALE.findall(re.split(r"\bexcept\b", line, maxsplit=1, flags=re.I)[0])}
            if len(found) == 1:
                return next(iter(found))
    return None


def is_pro_forma(corpus, chunk):
    return chunk.kind == "table" and bool(_PRO_FORMA.search(
        preceding_text(corpus, chunk)[-900:] + "\n" + "\n".join(chunk.text.splitlines()[:3])
    ))


def ordinary_revenue(question, description=""):
    return not _SPECIAL.search(f"{question} {description}")


def primary_statement(corpus, chunk):
    if chunk.kind != "table" or is_pro_forma(corpus, chunk):
        return False
    # Repair common PDF/HTML split-letter headings only for classification.
    for line in preceding_text(corpus, chunk).splitlines()[-8:]:
        line = re.sub(r"\s+", " ", line.strip()).lower()
        line = line.replace("inc ome", "income").replace("state ments", "statements")
        if _PRIMARY.fullmatch(line):
            return True
    return False


def _annual_value(text, year, label):
    """Read a recognized annual row; reject ambiguous headers/cells."""
    lines = [line for line in text.splitlines() if line.startswith("|")]
    for i, header in enumerate(lines[:5]):
        years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", header)]
        if len(years) < 2 or len(years) != len(set(years)) or year not in years:
            continue
        for row in lines[i+1:]:
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            if not cells or cells[0].lower() != label.lower():
                continue
            values = []
            for cell in cells[1:]:
                cell = cell.strip().replace("$", "").strip()
                if not cell:
                    continue
                compact = re.sub(r"\s+", "", cell)
                if re.fullmatch(r"[+-]?\d[\d,]*(?:\.\d+)?", compact):
                    values.append(float(compact.replace(",", "")))
                elif re.fullmatch(r"\(\d[\d,]*(?:\.\d+)?\)", compact):
                    values.append(-float(compact[1:-1].replace(",", "")))
                else:
                    return None
            if len(values) == len(years):
                return values[years.index(year)]
    return None


def reported_revenue(corpus, entity, year, scope=None):
    """Return (chunk, value, scale, label) only for unambiguous primary tables.

    Search existing chunks, not numerical constants. Prefer the requested
    filing year; use comparative columns only if the requested filing has
    no unambiguous candidate. Conflicting candidates cause abstention.
    """
    if corpus is None or not year:
        return None
    scope = scope or {}
    company = corpus.resolve_company(entity)
    if not company:
        return None
    if scope.get("company") and corpus.resolve_company(str(scope["company"])) != company:
        return None
    candidates = []
    for c in corpus.chunks:
        if c.company != company or c.kind != "table":
            continue
        if scope.get("doc_name") and c.doc_name != scope["doc_name"]:
            continue
        if c.fiscal_year is None or not year <= c.fiscal_year <= year + 2:
            continue
        if not primary_statement(corpus, c):
            continue
        scale = table_scale(corpus, c)
        if scale is None:
            continue
        for label in _LABELS:
            value = _annual_value(c.text, year, label)
            if value is not None and math.isfinite(value):
                candidates.append((c, value, scale, label))
                break
    if not candidates:
        return None
    closest = min(c[0].fiscal_year for c in candidates)
    candidates = [c for c in candidates if c[0].fiscal_year == closest]
    factor = {"units": 1, "thousands": 1000, "millions": 1e6, "billions": 1e9}
    first = candidates[0]
    if any(not math.isclose(c[1]*factor[c[2]], first[1]*factor[first[2]], rel_tol=1e-9)
           for c in candidates):
        return None
    return first
