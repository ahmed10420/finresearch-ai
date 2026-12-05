"""Metadonnees documentaires. Distingue exercice fiscal et date de publication."""
from __future__ import annotations

import re

_PAT = re.compile(r"^(?P<company>.+?)_(?P<period>\d{4})(?P<q>Q\d)?_(?P<type>[0-9A-Za-z\-]+?)(?:_dated.*)?$")


def parse_doc_name(doc_name: str) -> dict:
    """'3M_2018_10K' -> {'company': '3M', 'fiscal_year': 2018, 'doc_type': '10K'}"""
    m = _PAT.match(doc_name)
    if not m:
        return {"company": doc_name, "fiscal_year": None, "doc_type": "10K"}
    return {"company": m["company"], "fiscal_year": int(m["period"]), "doc_type": m["type"].upper()}


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())
