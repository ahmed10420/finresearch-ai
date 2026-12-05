"""Decoupage page par page : tableaux conserves entiers (en-tete repete), texte en blocs avec chevauchement."""
from __future__ import annotations

import re

from ..schemas import Chunk

SECTION_PATTERNS = {
    "income statement": r"consolidated\s+statements?\s+of\s+(income|operations|earnings)",
    "balance sheet": r"consolidated\s+balance\s+sheets?|statements?\s+of\s+financial\s+position",
    "cash flow statement": r"consolidated\s+statements?\s+of\s+cash\s+flows?",
    "equity statement": r"statements?\s+of\s+(shareholders|stockholders)['’]?\s+equity",
    "md&a": r"management['’]s\s+discussion\s+and\s+analysis",
    "risk factors": r"risk\s+factors",
    "notes": r"notes\s+to\s+(the\s+)?consolidated\s+financial\s+statements",
}


def detect_section(text: str) -> str:
    low = text.lower()
    for name, pat in SECTION_PATTERNS.items():
        if re.search(pat, low):
            return name
    return ""


def _is_table_line(line: str) -> bool:
    return line.strip().startswith("|") and line.count("|") >= 2


def split_blocks(markdown: str) -> list[tuple[str, str]]:
    """Retourne [('table'|'text', contenu)] en separant les tableaux Markdown du texte."""
    blocks: list[tuple[str, str]] = []
    cur: list[str] = []
    cur_kind = "text"

    def flush():
        nonlocal cur
        txt = "\n".join(cur).strip()
        if txt:
            blocks.append((cur_kind, txt))
        cur = []

    for line in markdown.splitlines():
        kind = "table" if _is_table_line(line) else "text"
        if kind != cur_kind:
            flush()
            cur_kind = kind
        cur.append(line)
    flush()
    return blocks


def _split_table(table: str, max_chars: int) -> list[str]:
    lines = table.splitlines()
    if len(table) <= max_chars or len(lines) < 4:
        return [table]
    header, rows = lines[:2], lines[2:]
    parts, cur, size = [], [], sum(len(h) for h in header)
    for r in rows:
        if size + len(r) > max_chars and cur:
            parts.append("\n".join(header + cur))
            cur, size = [], sum(len(h) for h in header)
        cur.append(r)
        size += len(r) + 1
    if cur:
        parts.append("\n".join(header + cur))
    return parts


def _split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):  # coupe a une fin de ligne si possible
            nl = text.rfind("\n", start + max_chars // 2, end)
            end = nl if nl > 0 else end
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [o for o in out if o]


def chunk_page(meta: dict, page_idx: int, markdown: str, max_chars: int = 1200, overlap: int = 150) -> list[Chunk]:
    section = detect_section(markdown)
    chunks: list[Chunk] = []
    n = 0
    for kind, content in split_blocks(markdown):
        pieces = _split_table(content, 3000) if kind == "table" else _split_text(content, max_chars, overlap)
        for piece in pieces:
            if len(piece) < 20:
                continue
            chunks.append(Chunk(
                chunk_id=f"{meta['doc_name']}::p{page_idx}::c{n}",
                doc_name=meta["doc_name"], company=meta["company"], fiscal_year=meta.get("fiscal_year"),
                doc_type=meta.get("doc_type", "10K"), page=page_idx, kind=kind, section=section,
                text=piece, url=meta.get("url", ""),
            ))
            n += 1
    return chunks


def chunk_document(meta: dict, pages: list[dict], **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for p in pages:
        out.extend(chunk_page(meta, p["page"], p["markdown"], **kw))
    return out
