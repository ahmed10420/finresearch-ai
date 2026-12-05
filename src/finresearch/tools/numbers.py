"""Utilitaires numeriques partages : extraction de nombres, ancrage d'un nombre dans un texte."""
from __future__ import annotations

import re

NUM_RE = re.compile(r"(?<![\w.])\(?-?\$?\d[\d,]*(?:\.\d+)?\)?%?")
_CITE_RE = re.compile(r"\[(?:S\d+|calc)\]")


def extract_numbers(text: str, *, skip_years: bool = True, skip_small_ints: bool = False) -> list[float]:
    """Nombres d'un texte (hors marqueurs de citation [S1]). Ignore annees (1900-2100) et entiers <= 12 si demande."""
    text = _CITE_RE.sub(" ", text)
    out: list[float] = []
    for m in NUM_RE.finditer(text):
        tok = m.group(0)
        neg = tok.startswith("(") and tok.endswith(")")
        clean = tok.strip("()").replace("$", "").replace(",", "").rstrip("%")
        try:
            v = float(clean)
        except ValueError:
            continue
        is_plain_int = "." not in clean and "," not in tok and "%" not in tok and "$" not in tok
        if skip_years and is_plain_int and 1900 <= abs(v) <= 2100:
            continue
        if skip_small_ints and is_plain_int and abs(v) <= 12:
            continue
        out.append(-v if neg else v)
    return out


def _candidates(value: float) -> set[str]:
    v = abs(value)
    cands: set[str] = set()
    for d in range(0, 5):
        s = f"{v:,.{d}f}"
        if abs(float(s.replace(",", "")) - v) <= 1e-9 * max(1.0, v):  # representation exacte uniquement
            cands.add(s)
            cands.add(s.replace(",", ""))
    return cands


def number_in_text(value: float, text: str) -> bool:
    """Le nombre `value` apparait-il tel quel dans `text` (formats 1,234.5 / 1234.5 / (1,234.5)) ?"""
    for cand in _candidates(value):
        if re.search(r"(?<![\d,.])" + re.escape(cand) + r"(?!\.?\d|,\d)", text):
            return True
    return False


def scale_variants(x: float) -> list[float]:
    return [x, x / 1e3, x / 1e6, x / 1e9, x * 1e3, x * 1e6]


def numbers_close(a: float, b: float, rel: float = 0.006, abs_tol: float = 0.051) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def financial_table_value(text: str, year: int, row_label: str) -> float | None:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        years = [int(y) for y in re.findall(r"\b20\d{2}\b", line)]
        if year not in years or len(years) < 2:
            continue
        for row in lines[i + 1:]:
            if not row.startswith("|"):
                break
            cells = [c.strip() for c in row.strip("|").split("|")]
            if not cells or cells[0].lower() != row_label.lower():
                continue
            numbers = [
                float(n.replace(",", ""))
                for n in re.findall(
                    r"(?<![\w.])\d[\d,]*(?:\.\d+)?",
                    "|".join(cells[1:]),
                )
            ]
            if len(numbers) != len(years):
                return None
            return dict(zip(years, numbers)).get(year)
    return None
