"""Calculateur financier DETERMINISTE : le LLM ne fait jamais d'arithmetique.

Le LLM extrait des valeurs ; ce module evalue des programmes plats de type FinQA
(`subtract(a, b), divide(#0, b)`) ou des formules nommees a liste blanche.
"""
from __future__ import annotations

import math
import re

SCALES = {"units": 1.0, "": 1.0, "thousands": 1e3, "millions": 1e6, "billions": 1e9,
          "percent": 1.0, "ratio": 1.0, "per_share": 1.0}


class CalcError(Exception):
    pass


# ----------------------------------------------------------------------------- nombres
def to_float(x) -> float:
    """'1,234.5' -> 1234.5 ; '(370)' -> -370 ; '$5,363' -> 5363 ; '12%' -> 12.0"""
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace("$", "").replace(",", "").replace("\u2212", "-").replace(" ", "")
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").rstrip("%")
    try:
        v = float(s)
    except ValueError as e:
        raise CalcError(f"Nombre invalide: {x!r}") from e
    return -v if neg else v


def to_base(value: float, scale: str) -> float:
    if scale not in SCALES:
        raise CalcError(f"Echelle inconnue: {scale!r}")
    return value * SCALES[scale]


def format_amount(base_value: float, scale: str = "millions", decimals: int = 2) -> str:
    v = base_value / SCALES.get(scale, 1.0)
    return f"{v:,.{decimals}f}"


# ----------------------------------------------------------------------------- operateurs
def _div(a, b):
    if b == 0:
        raise CalcError("Division par zero")
    return a / b


OPS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": _div,
    "exp": lambda a, b: a ** b,
    "greater": lambda a, b: "yes" if a > b else "no",
    "pct": lambda a, b: _div(a, b) * 100.0,                      # a / b en %
    "pct_change": lambda a, b: _div(a - b, abs(b)) * 100.0,       # (a-b)/|b| en %
    "avg": lambda a, b: (a + b) / 2.0,
}

_CALL = re.compile(r"\s*([a-z_]+)\s*\(([^()]*)\)\s*(?:,|$)")
_RESERVED = set(OPS)


def parse_program(program: str) -> list[tuple[str, list[str]]]:
    program = program.strip()
    steps, pos = [], 0
    while pos < len(program):
        m = _CALL.match(program, pos)
        if not m:
            raise CalcError(f"Syntaxe invalide pres de {program[pos:pos + 30]!r}")
        op, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
        if op not in OPS:
            raise CalcError(f"Operation non autorisee: {op}")
        if len(args) != 2 or not all(args):
            raise CalcError(f"{op} attend 2 arguments")
        steps.append((op, args))
        pos = m.end()
    if not steps:
        raise CalcError("Programme vide")
    return steps


def program_variables(program: str) -> list[str]:
    """Noms de variables (indicateurs) references par un programme."""
    names: list[str] = []
    for _, args in parse_program(program):
        for a in args:
            if a.startswith("#") or a.startswith("const_"):
                continue
            try:
                to_float(a)
                continue
            except CalcError:
                pass
            if a not in names:
                names.append(a)
    return names


def _operand(tok: str, variables: dict[str, float], results: list):
    if tok.startswith("#"):
        try:
            v = results[int(tok[1:])]
        except (ValueError, IndexError) as e:
            raise CalcError(f"Reference invalide {tok}") from e
    elif tok.startswith("const_"):
        body = tok[6:]
        neg = body.startswith("m")
        v = float(body[1:] if neg else body)
        v = -v if neg else v
    elif tok in variables:
        v = variables[tok]
    else:
        raw = tok.strip()
        pct = raw.endswith("%")
        v = to_float(raw)
        v = v / 100.0 if pct else v
    if isinstance(v, str):
        raise CalcError("Operande non numerique")
    return v


def run_program(program: str, variables: dict[str, float] | None = None) -> tuple[float | str, list]:
    """Execute un programme ; retourne (resultat_final, liste_des_resultats_intermediaires)."""
    variables = variables or {}
    results: list = []
    for op, args in parse_program(program):
        a, b = (_operand(t, variables, results) for t in args)
        results.append(OPS[op](a, b))
    out = results[-1]
    if isinstance(out, float) and (math.isnan(out) or math.isinf(out)):
        raise CalcError("Resultat non fini")
    return out, results


def evaluate(program: str, variables: dict[str, float] | None = None) -> float | str:
    return run_program(program, variables)[0]


# ----------------------------------------------------------------------------- formules nommees
FORMULAS: dict[str, tuple[str, str]] = {
    "net_margin": ("pct(net_income, revenue)", "%"),
    "gross_margin": ("pct(gross_profit, revenue)", "%"),
    "operating_margin": ("pct(operating_income, revenue)", "%"),
    "roe": ("pct(net_income, total_equity)", "%"),
    "roa": ("pct(net_income, total_assets)", "%"),
    "debt_to_equity": ("divide(total_debt, total_equity)", "x"),
    "liabilities_to_equity": ("divide(total_liabilities, total_equity)", "x"),
    "debt_ratio": ("divide(total_liabilities, total_assets)", "x"),
    "current_ratio": ("divide(current_assets, current_liabilities)", "x"),
    "quick_ratio": ("subtract(current_assets, inventory), divide(#0, current_liabilities)", "x"),
    "asset_turnover": ("divide(revenue, total_assets)", "x"),
    "inventory_turnover": ("divide(cogs, inventory)", "x"),
    "interest_coverage": ("divide(operating_income, interest_expense)", "x"),
    "free_cash_flow": ("subtract(operating_cash_flow, capex)", "USD"),
    "fcf_margin": ("subtract(operating_cash_flow, capex), pct(#0, revenue)", "%"),
}

# Implementations de reference INDEPENDANTES, utilisees par le Verifier pour recalculer.
REFERENCE_IMPL = {
    "net_margin": lambda v: v["net_income"] / v["revenue"] * 100,
    "gross_margin": lambda v: v["gross_profit"] / v["revenue"] * 100,
    "operating_margin": lambda v: v["operating_income"] / v["revenue"] * 100,
    "roe": lambda v: v["net_income"] / v["total_equity"] * 100,
    "roa": lambda v: v["net_income"] / v["total_assets"] * 100,
    "debt_to_equity": lambda v: v["total_debt"] / v["total_equity"],
    "current_ratio": lambda v: v["current_assets"] / v["current_liabilities"],
    "quick_ratio": lambda v: (v["current_assets"] - v["inventory"]) / v["current_liabilities"],
    "free_cash_flow": lambda v: v["operating_cash_flow"] - v["capex"],
    "yoy_growth": lambda v: (v["cur"] - v["prev"]) / abs(v["prev"]) * 100,
    "yoy_change": lambda v: v["cur"] - v["prev"],
    "sales_change": lambda v: v["cur"] - v["prev"],
    "period_growth": lambda v: (v["cur"] - v["prev"]) / abs(v["prev"]) * 100,
    "period_change": lambda v: v["cur"] - v["prev"],
}


_SCOPE_RE = re.compile(r"^(?P<base>.*?)\s*@\s*(?P<years>\d{4}(?:\s*[-,]\s*\d{4})*)\s*$", re.S)


def split_scope(spec: str) -> tuple[str, tuple[int, ...] | None]:
    """'gross_margin@2024' -> ('gross_margin', (2024,)) ; '@2022-2024' est une plage inclusive ; sans '@' -> (spec, None)."""
    m = _SCOPE_RE.match(spec.strip())
    if not m:
        return spec.strip(), None
    txt = m.group("years").replace(" ", "")
    if "-" in txt and "," not in txt:
        a, b = (int(x) for x in txt.split("-", 1))
        years = tuple(range(min(a, b), max(a, b) + 1))
    else:
        years = tuple(sorted({int(x) for x in re.split(r"[-,]", txt) if x}))
    return m.group("base").strip(), years


def resolve_computation(spec: str) -> tuple[str, str, str, dict]:
    """Retourne (nom, programme, unite, meta) pour une specification de calcul du plan.

    - 'net_margin'            : formule nommee
    - 'yoy_growth:revenue'    : croissance annuelle (%) d'un indicateur (variables cur / prev = N et N-1)
    - 'yoy_change:revenue'    : variation absolue annuelle (cur - prev), en unite de base
    - 'period_growth:revenue' : croissance (%) entre le premier et le dernier exercice du plan
    - 'period_change:revenue' : variation absolue entre le premier et le dernier exercice du plan
    - 'cagr:revenue'          : taux de croissance annuel compose (variables end / start / n)
    - 'subtract(a,b), ...'    : programme libre sur noms d'indicateurs
    Un suffixe '@2024', '@2023,2024' ou '@2022-2024' restreint le calcul a ces exercices (meta['years']).
    """
    base, years = split_scope(spec)
    name, prog, unit, meta = _resolve_base(base)
    if years:
        meta = {**meta, "years": years}
    return name, prog, unit, meta


def _resolve_base(spec: str) -> tuple[str, str, str, dict]:
    spec = spec.strip()
    if spec in FORMULAS:
        prog, unit = FORMULAS[spec]
        return spec, prog, unit, {}
    if spec.startswith("yoy_growth:"):
        return spec, "pct_change(cur, prev)", "%", {"kind": "yoy", "variant": "growth", "metric": spec.split(":", 1)[1].strip()}
    if spec.startswith("yoy_change:"):
        return spec, "subtract(cur, prev)", "", {"kind": "yoy", "variant": "change", "metric": spec.split(":", 1)[1].strip()}
    if spec.startswith("period_growth:"):
        return spec, "pct_change(cur, prev)", "%", {"kind": "period", "variant": "growth", "metric": spec.split(":", 1)[1].strip()}
    if spec.startswith("period_change:"):
        return spec, "subtract(cur, prev)", "", {"kind": "period", "variant": "change", "metric": spec.split(":", 1)[1].strip()}
    if spec.startswith("cagr:"):
        prog = "divide(end, start), divide(1, n), exp(#0, #1), subtract(#2, 1), multiply(#3, 100)"
        return spec, prog, "%", {"kind": "cagr", "metric": spec.split(":", 1)[1].strip()}
    parse_program(spec)  # leve CalcError si invalide / operation non autorisee
    return spec, spec, "", {"kind": "free"}
