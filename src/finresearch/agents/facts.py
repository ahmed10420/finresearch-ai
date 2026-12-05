"""Faits verifies, types et lies a leurs sources ; rendu deterministe generique.

Un `NumericFact` represente UNE valeur verifiee (extraite ou calculee) avec entreprise, exercice, indicateur,
signe, unite et sources. Il sert (1) a valider les nombres ecrits par le LLM, (2) a produire un texte
deterministe lorsque la narration LLM est absente ou rejetee. Rien n'est specifique a une entreprise.
"""
from __future__ import annotations

import re

from ..schemas import CalcResult, ExtractedValue
from ..tools.metrics import METRICS, is_amount
from ..tools.numeric_policy import NumericFact

SALES_CHANGE_METRIC = {"products": "product_sales", "services": "service_sales", "total": "revenue"}
GENERIC_WORDS = {"sales", "total", "net", "of", "and", "growth", "change", "yoy", "income", "value", "answer"}
PRETTY = {"revenue": "total net sales", "product_sales": "product sales", "service_sales": "service sales"}
_FRENCH_WORDS = re.compile(r"\b(?:le|la|les|des|du|quel(?:le)?s?|pourquoi|comment|entre|est|sont|ont|ventes|chiffre|entreprise|"
                           r"hausse|baisse|explique[rz]?|donne[rz]?|combien|selon)\b", re.I)


def is_french(question: str) -> bool:
    return bool(re.search(r"[éèêàùçôî]", question)) or len(_FRENCH_WORDS.findall(question)) >= 2


def pretty_metric(metric: str) -> str:
    if metric in PRETTY:
        return PRETTY[metric]
    return metric.replace("_", " ")


def labels_for(metric: str) -> set[str]:
    """Expressions qui designent un indicateur dans un texte (pour lier un chiffre a sa metrique)."""
    out = {metric.replace("_", " ")}
    for syn in METRICS.get(metric, {}).get("syn", []):
        out.add(syn.lower())
    for tok in re.split(r"_", metric):
        if len(tok) > 3 and tok not in GENERIC_WORDS:
            out |= {tok, tok + "s"}
    if metric.endswith("_margin"):
        b = metric[: -len("_margin")].replace("_", " ")
        out |= {f"{b} margin", f"{b} profit margin", f"{b} income margin"}
    if metric in {"revenue"}:
        out |= {"net sales", "total net sales", "revenues", "total revenue", "sales"}
    if metric == "product_sales":
        out |= {"product", "products", "produits", "produit"}
    if metric == "service_sales":
        out |= {"service", "services"}
    return {x for x in out if x}


def _metric_and_kind(c: CalcResult) -> tuple[str, str]:
    base, _, arg = c.name.partition(":")
    if base in {"yoy_change", "period_change"}:
        return arg, "change"
    if base in {"yoy_growth", "period_growth"}:
        return arg, "growth"
    if base == "cagr":
        return arg, "cagr"
    if base == "sales_change":
        return SALES_CHANGE_METRIC.get(arg, arg), "change"
    return c.name, "ratio"


def fmt_number(x: float, decimals: int = 2) -> str:
    s = f"{x:,.{decimals}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def display_of(value: float, unit: str, *, signed: bool = True) -> str:
    v = value if signed else abs(value)
    if unit == "USD":
        return f"{fmt_number(v / 1e6)} M USD"
    if unit in {"%", "pp"}:
        return f"{fmt_number(v)}{'%' if unit == '%' else ' pp'}"
    if unit == "x":
        return f"{fmt_number(v)}x"
    if unit == "USD/share":
        return f"{fmt_number(v)} USD/share"
    return fmt_number(v, 4)


def build_facts(values: dict[str, ExtractedValue], calcs: list[CalcResult], sid_of: dict[str, str]) -> list[NumericFact]:
    from .common import base_value
    from ..tools.financial_calc import to_base

    facts: list[NumericFact] = []
    for v in values.values():
        amount = is_amount(v.metric) and v.scale in {"units", "thousands", "millions", "billions"}
        unit = "USD" if amount else {"percent": "%", "ratio": "x", "per_share": "USD/share"}.get(v.scale, "")
        val = base_value(v) if amount else v.value
        scales = tuple(dict.fromkeys([to_base(1.0, v.scale), 1e6])) if amount else (1.0,)
        sids = frozenset({sid_of[v.chunk_id]}) if v.chunk_id in sid_of else frozenset()
        facts.append(NumericFact(f"V{len(facts) + 1}", v.entity, v.fiscal_year, v.metric, v.metric, "level", val, unit,
                                 scales, sids, None, display_of(val, unit)))
    for c in calcs:
        if c.status != "ok" or c.value is None:
            continue
        metric, kind = _metric_and_kind(c)
        sids = frozenset(sid_of[cid] for cid in c.input_sources.values() if cid in sid_of)
        facts.append(NumericFact(f"C{len(facts) + 1}", c.entity, c.fiscal_year or None, metric, c.name, kind, c.value,
                                 c.unit, (1e6,), sids, c.period_start, display_of(c.value, c.unit)))
    return facts


# ----------------------------------------------------------------------------------------- rendu
def dedupe_for_render(facts: list[NumericFact]) -> list[NumericFact]:
    """Deux calculs de meme valeur pour meme entite/exercice (ex. variation totale calculee de deux manieres) :
    on n'en rend qu'un, en preferant celui issu du tableau reconcilie (sales_change)."""
    seen: dict[tuple, NumericFact] = {}
    out: list[NumericFact] = []
    for f in sorted(facts, key=lambda f: not f.name.startswith("sales_change")):
        key = (f.entity.lower(), f.year, f.kind, round(f.value, 4)) if f.kind == "change" else None
        if key and key in seen:
            continue
        if key:
            seen[key] = f
        out.append(f)
    order = {id(f): i for i, f in enumerate(facts)}
    return sorted(out, key=lambda f: order[id(f)])


def _cites(f: NumericFact) -> str:
    return "".join(f"[{s}]" for s in sorted(f.sids, key=lambda s: int(s[1:]))) if f.sids else ""


def _loc(txt: str, french: bool) -> str:
    return txt.replace(",", "\u202f").replace(".", ",").replace("\u202f", " ") if french else txt


def render_fact(f: NumericFact, french: bool) -> str:
    """Une phrase deterministe pour un fait : le signe est porte par un mot de direction, l'amplitude vient du calcul."""
    ent, label = f.entity, pretty_metric(f.metric)
    mag = _loc(display_of(f.value, f.unit, signed=False), french)
    signed = _loc(display_of(f.value, f.unit), french)
    cite = _cites(f)
    a, b = f.period_start, f.year
    span = (f"de FY{a} à FY{b}" if french else f"from FY{a} to FY{b}") if a and b else (f"en FY{b}" if french and b else f"in FY{b}" if b else "")
    up = f.value > 0
    if f.kind == "change":
        if f.value == 0:
            txt = f"{ent} : {label} stables {span}" if french else f"{ent}: {label} unchanged {span}"
        elif french:
            txt = f"{ent} : {label} {'en hausse' if up else 'en baisse'} de {mag} {span}"
        else:
            txt = f"{ent}: {label} {'increased' if up else 'decreased'} by {mag} {span}"
    elif f.kind == "growth":
        if french:
            txt = f"{ent} : {label} {'en hausse' if up else 'en baisse'} de {mag} {span}"
        else:
            txt = f"{ent}: {label} {'grew' if up else 'declined'} by {mag} {span}"
    elif f.kind == "cagr":
        txt = (f"{ent} : TCAC de {label} {span} : {signed}" if french
               else f"{ent}: {label} compound annual growth rate (CAGR) {span}: {signed}")
    elif f.kind == "ratio":
        txt = f"{ent} : {label} {span} : {signed}" if french else f"{ent}: {label} {span}: {signed}"
    else:  # level
        txt = f"{ent} : {label} {span} : {signed}" if french else f"{ent}: {label} {span}: {signed}"
    return re.sub(r"\s+", " ", txt).strip() + (f" {cite}" if cite else "") + "."


def render_facts(facts: list[NumericFact], french: bool) -> str:
    """Texte deterministe pour une liste de faits, avec reconciliation produits/services lorsqu'elle est verifiable."""
    facts = dedupe_for_render(facts)
    lines = [render_fact(f, french) for f in facts]
    by_group: dict[tuple, dict[str, NumericFact]] = {}
    for f in facts:
        if f.kind == "change":
            by_group.setdefault((f.entity, f.year, f.period_start), {})[f.metric] = f
    for (ent, year, _), g in by_group.items():
        t, p, s = g.get("revenue"), g.get("product_sales"), g.get("service_sales")
        if not (t and p and s) or t.value <= 0 or abs(p.value + s.value - t.value) > 1e-6 * max(1.0, abs(t.value)):
            continue
        cites = "".join(f"[{x}]" for x in sorted(t.sids | p.sids | s.sids, key=lambda x: int(x[1:])))
        if p.value < 0 < s.value:
            lines.append((f"{ent} : la croissance des services a plus que compensé le recul des produits {cites}." if french
                          else f"{ent}: the increase in service sales more than offset the decline in product sales {cites}."))
        elif s.value < 0 < p.value:
            lines.append((f"{ent} : la croissance des produits a plus que compensé le recul des services {cites}." if french
                          else f"{ent}: the increase in product sales more than offset the decline in service sales {cites}."))
    return "\n".join(lines)
