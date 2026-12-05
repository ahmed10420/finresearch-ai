"""Normalisation DETERMINISTE du plan produit par le LLM.

Le LLM comprend la question ; ce module garantit que les calculs, exercices et metriques du plan sont
coherents avec ce que la question demande, quelle que soit la classification retenue par le LLM
(qualitative / numerique / mixte). Aucune valeur ni entreprise n'est codee en dur.

Regles (toutes testees) :
  1. Exercices : on retire les exercices du plan absents de la question ; on ajoute ceux de la question
     lorsqu'une comparaison entre exercices est demandee.
  2. Intention de variation (difference / pourcentage / contribution) -> calculs `yoy_change` / `yoy_growth`
     (ou `period_*` si les deux exercices ne sont pas consecutifs), uniquement pour les indicateurs « sujets »
     (ni entrees d'un autre calcul, ni deja couverts). Rien n'est ajoute sans formulation explicite.
  3. Les ratios ponctuels (marges, ROE...) sont limites aux exercices que la question leur associe.
  4. Un plan sans indicateur est promu en plan numerique si la question demande explicitement un chiffre.
  5. `question_type` est recalcule a partir du contenu du plan (plus de dependance a une etiquette instable).
"""
from __future__ import annotations

import re

from ..schemas import Plan
from ..tools.financial_calc import split_scope
from ..tools.metrics import METRICS
from .calc_plan import expand_jobs

MAX_COMPUTATIONS = 8

_Y = r"(?:FY\s*|fiscal\s+(?:year\s+)?|exercice\s+|ann[ée]e\s+)?'?(\d{4})"
_RANGE_PATTERNS = [
    re.compile(rf"\b(?:from|de|du)\s+{_Y}\s+(?:to|through|until|till|[àa]u?|jusqu['’]?(?:en|[àa]))\s+{_Y}", re.I),
    re.compile(rf"\b(?:between|entre)\s+{_Y}\s+(?:and|et)\s+{_Y}", re.I),
    re.compile(rf"(?<!\d){_Y}\s*[-–—]\s*{_Y}(?!\d)", re.I),
    re.compile(rf"(?<!\d){_Y}\s+(?:vs\.?|versus|compared\s+(?:to|with)|contre)\s+{_Y}", re.I),
]
_YEAR = re.compile(r"(?<![\d$.,])((?:19[89]\d|20\d{2}))(?![\d%])")

# Intentions (EN + FR). « growth drivers » est une demande qualitative, pas un calcul.
_NOT_GROWTH_CALC = re.compile(r"growth\s+(?:drivers?|factors?|strateg\w+|initiatives?|opportunit\w+|engines?|prospects?)|"
                              r"(?:drivers?|factors?|reasons?|causes?)\s+(?:of|for|behind)\s+(?:the\s+)?(?:[\w'’]+\s+){0,3}growth|"
                              r"facteurs?\s+de\s+croissance|moteurs?\s+de\s+croissance", re.I)
_PCT = re.compile(r"\bcagr\b|growth\s+rate|percent(?:age)?\s+(?:change|growth|increase|decrease|variation)|%\s*(?:change|growth)|"
                  r"\bgrew\b|\bgrowth\b|taux\s+de\s+croissance|croissance|variation\s+en\s+%|en\s+pourcentage", re.I)
_AMT = re.compile(r"\b(?:increase[sd]?|decrease[sd]?|decline[sd]?|declining|change[sd]?|difference|variation|evolution|"
                  r"rose|risen|fell|fallen|dropp?ed|grew\s+by|augment\w*|diminu\w*|hausse|baisse|[ée]volu\w+|[ée]cart)\b", re.I)
_CONTRIB = re.compile(r"\bcontribut\w*|\bbreakdown\b|\battributable\b|\bcomposition\b|\bcontribution\b|r[ée]partition|\bpart\s+de", re.I)
_EXPLICIT_NUMBER_ASK = re.compile(r"\bby\s+how\s+much\b|\bhow\s+much\s+(?:did|has|have|was|were)\b|"
                                  r"\bwhat\s+(?:was|were|is|are)\s+the\s+(?:\w+\s+){0,3}(?:change|difference|increase|decrease|growth)\b|"
                                  r"\bde\s+combien\b|\bquel(?:le)?\s+(?:est|a\s+[ée]t[ée])\s+la\s+(?:variation|hausse|baisse)\b", re.I)

_RATIO_LABELS = {
    "gross_margin": r"gross\s+(?:profit\s+)?margins?|marges?\s+brutes?",
    "net_margin": r"net\s+(?:profit\s+|income\s+)?margins?|marges?\s+nettes?",
    "operating_margin": r"operating\s+(?:profit\s+|income\s+)?margins?|marges?\s+op[ée]rationnelles?",
    "roe": r"return\s+on\s+equity|\broe\b",
    "roa": r"return\s+on\s+assets|\broa\b",
    "debt_to_equity": r"debt[\s-]to[\s-]equity",
    "current_ratio": r"current\s+ratio",
    "quick_ratio": r"quick\s+ratio",
    "asset_turnover": r"asset\s+turnover",
    "inventory_turnover": r"inventory\s+turnover",
    "interest_coverage": r"interest\s+coverage",
    "free_cash_flow": r"free\s+cash\s+flows?",
    "fcf_margin": r"fcf\s+margin|free\s+cash\s+flow\s+margin",
    "liabilities_to_equity": r"liabilities[\s-]to[\s-]equity",
    "debt_ratio": r"debt\s+ratio",
}
_SENT_END = re.compile(r"[.;?!](?=\s|$)")


# ----------------------------------------------------------------------------- extraction d'indices
def question_years(question: str) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
    """(annees explicites, plages [(y0, y1)], spans de caracteres occupes par les plages)."""
    ranges: list[tuple[int, int]] = []
    spans: list[tuple[int, int]] = []
    for pat in _RANGE_PATTERNS:
        for m in pat.finditer(question):
            if any(m.start() < e and s < m.end() for s, e in spans):
                continue
            a, b = int(m.group(1)), int(m.group(2))
            ranges.append((min(a, b), max(a, b)))
            spans.append((m.start(), m.end()))
    years = sorted({int(m.group(1)) for m in _YEAR.finditer(question)})
    return years, ranges, spans


def _standalone_years(question: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(annee, position) des annees hors plages « de X a Y »."""
    return [(int(m.group(1)), m.start()) for m in _YEAR.finditer(question)
            if not any(s <= m.start() < e for s, e in spans)]


def intents(question: str) -> dict[str, bool]:
    q = _NOT_GROWTH_CALC.sub(" ", question)
    return {"pct": bool(_PCT.search(q)), "amt": bool(_AMT.search(q)), "contrib": bool(_CONTRIB.search(q)),
            "ask": bool(_EXPLICIT_NUMBER_ASK.search(q))}


def _ratio_scope(question: str, name: str, spans: list[tuple[int, int]]) -> list[int] | None:
    """Exercices que la question associe a un ratio ponctuel : premiere annee hors plage apres son libelle."""
    label = _RATIO_LABELS.get(name)
    if not label:
        return None
    m = re.search(label, question, re.I)
    if not m:
        return None
    standalone = _standalone_years(question, spans)
    sent_end = next((e.start() for e in _SENT_END.finditer(question, m.end())), len(question))
    other = [re.search(lbl, question[m.end():], re.I) for n, lbl in _RATIO_LABELS.items() if n != name]
    next_kw = min([m.end() + o.start() for o in other if o] + [sent_end])
    own = sorted({y for y, pos in standalone if m.end() <= pos < next_kw})
    if own:
        return own
    # « gross margin and net margin in FY2024 » : l'annee suit le dernier libelle d'une coordination
    ext = sorted({y for y, pos in standalone if m.end() <= pos < sent_end})
    return ext or None


# ----------------------------------------------------------------------------- normalisation
def _infer_metrics(question: str) -> list[str]:
    q = question.lower()
    found = []
    for name, info in METRICS.items():
        for syn in info["syn"]:
            if "margin" in syn.lower():
                continue  # « gross margin » designe un ratio, pas la ligne gross_profit
            if re.search(rf"\b{re.escape(syn.lower())}\b", q):
                found.append(name)
                break
    return found[:3]


def normalize_plan(plan: Plan, question: str) -> tuple[Plan, list[str]]:
    """Retourne (plan normalise, notes). N'invente aucune valeur ; ne retire jamais un calcul demande par le LLM."""
    notes: list[str] = []
    plan = plan.model_copy(deep=True)
    years_q, ranges, spans = question_years(question)
    it = intents(question)
    comparing = bool(ranges) or len(years_q) >= 2
    numeric_ask = it["contrib"] or it["ask"]
    numeric_plan = bool(plan.metrics or plan.computations or numeric_ask)

    # --- 1. exercices -------------------------------------------------------------------------------
    if years_q:
        kept = [y for y in plan.fiscal_years if y in years_q]
        new_years = sorted(set(kept) | (set(years_q) if comparing and numeric_plan and (it["pct"] or it["amt"] or it["contrib"] or plan.computations) else set()))
        # An explicit year in the question overrides unrelated extra years
        # suggested by the LLM. Do not silently restore those extra years.
        if not new_years:
            new_years = list(years_q)
        if new_years != sorted(plan.fiscal_years):
            notes.append(f"fiscal_years {plan.fiscal_years} -> {new_years}")
            plan.fiscal_years = new_years[:6]

    # --- 2. indicateurs et calculs de variation -----------------------------------------------------
    placeholder = plan.metrics == ["answer_value"]
    if len(plan.fiscal_years) >= 2 and not placeholder and (it["pct"] or it["amt"] or it["contrib"] or it["ask"]):
        if not plan.metrics and numeric_ask:
            inferred = _infer_metrics(question)
            if inferred:
                plan.metrics = inferred
                notes.append(f"metrics inferees de la question: {inferred}")
        jobs, _ = expand_jobs(plan)
        inputs = {m for j in jobs for _, m, _ in j.inputs}
        covered = {m for j in jobs if j.kind in {"yoy", "period", "cagr"} for _, m, _ in j.inputs}
        subjects = [m for m in plan.metrics if m not in inputs and m not in covered]
        ys = sorted(plan.fiscal_years)
        consecutive = len(ys) == 2 and ys[1] - ys[0] == 1
        want_pct = it["pct"] and not it["contrib"] or (it["pct"] and it["amt"])
        want_amt = it["amt"] or it["contrib"] or it["ask"]
        if not (want_pct or want_amt):
            want_amt = True
        fam = "yoy" if (consecutive or len(ys) > 2) else "period"
        added = []
        for m in subjects:
            if want_amt:
                added.append(f"{fam}_change:{m}")
            if want_pct:
                added.append(f"{fam}_growth:{m}")
        existing = set(plan.computations)
        plan.computations += [c for c in added if c not in existing]
        if added:
            notes.append(f"calculs de variation ajoutes: {added}")

    # --- 3. portee des ratios ponctuels ---------------------------------------------------------------
    if len(plan.fiscal_years) >= 2:
        out = []
        for spec in plan.computations[:MAX_COMPUTATIONS]:
            base, scoped = split_scope(spec)
            if scoped is not None or ":" in base or "(" in base:
                out.append(spec)
                continue
            years = _ratio_scope(question, base, spans)
            if years is None and (ranges or it["pct"] or it["amt"]):
                years = [max(plan.fiscal_years)]          # ratio sans annee propre a cote d'une comparaison
                notes.append(f"{base}: aucune annee propre dans la question -> dernier exercice {years[0]}")
            if years and set(years) != set(plan.fiscal_years):
                for y in years:
                    if y not in plan.fiscal_years:
                        plan.fiscal_years = sorted(plan.fiscal_years + [y])
                out.append(f"{base}@{','.join(map(str, years))}")
                notes.append(f"{base} limite a {years}")
            else:
                out.append(spec)
        plan.computations = list(dict.fromkeys(out))[:MAX_COMPUTATIONS]

    # --- 4. preuve de contribution : sujet qualitatif de repli ---------------------------------------
    if it["contrib"] and plan.computations and not plan.qualitative_queries:
        plan.qualitative_queries = ["revenue breakdown by category year over year change"]
        notes.append("sujet de preuve ajoute pour la contribution")

    # --- 4b. perimetre des preuves qualitatives -------------------------------------------------------
    # Une explication de la variation « de Y0 a Y1 » se trouve dans le rapport de Y1 (il compare les deux exercices) :
    # ajouter Y0 aux exercices NUMERIQUES ne doit pas doubler les recherches qualitatives.
    if plan.qualitative_queries and ranges:
        # A narrative explaining a year-over-year change belongs primarily
        # to the newer annual report, whether the question is purely
        # qualitative or mixes figures and commentary.
        comparison_explanation = bool(re.search(
            r"drivers?|factors?|reasons?|causes?|explain|why|behind|pourquoi|facteurs?|raisons?|explique|"
            r"contribut|croissance|augmentation|baisse|decline|decrease|increase|change", question, re.I))
        if comparison_explanation:
            target_years = sorted({max(a, b) for a, b in ranges})
            if plan.qualitative_years != target_years:
                plan.qualitative_years = target_years
                notes.append(f"qualitative_years -> {plan.qualitative_years}")

    # --- 5. type de question derive du contenu --------------------------------------------------------
    if (plan.metrics or plan.computations) and plan.question_type == "qualitative":
        plan.question_type = "calculation" if plan.computations else "extraction"
    return plan, notes
