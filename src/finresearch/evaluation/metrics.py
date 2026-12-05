"""Metriques d'evaluation : recherche (Recall@k, nDCG@k, MRR), exactitude numerique, fiabilite des citations."""
from __future__ import annotations

import math
import re

from ..tools.numbers import extract_numbers, number_in_text, numbers_close, scale_variants

Page = tuple[str, int]


# ----------------------------------------------------------------------------- recherche
def _dedupe(ranked: list[Page]) -> list[Page]:
    seen, out = set(), []
    for p in ranked:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def recall_at_k(ranked: list[Page], gold: set[Page], k: int) -> float:
    if not gold:
        return float("nan")
    return len(set(_dedupe(ranked)[:k]) & gold) / len(gold)


def hit_at_k(ranked: list[Page], gold: set[Page], k: int) -> float:
    return float(bool(set(_dedupe(ranked)[:k]) & gold)) if gold else float("nan")


def ndcg_at_k(ranked: list[Page], gold: set[Page], k: int) -> float:
    """nDCG binaire au niveau page (plusieurs chunks d'une meme page comptent une seule fois)."""
    if not gold:
        return float("nan")
    top = _dedupe(ranked)[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(top) if p in gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: list[Page], gold: set[Page]) -> float:
    for i, p in enumerate(_dedupe(ranked)):
        if p in gold:
            return 1.0 / (i + 1)
    return 0.0


# ----------------------------------------------------------------------------- exactitude
def numeric_score(pred: str, ref: str) -> float | None:
    """Part des nombres de la reference retrouves dans la prediction (tolerance 1,5 %, variantes d'echelle).
    None si la reference ne contient aucun nombre (question textuelle -> LLM-as-judge)."""
    ref_nums = extract_numbers(ref, skip_years=True)
    if not ref_nums:
        return None
    pred_nums = extract_numbers(pred, skip_years=False)
    pool = [v for n in pred_nums for v in scale_variants(n)]
    hit = sum(any(numbers_close(r, p, rel=0.015, abs_tol=0.0101) or numbers_close(abs(r), abs(p), rel=0.015, abs_tol=0.0101) for p in pool)
              for r in ref_nums)
    return hit / len(ref_nums)


def numeric_correct(pred: str, ref: str) -> bool | None:
    s = numeric_score(pred, ref)
    if s is None:
        return None
    n = len(extract_numbers(ref, skip_years=True))
    return s >= (1.0 if n <= 2 else 0.6)


JUDGE_SYSTEM = """You grade an answer to a financial question against a reference answer.
Mark it correct if it conveys the same facts and figures as the reference (rounding and unit formatting differences are fine;
extra correct detail is fine). Return ONLY JSON: {"correct": true|false, "reason": "<short>"}"""


def llm_judge(llm, question: str, ref: str, pred: str) -> bool:
    data = llm.complete_json(JUDGE_SYSTEM, f"Question: {question}\nReference answer: {ref}\nCandidate answer: {pred}", max_tokens=150)
    return bool(data.get("correct"))


# ----------------------------------------------------------------------------- fiabilite
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")
_CITE = re.compile(r"\[S(\d+)\]")


def faithfulness(answer: str, sources: dict[str, dict], derived: list[float] | None = None) -> tuple[int, int]:
    """(affirmations numeriques justifiees, total). Une affirmation = un nombre de la reponse.
    Justifiee si la phrase cite [S#] ET (le nombre figure dans un passage cite OU correspond a un calcul Python
    dont les entrees sont citees)."""
    derived = derived or []
    ok = total = 0
    for sent in _SENT.split(answer):
        nums = extract_numbers(sent, skip_years=True, skip_small_ints=True)
        if not nums:
            continue
        cited = [sources[f"S{m}"]["text"] for m in _CITE.findall(sent) if f"S{m}" in sources]
        for n in nums:
            total += 1
            if not cited:
                continue
            in_src = any(number_in_text(abs(n), t) or number_in_text(n, t) for t in cited)
            from_calc = any(numbers_close(n, v) or numbers_close(abs(n), abs(v)) for d in derived for v in scale_variants(d))
            ok += bool(in_src or from_calc)
    return ok, total
