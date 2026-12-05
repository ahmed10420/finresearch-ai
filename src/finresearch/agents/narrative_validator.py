"""Validation d'une narration LLM, phrase par phrase.

Pour chaque nombre ecrit :
  1. il doit correspondre a un fait verifie (valeur + unite + arrondi explicite) ;
  2. son signe doit etre coherent avec le signe verifie (signe ecrit ou mot de direction local) ;
  3. s'il y a plusieurs entreprises, l'entreprise nommee au plus pres doit etre celle du fait ;
  4. le libelle de metrique voisin ne doit pas designer une AUTRE metrique de la meme entreprise ;
  5. la phrase doit citer une source qui appartient a ce fait.
Un nombre sans fait n'est accepte que s'il est imprime dans le passage cite PAR LA MEME PHRASE
(jamais parce qu'il apparait « quelque part » dans les passages).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..tools.numeric_policy import NumericFact, Mention, local_direction, parse_mentions, sign_ok, value_match
from .facts import display_of, labels_for

_CITE = re.compile(r"\[S(\d+)\]")
_CITE_ONLY = re.compile(r"^(?:\s|\[S\d+\]|[.,;:])+$")
_CLAUSE = re.compile(r"[,;:()]|\s(?:while|whereas|but|and|tandis\s+que|alors\s+que|et|mais)\s", re.I)
_CORP = {"inc", "corp", "corporation", "company", "co", "ltd", "plc", "the", "group", "holdings"}


@dataclass
class SentenceCheck:
    field: str
    text: str
    start: int
    end: int = 0
    ok: bool = True
    reasons: list[str] = field(default_factory=list)
    fact_ids: set[str] = field(default_factory=set)
    numbers: list[str] = field(default_factory=list)


@dataclass
class Validation:
    sentences: list[SentenceCheck]
    bad_citations: list[str]
    no_citation: bool = False

    @property
    def ok(self) -> bool:
        return all(s.ok for s in self.sentences) and not self.bad_citations and not self.no_citation

    @property
    def bound(self) -> set[str]:
        return {f for s in self.sentences if s.ok for f in s.fact_ids}

    @property
    def rejected_numbers(self) -> list[str]:
        return [n for s in self.sentences if not s.ok for n in s.numbers]


def entity_token(name: str) -> str:
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", name.lower()) if len(w) >= 3 and w not in _CORP]
    return words[0] if words else name.lower()


def split_sentences(text: str) -> list[tuple[int, str]]:
    """[(offset, phrase)] : coupure sur . ! ? (hors decimales) et sauts de ligne ; les citations isolees rejoignent la phrase precedente."""
    spans: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        end = None
        if ch == "\n":
            end = i
        elif ch in ".!?" and (i + 1 == len(text) or text[i + 1] in " \t\n[\u3010"):
            end = i + 1
        if end is not None:
            if text[start:end].strip():
                spans.append((start, end))
            start = i + 1
    if text[start:].strip():
        spans.append((start, len(text)))
    merged: list[list[int]] = []
    for s, e in spans:
        if merged and _CITE_ONLY.match(text[s:e]):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, text[s:e]) for s, e in merged]


def _printed_numbers(text: str) -> set[float]:
    out: set[float] = set()
    for m in parse_mentions(text, keep_all=True):
        out |= {round(c, 6) for c, _ in m.candidates}
    return out


def validate_narrative(data: dict, facts: list[NumericFact], sid_text: dict[str, str], *, require_citation: bool = True) -> Validation:
    """`sid_text` : {'S1': texte du chunk}. Valide `answer` puis `analysis`."""
    known = set(sid_text)
    multi_entity = len({f.entity.lower() for f in facts}) > 1
    tokens = {entity_token(f.entity): f.entity.lower() for f in facts}
    printed_cache: dict[str, set[float]] = {}
    checks: list[SentenceCheck] = []
    bad_cites: set[str] = set()

    for fld in ("answer", "analysis"):
        text = str(data.get(fld, "") or "")
        for off, sent in split_sentences(text):
            chk = SentenceCheck(fld, sent.strip(), off, off + len(sent))
            cites = {f"S{n}" for n in _CITE.findall(sent)}
            unknown = sorted(c for c in cites if c not in known)
            if unknown:
                chk.ok = False
                chk.reasons.append("unknown citation " + ", ".join(f"[{c}]" for c in unknown))
                bad_cites |= set(unknown)
            para_start = text.rfind("\n", 0, off) + 1
            prefix = text[para_start:off]
            for m in parse_mentions(sent):
                chk.numbers.append(m.raw)
                reason, bound = _check_mention(sent, prefix, m, facts, cites & known, sid_text, printed_cache, multi_entity, tokens)
                if reason:
                    chk.ok = False
                    chk.reasons.append(f"{m.raw!r}: {reason}")
                chk.fact_ids |= bound
            checks.append(chk)

    answer = str(data.get("answer", "") or "")
    return Validation(checks, sorted(bad_cites), no_citation=bool(require_citation and known and not _CITE.search(answer)))


def _window(sent: str, m: Mention) -> str:
    left = sent[max(0, m.start - 90):m.start]
    cuts = list(_CLAUSE.finditer(left))
    return (left[cuts[-1].end():] if cuts else left).lower()


def _nearest_entity(sent: str, prefix: str, m: Mention, tokens: dict[str, str]) -> str | None:
    before = (prefix + sent[:m.start]).lower()
    best, pos = None, -1
    for tok, ent in tokens.items():
        i = before.rfind(tok)
        if i > pos:
            best, pos = ent, i
    if best is not None:
        return best
    after = sent[m.end:m.end + 40].lower()
    hits = [(after.find(tok), ent) for tok, ent in tokens.items() if tok in after]
    return min(hits)[1] if hits else None


def _check_mention(sent, prefix, m, facts, cites, sid_text, printed_cache, multi_entity, tokens):
    direction = local_direction(sent, m)
    matching = [f for f in facts if value_match(f, m)]
    if not matching:
        # nombre sans fait verifie : accepte seulement s'il est imprime dans le passage cite par cette phrase
        for sid in cites:
            printed = printed_cache.setdefault(sid, _printed_numbers(sid_text.get(sid, "")))
            if any(round(c, 6) in printed for c, _ in m.candidates):
                return "", set()
        if cites:
            return "number not found in verified figures nor in the cited passage (copy figures exactly as printed)", set()
        return "number is not a verified figure and the sentence cites no source containing it", set()

    cand, why = [], ""
    for f in matching:
        ok, r = sign_ok(f, m, direction)
        if not ok:
            why = why or r
            continue
        cand.append(f)
    if not cand:
        return why or "sign mismatch", set()

    if multi_entity:
        ent = _nearest_entity(sent, prefix, m, tokens)
        kept = [f for f in cand if ent and f.entity.lower() == ent]
        if not kept:
            return "company not named next to this figure, or figure belongs to another company", set()
        cand = kept

    if len(cand) > 1:                                           # homonymes numeriques : departager par annee puis libelle
        years = {int(y) for y in re.findall(r"FY\s?(\d{4})", sent)}
        by_year = [f for f in cand if f.year in years]
        cand = by_year or cand
    win = _window(sent, m)
    metrics_by_entity: dict[str, set[str]] = {}
    for f in facts:
        metrics_by_entity.setdefault(f.entity.lower(), set()).add(f.metric)
    survivors = []
    for f in cand:
        others = metrics_by_entity.get(f.entity.lower(), set()) - {f.metric}
        own = any(l in win for l in labels_for(f.metric)) or (f.kind == "cagr" and "cagr" in win)
        conflict = any(l in win for o in others for l in labels_for(o))
        if own or not conflict:
            survivors.append(f)
    if not survivors:
        return "the wording attributes this figure to a different metric", set()
    if len(survivors) > 1:
        named = [f for f in survivors if any(l in win for l in labels_for(f.metric))]
        survivors = named or survivors

    cited = [f for f in survivors if not f.sids or (f.sids & cites)]
    if not cited:
        need = sorted({s for f in survivors for s in f.sids}, key=lambda s: int(s[1:]))
        return "cite the source of this figure: " + "".join(f"[{s}]" for s in need), set()
    return "", {f.fid for f in cited}


def feedback_for(v: Validation, facts: list[NumericFact], limit: int = 10) -> str:
    """Retour concret au LLM : phrases refusees, raisons, et chiffres autorises avec leur ecriture exacte."""
    bad = [s for s in v.sentences if not s.ok][:6]
    lines = [f"- \"{s.text[:140]}\" -> {'; '.join(s.reasons)}" for s in bad]
    if v.no_citation:
        lines.append("- the answer contains no [S#] citation")
    allowed = []
    for f in facts[:limit * 3]:
        if f.kind != "level" or len(allowed) < limit:
            cite = "".join(f"[{s}]" for s in sorted(f.sids, key=lambda s: int(s[1:])))
            allowed.append(f"{f.entity} | {f.name} | FY{f.year} | {f.display or display_of(f.value, f.unit)} {cite}")
        if len(allowed) >= limit * 2:
            break
    return ("Your previous draft was rejected:\n" + "\n".join(lines) +
            "\nRewrite using ONLY these exact figures (signed value; a negative value must be written with a minus sign or "
            "with a decline wording such as 'decreased by', and the company must be named next to each figure):\n" +
            "\n".join(allowed))
