"""Politique numerique du Writer : parsing conscient des locales, arrondi explicite, signe et unites.

Politique d'arrondi (verifiable, remplace la tolerance relative de `numbers_close`) :
  un nombre ecrit `c` avec `d` decimales est accepte pour une valeur verifiee `x` (dans l'unite d'affichage)
  si et seulement si  round(x, d) == c  (arrondi standard)  ET  |c - x| <= 1 % de |x|.
  « 7 790 » n'est donc jamais accepte pour 7 750, alors que « 10,97 milliards » l'est pour 10 969 M.

Politique de signe : le signe peut etre ecrit (« -3 219 », « (3 219) ») ou exprime par un mot de direction
local (« recul de 3 219 », « declined by 3,219 »). Une magnitude sans signe ni direction n'est pas acceptee
pour une valeur negative ; une direction contraire au signe verifie est refusee.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

MAX_REL_ERROR = 0.01

UNIT_WORDS = {
    "thousand": 1e3, "thousands": 1e3, "k": 1e3, "millier": 1e3, "milliers": 1e3,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "mm": 1e6, "m": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9, "milliard": 1e9, "milliards": 1e9, "md": 1e9, "mds": 1e9,
    "trillion": 1e12, "trillions": 1e12,
}

_NUM = re.compile(
    r"""(?<![\w.,])
        (?P<sign>[-\u2212\u2013+]|\()?\s?
        (?:[$\u20ac\u00a3]|USD\s?)?\s?
        (?P<body>\d{1,3}(?:\.\d{3})+,\d+(?!\d)|\d{1,3}(?:[,\u00a0\u202f ]\d{3})+(?:[.,]\d+)?(?!\d)|\d+(?:[.,]\d+)?)
        (?P<close>\))?
        (?P<pct>\s?(?:%|pp\b|percent\b|percentage\s+points?\b|pour\s?cent\b))?
        (?:\s?(?P<unit>trillions?|billions?|bn|milliards?|millions?|mn|mm|thousands?|milliers?|Mds?(?![A-Za-z])|[MBK](?![A-Za-z])|k(?![A-Za-z])))?""",
    re.X | re.I,
)
_CITATION = re.compile(r"[\[\u3010]S\d+[\]\u3011]")
_NOISE = [
    re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?", re.I),
    re.compile(r"\b\d{1,2}\s+(?:janvier|f[ée]vrier|mars|avril|mai|juin|juillet|ao[uû]t|septembre|octobre|novembre|d[ée]cembre)(?:\s+\d{4})?", re.I),
    re.compile(r"\b(?:Item|Note|Notes|Page|Pages|p\.|pp\.|Part|Section|Table|Figure|Q|FY|Fiscal)\s*\d+[A-Za-z]?\b", re.I),
    re.compile(r"\b10-?[KQ]\b", re.I),
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.I),
    re.compile(r"^\s*\d+[.)]\s", re.M),
]

NEG_WORDS = re.compile(
    r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|down|lower|reduc\w*|contract\w*|shr[ua]nk|shrink\w*|loss(?:es)?|lost|"
    r"negative|deficit|diminu\w*|baiss\w*|recul\w*|chut\w*|repli\w*|moins|perte\w*|n[ée]gati\w*|r[ée]duction\w*)\b", re.I)
POS_WORDS = re.compile(
    r"\b(?:increas\w*|rose|rise\w*|risen|grew|grow\w*|growth|up|higher|gain\w*|improv\w*|expan\w*|surg\w*|jump\w*|"
    r"augment\w*|hausse\w*|progress\w*|croissance|gagn\w*|accru\w*|plus)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[,;:()]|\s(?:while|whereas|but|and|tandis\s+que|alors\s+que|et|mais)\s", re.I)


@dataclass
class Mention:
    raw: str
    start: int
    end: int
    candidates: list[tuple[float, int]]      # (valeur ecrite, nombre de decimales) pour chaque lecture possible EN/FR
    sign: int = 0                            # -1 / 0 / +1 ecrit explicitement
    percent: bool = False
    unit: float | None = None                # multiplicateur du mot d'unite adjacent (million, milliard...)
    has_unit_word: bool = False


def _candidates(body: str) -> list[tuple[float, int]]:
    b = body.replace("\u00a0", " ").replace("\u202f", " ")
    out: list[tuple[float, int]] = []
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", b):                 # 1,234.56 (EN)
        dec = len(b.split(".")[1]) if "." in b else 0
        out.append((float(b.replace(",", "")), dec))
        if "." not in b and b.count(",") == 1:                           # 10,969 peut etre 10.969 (FR)
            out.append((float(b.replace(",", ".")), 3))
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", b):                  # 1.234,5 (points-milliers, virgule decimale)
        out.append((float(b.replace(".", "").replace(",", ".")), len(b.split(",")[1])))
    elif re.fullmatch(r"\d{1,3}(?: \d{3})+(?:,\d+)?", b):               # 1 234,56 (FR) ou 3 219
        dec = len(b.split(",")[1]) if "," in b else 0
        out.append((float(b.replace(" ", "").replace(",", ".")), dec))
    elif re.fullmatch(r"\d+,\d+", b):                                    # 10,97 (FR) ; 1234,5
        out.append((float(b.replace(",", ".")), len(b.split(",")[1])))
    elif re.fullmatch(r"\d+(?:\.\d+)?", b):
        out.append((float(b), len(b.split(".")[1]) if "." in b else 0))
    return out


def parse_mentions(text: str, keep_all: bool = False) -> list[Mention]:
    """Nombres a valider dans `text` (citations, dates, rubriques, annees et petits entiers exclus sauf `keep_all`)."""
    masked = _CITATION.sub(lambda m: " " * len(m.group()), text)
    for pat in _NOISE:
        masked = pat.sub(lambda m: " " * len(m.group()), masked)
    out: list[Mention] = []
    for m in _NUM.finditer(masked):
        cands = _candidates(m.group("body"))
        if not cands:
            continue
        unit_word = (m.group("unit") or "").lower()
        has_pct = bool(m.group("pct"))
        sign = 0
        if m.group("sign") in {"-", "\u2212", "\u2013"} or (m.group("sign") == "(" and m.group("close")):
            sign = -1
        elif m.group("sign") == "+":
            sign = 1
        v0, d0 = cands[0]
        if not keep_all and not has_pct and not unit_word and d0 == 0:
            if 1900 <= v0 <= 2100 and "," not in m.group("body") and " " not in m.group("body"):
                continue                                                  # annee
            if v0 <= 12:
                continue                                                  # petit entier (« three segments »)
        out.append(Mention(raw=m.group(0).strip(), start=m.start(), end=m.end(), candidates=cands, sign=sign,
                           percent=has_pct, unit=UNIT_WORDS.get(unit_word) if unit_word else None,
                           has_unit_word=bool(unit_word)))
    return out


def round_consistent(x: float, c: float, decimals: int) -> bool:
    """Politique d'arrondi explicite : `c` est x arrondi a `decimals` decimales, a au plus 1 % d'ecart relatif."""
    if x == c:
        return True
    dx = Decimal(repr(round(float(x), 10)))
    q = Decimal(1).scaleb(-decimals)
    ok = any(float(dx.quantize(q, rounding=r)) == float(c) for r in (ROUND_HALF_UP, ROUND_HALF_EVEN))
    if not ok:
        return False
    return x == 0 or abs(c - x) / abs(x) <= MAX_REL_ERROR + 1e-12


def local_direction(text: str, mention: Mention) -> int:
    """Direction exprimee par les mots proches du nombre (meme proposition) : -1 baisse, +1 hausse, 0 inconnue."""
    left = text[max(0, mention.start - 80):mention.start]
    cuts = list(_CLAUSE_BREAK.finditer(left))
    if cuts:
        left = left[cuts[-1].end():]
    last = None
    for pat, d in ((NEG_WORDS, -1), (POS_WORDS, 1)):
        for hit in pat.finditer(left):
            if last is None or hit.start() >= last[0]:
                last = (hit.start(), d)
    if last:
        return last[1]
    right = text[mention.end:mention.end + 35]
    cut = _CLAUSE_BREAK.search(right)
    if cut:
        right = right[:cut.start()]
    neg, pos = NEG_WORDS.search(right), POS_WORDS.search(right)
    if neg and (not pos or neg.start() < pos.start()):
        return -1
    if pos:
        return 1
    return 0


@dataclass
class NumericFact:
    """Valeur verifiee, typee, utilisable pour valider un nombre ecrit par le LLM."""
    fid: str
    entity: str
    year: int | None
    metric: str                      # indicateur de base (revenue, product_sales...)
    name: str                        # nom du calcul ou de l'indicateur
    kind: str                        # level | change | growth | cagr | ratio
    value: float                     # valeur signee, en unite de base (USD, %, x, USD/share)
    unit: str                        # USD | % | pp | x | USD/share | ""
    plain_scales: tuple[float, ...] = (1.0,)
    sids: frozenset = field(default_factory=frozenset)
    period_start: int | None = None
    display: str = ""

    @property
    def directional(self) -> bool:
        return self.kind in {"change", "growth", "cagr"}


def value_match(fact: NumericFact, m: Mention) -> bool:
    """La magnitude ecrite correspond-elle a la valeur verifiee, a l'unite et a la politique d'arrondi pres ?"""
    x = abs(fact.value)
    if fact.unit in {"%", "pp"}:
        if not m.percent:
            return False
        return any(round_consistent(x, c, d) for c, d in m.candidates)
    if m.percent:
        return False
    if fact.unit == "USD":
        mult = [m.unit] if m.has_unit_word and m.unit else list(fact.plain_scales) + [1.0]
        return any(round_consistent(x / u, c, d) for u in mult for c, d in m.candidates)
    if m.has_unit_word and m.unit:
        return False                          # ratios / par action : pas de mot d'echelle
    return any(round_consistent(x, c, d) for c, d in m.candidates)


def sign_ok(fact: NumericFact, m: Mention, direction: int) -> tuple[bool, str]:
    v = fact.value
    if v == 0:
        return True, ""
    if m.sign < 0:
        return (v < 0, "") if v < 0 else (False, "written negative but verified value is positive")
    if m.sign > 0 and v < 0:
        return False, "written positive but verified value is negative"
    if v < 0:
        if direction < 0:
            return True, ""
        return False, "verified value is negative: write the minus sign or a decline wording"
    if fact.directional and direction < 0:
        return False, "wording describes a decline but the verified change is positive"
    return True, ""
