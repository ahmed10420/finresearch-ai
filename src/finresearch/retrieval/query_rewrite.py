"""R2b query rewriting rules validated in the retrieval experiments."""
import re

_INSTRUCTION = re.compile(
    r"^(assume|answer|give a response|please|round|respond|provide|approach|use |using |if .{0,80}\b(not|isn'?t|is not)\b"
    r"|based on the information|by relying|calculate (what|the answer)|express|state )", re.I)
_LEAD_IN = re.compile(r"^.{0,200}?\b(answer the following question|using (the )?information)[^:]{0,150}:\s*", re.I)

# R3 : etats financiers que la question peut citer (memes noms que les sections du chunker).
_STATEMENTS = {
    "cash flow statement": r"cash\s*flows?\s*statement|statement\s+of\s+cash\s+flows?",
    "balance sheet": r"balance\s+sheet|statement\s+of\s+financial\s+position",
    "income statement": r"income\s+statement|statements?\s+of\s+(income|operations|earnings)|p\s*&\s*l\b",
}


def strip_instructions(question: str) -> str:
    q = _LEAD_IN.sub("", question.strip())
    keep = [s for s in re.split(r"(?<=[.?!])\s+", q) if not _INSTRUCTION.match(s.strip())]
    return " ".join(keep) or question


def cited_statements(question: str) -> set[str]:
    low = question.lower()
    return {name for name, pat in _STATEMENTS.items() if re.search(pat, low)}

def rewrite_financial_query(query):
    q = strip_instructions(query)
    hints = sorted(s for s in cited_statements(query) if s not in q.lower())
    if hints:
        q = f"{q} {' '.join(hints)}"
    return q

