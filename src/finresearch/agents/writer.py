"""Agent REDIGER : tableaux construits en Python, narration LLM contrainte aux faits verifies.

Architecture (FINRESEARCH_WRITER_V2) :
  faits types (valeurs + calculs verifies) -> narration LLM -> validation phrase par phrase
  (valeur / unite / signe / entreprise / metrique / citation) -> 1 relance avec retour concret
  -> recuperation des phrases valides -> completion deterministe des chiffres requis non couverts.
Une sous-question sans preuve produit une limitation explicite ; elle ne supprime jamais les resultats verifies.
"""
from __future__ import annotations

import re

from ..schemas import CalcResult, ExtractedValue, Issue, Report, Source, Table
from .calc_plan import expected_calcs, expand_jobs, required_targets
from .common import AgentContext, State, vkey
from .facts import build_facts, dedupe_for_render, is_french, render_facts
from .narrative_validator import feedback_for, validate_narrative

MAX_CONTEXT_CHARS = 14000     # budget total des passages envoyes au LLM
MAX_PASSAGE_CHARS = 1800

WRITER_SYSTEM = """You are the WRITER of a financial research report based on annual reports (10-K).
Write in the language of the question. Use ONLY the facts provided below. Never invent, round differently,
estimate or recompute any number. Figures: copy them exactly as given, with their unit ("M USD" = million USD);
do not convert units. A negative change may be written with a minus sign or with a decline wording ("decreased by",
"declined by", "fell") followed by the magnitude; a positive change must not be described as a decline. When several
companies are involved, name the company in the same clause as each figure. After every factual sentence, including
qualitative claims, append the source tags provided (e.g. [S1] or [S1][S2]) in the SAME sentence; a figure must be cited
with a source listed for that figure. Answer every part of the question: numeric parts only from the NUMERIC FACTS,
qualitative parts only from the PASSAGES. If a requested fact is listed as UNAVAILABLE or is missing, say it is unavailable.
Do not add calculations, years, comparisons, or unrelated financial facts that the question did not request.
Keep the main answer concise; avoid repeating the same facts in analysis. Return an empty analysis if no extra
verified qualitative context is available. Never claim a report contains no explanation unless the retrieved evidence
actually establishes that; instead say no supporting explanation was retrieved.
Distinguish drivers of year-over-year change from accounting policies or definitions; do not call an
accounting note a growth driver unless the cited passage explicitly makes that causal connection.
For qualitative questions, prefer two or three relevant drivers rather than an exhaustive list.
No investment advice, no price forecasts. Return ONLY JSON:
{"answer": "Answer all requested numeric and qualitative parts, with [S#] tags; use paragraphs if necessary",
 "analysis": "short comparison/interpretation (max 150 words) limited to the provided data",
 "limitations": ["..."]}"""

SCALE_ABBR = {"units": "", "thousands": "k", "millions": "M", "billions": "B", "percent": "%", "ratio": "x", "per_share": ""}


def fmt_value(v: ExtractedValue) -> str:
    s = f"{v.value:,.2f}".rstrip("0").rstrip(".")
    return f"{s} {SCALE_ABBR.get(v.scale, '')}".strip()


def fmt_calc(c: CalcResult) -> str:
    if c.value is None:
        return c.note or "n/d"
    if c.unit == "%":
        return f"{c.value:.2f}%"
    if c.unit == "pp":
        return f"{c.value:.2f} pp"
    if c.unit == "x":
        return f"{c.value:.2f}x"
    if c.unit == "USD":
        return f"{c.value / 1e6:,.2f} M USD"
    if c.unit == "USD/share":
        return f"{c.value:,.2f} USD/share"
    return f"{c.value:,.4g}"


def _relevant_source_excerpt(text: str, topics: list[str], limit: int = 700) -> str:
    """Choose a verbatim, topic-relevant window for DISPLAY only.

    This never changes citation IDs, retrieval evidence, or validation input.
    """
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= limit:
        return clean
    terms = {t.lower() for topic in topics for t in re.findall(r"[A-Za-z]{4,}", topic)}
    terms -= {"what", "which", "fiscal", "year", "from", "into", "with", "that", "their", "financial", "factors", "factor", "change", "changes", "growth", "drivers", "driving", "explain", "explaining"}
    if not terms:
        # Preserve old behavior for numeric-only chunks; do not fabricate an excerpt.
        return clean[:limit].rstrip()
    cues = ("driven by", "primarily due", "due to", "increased", "decreased", "higher", "lower", "compared with")
    matches = []
    for m in re.finditer(r"[.!?](?:\s+|$)", clean):
        matches.append(m.end())
    boundaries = [0] + matches + [len(clean)]
    best = (float('-inf'), 0)
    for i in range(len(boundaries)-1):
        start = boundaries[i]
        snippet = clean[start:min(boundaries[i+1],start+limit)].lower()
        hit = sum(3 for term in terms if re.search(r"\b" + re.escape(term) + r"\b", snippet))
        cue = sum(1 for phrase in cues if phrase in snippet)
        score = hit + cue
        if score > best[0]:
            best = (score, start)
    start = best[1] if best[0] > 0 else 0
    return ("… " if start else "") + clean[start:start+limit].rstrip() + (" …" if start+limit < len(clean) else "")


def build_sources(state: State) -> tuple[list[Source], dict[str, str]]:
    """Numerote les sources dans l'ordre d'usage : S1, S2... (chunk_id -> sid).

    Inclut les chunks des preuves qualitatives meme s'ils ne sont pas dans `passages` (un chunk accepte par le
    Grader doit toujours etre citable)."""
    sid_of: dict[str, str] = {}
    sources: list[Source] = []
    chunks = dict(state.get("chunks", {}))
    for p in state.get("passages", []):
        chunks.setdefault(p.chunk_id, p)
    quotes = {v.chunk_id: v.quote for v in state.get("values", {}).values()}
    qualitative_topics: dict[str, list[str]] = {}
    for evidence in state.get("qualitative_evidence", []):
        for cid in evidence.get("chunk_ids", []):
            qualitative_topics.setdefault(cid, []).append(str(evidence.get("topic", "")))
    evidence_ids = [cid for g in state.get("qualitative_evidence", []) for cid in g.get("chunk_ids", [])]
    ordered = ([v.chunk_id for v in state.get("values", {}).values()] + [c.chunk_id for c in state.get("passages", [])]
               + evidence_ids)
    for cid in ordered:
        if cid in sid_of or cid not in chunks:
            continue
        ch = chunks[cid]
        sid = f"S{len(sources) + 1}"
        sid_of[cid] = sid
        sources.append(Source(sid=sid, chunk_id=cid, company=ch.company, doc_name=ch.doc_name, fiscal_year=ch.fiscal_year,
                              page=ch.display_page,
                              quote=(_relevant_source_excerpt(ch.text, qualitative_topics[cid])
                                     if cid in qualitative_topics else
                                     (quotes.get(cid) or _relevant_source_excerpt(ch.text, []))),
                              url=ch.url))
    return sources, sid_of


def build_tables(state: State, sid_of: dict[str, str]) -> list[Table]:
    plan, values, calcs = state["plan"], state.get("values", {}), state.get("calcs", [])
    years = sorted(set(plan.fiscal_years) | {v.fiscal_year for v in values.values()}) or [0]
    tables: list[Table] = []
    metrics = list(dict.fromkeys(v.metric for v in values.values()))
    if metrics:
        rows = []
        for e in plan.entities:
            for m in metrics:
                row = [e, m]
                for y in years:
                    v = values.get(vkey(e, y, m))
                    row.append(f"{fmt_value(v)} [{sid_of.get(v.chunk_id, '?')}]" if v else "n/d")
                rows.append(row)
        tables.append(Table(title="Valeurs extraites (telles que publiees)", columns=["Entreprise", "Indicateur", *[str(y or "-") for y in years]], rows=rows))
    ok = [c for c in calcs if c.status != "error"]
    if ok:
        names = list(dict.fromkeys(c.name for c in ok))
        rows = []
        for e in plan.entities:
            for n in names:
                row = [e, n]
                for y in years:
                    c = next((c for c in ok if c.entity == e and c.name == n and c.fiscal_year == y), None)
                    row.append(fmt_calc(c) if c and c.status == "ok" else "n/d")
                rows.append(row)
        tables.append(Table(title="Calculs (executes en Python)", columns=["Entreprise", "Calcul", *[str(y or "-") for y in years]], rows=rows))
    return tables


def _fmt_target_missing(plan, calcs, expected_ok, french: bool) -> list[str]:
    """Calculs attendus par le plan qui n'ont pas pu etre produits, avec la raison."""
    notes = {(c.entity, c.name, c.fiscal_year): c.note for c in calcs if c.status != "ok"}
    out = []
    for (e, name, year) in expected_calcs(plan):
        if (e, name, year) in expected_ok:
            continue
        why = notes.get((e, name, year), "")
        out.append((f"Calcul indisponible : {e} {name} FY{year}" if french else f"Calculation unavailable: {e} {name} FY{year}")
                   + (f" ({why})" if why else ""))
    return out


def _facts_block(facts, required_ids, french: bool) -> str:
    rows = []
    for f in dedupe_for_render(facts):
        span = f"FY{f.period_start}->FY{f.year}" if f.period_start and f.year else f"FY{f.year}"
        sign = ""
        if f.kind in {"change", "growth"} and f.value:
            sign = " (decrease)" if f.value < 0 else " (increase)"
        cite = "".join(f"[{x}]" for x in sorted(f.sids, key=lambda x: int(x[1:])))
        tag = "" if f.fid in required_ids else " (supporting input)"
        rows.append(f"- {f.entity} | {f.name} | {span} | {f.display}{sign} | cite {cite or 'n/a'}{tag}")
    return "\n".join(rows) or "(none)"


def _passages_block(state, sid_of) -> str:
    """Passages numerotes, dans un budget total de caracteres ; priorite aux preuves acceptees par sujet."""
    chunks = {p.chunk_id: p for p in state.get("passages", [])}
    order = [cid for g in state.get("qualitative_evidence", []) for cid in g.get("chunk_ids", [])]
    order += [cid for cid in chunks if cid not in order]
    order = [cid for cid in dict.fromkeys(order) if cid in sid_of and cid in chunks]
    if not order:
        return "(none)"
    per = max(500, min(MAX_PASSAGE_CHARS, MAX_CONTEXT_CHARS // len(order)))
    topics_by_cid: dict[str, list[str]] = {}
    for evidence in state.get("qualitative_evidence", []):
        for cid in evidence.get("chunk_ids", []):
            topics_by_cid.setdefault(cid, []).append(str(evidence.get("topic", "")))
    return "\n".join(f"[{sid_of[cid]}] {chunks[cid].company} FY{chunks[cid].fiscal_year} p.{chunks[cid].display_page}: "
                     f"{_relevant_source_excerpt(chunks[cid].text, topics_by_cid[cid], per) if cid in topics_by_cid else chunks[cid].text[:per]}"
                     for cid in order)


def _evidence_block(state, sid_of) -> str:
    lines = []
    for g in state.get("qualitative_evidence", []):
        sids = [sid_of[c] for c in g.get("chunk_ids", []) if c in sid_of]
        note = " (UNGRADED: relevance not checked, use cautiously)" if g.get("status") == "ungraded" and sids else ""
        lines.append(f"- topic: {g['topic']} ({g['company']} FY{g['year']}): "
                     + (", ".join(f"[{x}]" for x in sids) + note if sids else "NONE (state that no evidence was retrieved)"))
    return "\n".join(lines) or "(none)"


def _evidence_excerpts(state, sid_of, french: bool) -> list[str]:
    """Repli qualitatif sans narration : extraits VERBATIM des preuves acceptees (aucune affirmation nouvelle)."""
    chunks = {p.chunk_id: p for p in state.get("passages", [])}
    out = []
    for g in state.get("qualitative_evidence", []):
        for cid in g.get("chunk_ids", [])[:2]:
            if cid in chunks and cid in sid_of:
                txt = re.sub(r"\s+", " ", chunks[cid].text).strip()[:240]
                out.append(f"- {g['topic']} ({g['company']} FY{g['year']}) [{sid_of[cid]}] : « {txt}… »")
    if not out:
        return []
    head = "Extraits de preuves récupérées (non synthétisés) :" if french else "Retrieved evidence excerpts (not summarized):"
    return [head] + out


def _rebuild(text: str, checks) -> str:
    """Reassemble un champ en ne gardant que les phrases validees (les sauts de paragraphe sont conserves)."""
    kept, prev_end, out = [c for c in checks if c.ok], None, ""
    for c in kept:
        gap = text[prev_end:c.start] if prev_end is not None else ""
        out += ("\n" if "\n" in gap else " " if out else "") + text[c.start:c.end].strip()
        prev_end = c.end
    return out


def _normalize_cites(text: str) -> str:
    return re.sub(r"\u3010(S\d+)\u3011", r"[\1]", str(text or ""))


def write_node(state: State, ctx: AgentContext) -> dict:
    plan = state["plan"]
    question = state["question"]
    french = is_french(question)
    issues: list[Issue] = state.get("issues", [])
    values = state.get("values", {})
    trace = list(state.get("trace", []))
    limitations: list[str] = []

    # --- ecarte ce que le Verifier a invalide, SANS bloquer le reste -----------------------------------
    drop_context_calcs = any(i.code == "QUAL_CALC_MISMATCH" for i in issues)
    all_calcs = [c for c in state.get("calcs", []) if not (drop_context_calcs and c.name.startswith("sales_change:"))]
    state = {**state, "calcs": all_calcs}
    sources, sid_of = build_sources(state)
    tables = build_tables(state, sid_of)
    bad_chunks = {i.metric for i in issues if i.code == "QUAL_SCOPE_MISMATCH" and i.metric}
    calcs_ok = [c for c in all_calcs if c.status == "ok" and c.value is not None
                and not (drop_context_calcs and c.name.startswith("sales_change:"))]
    if drop_context_calcs:
        limitations.append("Calculs de contribution écartés (incohérence détectée par le Verifier)." if french
                           else "Contribution calculations discarded (inconsistency detected by the Verifier).")
    if bad_chunks:
        state = {**state, "passages": [p for p in state.get("passages", []) if p.chunk_id not in bad_chunks],
                 "qualitative_evidence": [{**g, "chunk_ids": [c for c in g.get("chunk_ids", []) if c not in bad_chunks]}
                                          for g in state.get("qualitative_evidence", [])]}
        sources, sid_of = build_sources(state)
        tables = build_tables(state, sid_of)

    facts = build_facts(values, calcs_ok, sid_of)
    observed = {(c.entity, c.name, c.fiscal_year) for c in calcs_ok}
    limitations += _fmt_target_missing(plan, all_calcs, observed, french)
    jobs, _ = expand_jobs(plan)
    input_keys = {(e, y, m) for e in plan.entities for j in jobs for _, m, y in j.inputs}
    standalone = {(e, y, m) for (e, y, m) in required_targets(plan) if (e, y, m) not in input_keys}
    for (e, y, m) in sorted(standalone, key=str):
        if vkey(e, y, m) not in values:
            limitations.append(f"Valeur indisponible : {e} {m} FY{y}" if french else f"Value unavailable: {e} {m} FY{y}")
    required_ids = {f.fid for f in facts if f.kind != "level"} | {
        f.fid for f in facts if f.kind == "level" and (f.entity, f.year, f.metric) in standalone}
    required = [f for f in facts if f.fid in required_ids]
    groups = state.get("qualitative_evidence", [])
    empty_topics = [g for g in groups if not g.get("chunk_ids")]
    for g in empty_topics:
        limitations.append(f"Aucune preuve qualitative : {g['topic']} ({g['company']} FY{g['year']})" if french
                           else f"No qualitative evidence: {g['topic']} ({g['company']} FY{g['year']})")
    limitations += [f"[{i.code}] {i.message}" for i in issues if i.severity == "error"]
    has_evidence = any(g.get("chunk_ids") for g in groups)

    def finish(answer: str, analysis: str, extra: list[str], note: str) -> dict:
        report = Report(question=question, answer=answer, analysis=analysis,
                        limitations=list(dict.fromkeys(limitations + extra)), tables=tables, sources=sources,
                        issues=issues, plan=plan)
        return {"report": report, "trace": trace + [note]}

    if not facts and not has_evidence:
        return finish("Données financières vérifiées insuffisantes pour répondre." if french
                      else "Insufficient verified financial data to answer.", "",
                      ["Aucune valeur financière fiable disponible." if french else "No reliable financial value available."],
                      "WRITER: aucune donnee verifiee, generation bloquee")

    sid_text = {sid_of[c]: p.text for c, p in {**{p.chunk_id: p for p in state.get("passages", [])},
                                                **state.get("chunks", {})}.items() if c in sid_of}
    prompt = (f"QUESTION: {question}\nNUMERIC FACTS (verified, exact; signed values):\n{_facts_block(facts, required_ids, french)}\n"
              f"UNAVAILABLE (do not estimate):\n" + ("\n".join(f"- {x}" for x in limitations) or "(none)") +
              f"\nQUALITATIVE TOPICS and their evidence:\n{_evidence_block(state, sid_of)}\n"
              f"PASSAGES (only for qualitative claims; copy any number exactly as printed and cite its passage):\n"
              f"{_passages_block(state, sid_of)}")

    data, validation, attempts, tech_error = None, None, 0, ""
    messages = prompt
    for attempt in range(2):
        attempts += 1
        try:
            raw = ctx.llm.complete_json(WRITER_SYSTEM, messages, max_tokens=1800 if has_evidence else 900, tag="writer")
            cand = {"answer": _normalize_cites(raw.get("answer")), "analysis": _normalize_cites(raw.get("analysis")),
                    "limitations": [str(x) for x in (raw.get("limitations") or [])]}
        except Exception as exc:      # erreur technique / JSON invalide : distincte d'un rejet de validation
            tech_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            continue
        v = validate_narrative(cand, facts, sid_text, require_citation=bool(sources))
        data, validation = cand, v
        if v.ok:
            break
        print("WRITER rejected numbers:", v.rejected_numbers, "citations:", v.bad_citations)
        messages = (prompt + "\n\nPREVIOUS DRAFT (repair only unsupported statements; "
                    "keep correct facts and citations):\n" +
                    str(cand.get("answer", ""))[:2500] +
                    ("\nANALYSIS:\n" + str(cand.get("analysis", ""))[:1200] if cand.get("analysis") else "") +
                    "\n\nVALIDATION FEEDBACK:\n" + feedback_for(v, required or facts))

    if data is None:
        det = render_facts(required, french)
        extra = [f"Erreur de rédaction (narration indisponible) : {tech_error}" if french else f"Writer error (narration unavailable): {tech_error}"]
        answer = ((("Chiffres vérifiés :\n" if french else "Verified figures:\n") + det) if det else "") 
        ex = _evidence_excerpts(state, sid_of, french)
        answer = "\n".join([x for x in [answer, *ex] if x]) or ("Rédaction indisponible : voir les tableaux." if french else "Narration unavailable: see tables.")
        return finish(answer, "", extra, "WRITER: erreur technique LLM, reponse deterministe")

    answer, analysis, llm_limits = data["answer"], data["analysis"], data["limitations"]
    mode = "rapport genere"
    if not validation.ok:
        # recuperation : on garde les phrases valides, on retire (et signale) les autres
        a_checks = [c for c in validation.sentences if c.field == "answer"]
        n_bad = sum(not c.ok for c in validation.sentences)
        kept_answer = _rebuild(answer, a_checks)
        kept_analysis = _rebuild(analysis, [c for c in validation.sentences if c.field == "analysis"])
        good = [c for c in a_checks if c.ok and (c.fact_ids or re.search(r"\[S\d+\]", c.text))]
        if good:
            answer, analysis = kept_answer, kept_analysis
            limitations.append(f"{n_bad} phrase(s) non vérifiée(s) retirée(s) de la narration." if french
                               else f"{n_bad} unverified sentence(s) removed from the narration.")
            mode = f"narration partielle ({n_bad} phrase(s) rejetee(s))"
        else:
            det = render_facts(required, french)
            answer = ("Chiffres vérifiés :\n" if french else "Verified figures:\n") + det if det else ""
            answer = "\n".join(x for x in [answer, *_evidence_excerpts(state, sid_of, french)] if x)
            analysis, llm_limits, validation.sentences = "", [], []
            limitations.append("La narration générée a échoué aux contrôles ; chiffres vérifiés conservés." if french
                               else "The generated narration failed validation; verified figures are kept.")
            mode = "narration rejetee, reponse deterministe"
            if not answer:
                return finish("Données financières vérifiées insuffisantes pour répondre." if french
                              else "Insufficient verified financial data to answer.", "", [], "WRITER: redaction non fiable, generation bloquee")
    uncovered = [f for f in required if f.fid not in validation.bound]
    if uncovered and mode != "narration rejetee, reponse deterministe":
        add = render_facts(uncovered, french)
        if add:
            answer = (answer + "\n\n" if answer else "") + ("Chiffres vérifiés complémentaires :\n" if french
                                                            else "Additional verified figures:\n") + add
    return finish(answer, analysis, llm_limits, f"WRITER: {mode}" + (f" | tentatives={attempts}" if attempts > 1 else ""))
