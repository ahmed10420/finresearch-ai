"""Export PDF du rapport (ReportLab)."""
from __future__ import annotations

import io
import re
from datetime import date
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table as RLTable, TableStyle

from ..schemas import Report

DISCLAIMER = ("Analyse automatisee fondee uniquement sur les rapports annuels indexes. Ne constitue ni un conseil en investissement "
              "ni une prediction de cours. Verifier les chiffres cles dans les documents sources.")


def _p(text: str, style) -> Paragraph:
    t = escape(text or "")
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return Paragraph(t.replace("\n", "<br/>"), style)


def report_to_pdf(report: Report) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4) if any(len(t.columns) > 5 for t in report.tables) else A4,
                            leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="FinResearch AI - Rapport d'analyse")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)
    h1, h2 = ss["Title"], ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1f3a5f"))
    story = [Paragraph("FinResearch AI - Rapport d'analyse", h1),
             _p(f"Genere le {date.today().isoformat()}", small), Spacer(1, 8),
             Paragraph("Question", h2), _p(report.question, body), Spacer(1, 6),
             Paragraph("Reponse", h2), _p(report.answer or "n/d", body)]
    if report.analysis:
        story += [Spacer(1, 4), Paragraph("Analyse", h2), _p(report.analysis, body)]
    for t in report.tables:
        story += [Spacer(1, 8), Paragraph(t.title, h2)]
        data = [[Paragraph(f"<b>{escape(c)}</b>", cell) for c in t.columns]] + [[_p(str(x), cell) for x in r] for r in t.rows]
        tb = RLTable(data, repeatRows=1)
        tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dde6f2")),
                                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story.append(tb)
    if report.limitations:
        story += [Spacer(1, 8), Paragraph("Limites et points d'attention", h2)]
        story += [_p("- " + x, body) for x in report.limitations]
    if report.sources:
        story += [Spacer(1, 8), Paragraph("Sources", h2)]
        for s in report.sources:
            story.append(_p(f"[{s.sid}] {s.company} - {s.doc_name} (FY{s.fiscal_year}) - page {s.page}" + (f" - {s.url}" if s.url else ""), small))
            if s.quote:
                story.append(_p(f"    \u00ab {s.quote[:200]} \u00bb", small))
    if report.usage:
        story += [Spacer(1, 8), _p("Cout / latence : " + ", ".join(f"{k}={v}" for k, v in report.usage.items()), small)]
    story += [Spacer(1, 10), _p(DISCLAIMER, small)]
    doc.build(story)
    return buf.getvalue()
