"""Interface Streamlit : ingestion de PDF, questions, rapport, trace des agents, export PDF.

Lancer : streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from finresearch.config import settings  # noqa: E402
from finresearch.pipelines import CONFIGS  # noqa: E402
from finresearch.reporting.pdf import DISCLAIMER, report_to_pdf  # noqa: E402
from finresearch.services import analyze, get_corpus, ingest_pdf  # noqa: E402

st.set_page_config(page_title="FinResearch AI", page_icon="📊", layout="wide")
st.title("📊 FinResearch AI")
st.caption("Assistant multi-agents d'analyse de rapports annuels (10-K) — RAG hybride, calculs Python, vérification, citations.")

corpus = get_corpus()

with st.sidebar:
    st.header("Corpus")
    docs = corpus.docs()
    st.write(f"{len(docs)} document(s) indexé(s)")
    if docs:
        st.dataframe(pd.DataFrame(docs.values())[["company", "fiscal_year", "doc_type", "n_chunks"]], hide_index=True)
    st.subheader("Ajouter un rapport (PDF)")
    up = st.file_uploader("PDF du rapport annuel", type="pdf")
    c_name = st.text_input("Entreprise (optionnel)")
    c_year = st.number_input("Exercice fiscal (optionnel)", 0, 2100, 0)
    if up and st.button("Indexer"):
        dest = settings.raw_pdfs / up.name
        dest.write_bytes(up.getvalue())
        with st.spinner("Parsing, découpage, embeddings…"):
            n = ingest_pdf(dest, company=c_name or None, fiscal_year=int(c_year) or None)
        st.success(f"{n} chunks indexés. Rechargez la page.")
    st.divider()
    config = st.selectbox("Configuration", CONFIGS, index=CONFIGS.index("E"),
                          help="A LLM seul · B RAG classique · C RAG avancé · D +calculateur · E multi-agents complet")
    modes = ["r2b", "legacy"]
    mode = st.selectbox("Retriever", modes, index=modes.index(settings.retriever_mode) if settings.retriever_mode in modes else 0,
                        help="R2b optimisé · legacy pour comparaison. A et B gardent leurs baselines.")
    doc_scope = st.selectbox("Limiter à un document", ["(tous)"] + sorted(docs))

example = "Compare l'évolution du chiffre d'affaires et de la marge nette de deux entreprises sur trois exercices. Cite les rapports et pages utilisés."
question = st.text_area("Question", value=example, height=90)
if st.button("Analyser", type="primary"):
    scope = {} if doc_scope == "(tous)" else {"doc_name": doc_scope}
    with st.spinner("Les agents travaillent…"):
        res, usage = analyze(question, scope, config, retriever_mode=mode)
    rep = res.get("report")
    st.subheader("Réponse")
    # Escape currency dollars so Streamlit does not interpret $...$ as LaTeX.
    answer_text = rep.answer if rep else res["answer"]
    st.markdown(str(answer_text).replace("$", r"\$"))
    if rep:
        if rep.analysis:
            st.markdown(str(rep.analysis).replace("$", r"\$"))
        for t in rep.tables:
            st.markdown(f"**{t.title}**")
            st.dataframe(pd.DataFrame(t.rows, columns=t.columns), hide_index=True, use_container_width=True)
        if rep.limitations:
            st.warning("**Limites / points d'attention**\n\n" + "\n".join(f"- {x}" for x in rep.limitations))
        with st.expander("Sources citées", expanded=True):
            for s in rep.sources:
                st.markdown(f"**[{s.sid}]** {s.company} — `{s.doc_name}` (FY{s.fiscal_year}) — page **{s.page}**")
                # Display the full stored supporting quote, not only the first 200 characters.
                st.code(s.quote, language=None, wrap_lines=True)
        st.download_button("📄 Exporter en PDF", report_to_pdf(rep), file_name="finresearch_rapport.pdf", mime="application/pdf")
    else:
        with st.expander("Sources"):
            for sid, s in res["sources"].items():
                st.markdown(f"**[{sid}]** {s['company']} — `{s['doc_name']}` — page {s['page'] + 1}")
    with st.expander("Trace des agents / coût"):
        st.json({"usage": usage, "trace": res["trace"]})
st.caption(DISCLAIMER)
