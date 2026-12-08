"""CLI : python -m finresearch.cli <commande>

  inspect                    schema FinanceBench
  fetch  [--split ..]        telecharge les PDF 10-K necessaires (par defaut : docs des questions du split)
  ingest [--dir DIR]         parse + chunk + indexe les PDF
  ask "question" [--config E] [--doc NOM] [--pdf out.pdf]
  stats                      documents indexes
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(prog="finresearch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect")
    f = sub.add_parser("fetch")
    f.add_argument("--split", choices=["dev", "test", "all"], default="all")
    f.add_argument("--max-docs", type=int, default=0)
    i = sub.add_parser("ingest")
    i.add_argument("--dir", default=None)
    i.add_argument("--parser", choices=["pymupdf", "docling"], default=None)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--config", default="E")
    a.add_argument("--retriever-mode", choices=["legacy", "r2b"], default=None)
    a.add_argument("--doc", default=None, help="limite la recherche a un document indexe (ex: 3M_2018_10K)")
    a.add_argument("--pdf", default=None, help="exporte le rapport (config E) en PDF")
    sub.add_parser("stats")
    args = ap.parse_args()

    if args.cmd == "inspect":
        from .evaluation import financebench as fb

        print(json.dumps(fb.inspect(fb.load()), indent=2, ensure_ascii=False))
    elif args.cmd == "fetch":
        from .evaluation import financebench as fb

        rows = fb.load()
        dev, test = fb.split(rows)
        sel = {"dev": dev, "test": test, "all": rows}[args.split]
        names = sorted({r["doc_name"] for r in sel})[: args.max_docs or None]
        print(f"Telechargement de {len(names)} PDF depuis GitHub (patronus-ai/financebench)...")
        fb.download_pdfs(names)
    elif args.cmd == "ingest":
        from tqdm import tqdm

        from .config import settings
        from .services import ingest_pdf

        pdfs = sorted(Path(args.dir or settings.raw_pdfs).glob("*.pdf"))
        total = 0
        for p in tqdm(pdfs, desc="ingestion"):
            total += ingest_pdf(p, parser=args.parser)
        print(f"{total} nouveaux chunks indexes ({len(pdfs)} PDF).")
    elif args.cmd == "ask":
        from .services import analyze

        scope = {"doc_name": args.doc} if args.doc else None
        res, usage = analyze(args.question, scope, args.config, retriever_mode=args.retriever_mode)
        print(res["answer"])
        prof = usage.pop("profile", None)
        print("\nUsage:", usage)
        if prof:
            from .tools.profiling import PROFILE

            print("\nProfil par etape (inclusif ; wall=%.2fs):" % usage.get("wall_s", 0.0))
            print(PROFILE.summary(usage.get("wall_s")))
        if args.pdf and res.get("report"):
            from .reporting.pdf import report_to_pdf

            Path(args.pdf).write_bytes(report_to_pdf(res["report"]))
            print("PDF ecrit:", args.pdf)
    elif args.cmd == "stats":
        from .services import get_corpus

        docs = get_corpus().docs()
        for d in docs.values():
            print(f"{d['doc_name']:<40} {d['company']:<22} FY{d['fiscal_year']}  {d['n_chunks']} chunks")
        print(f"\n{len(docs)} documents, {sum(d['n_chunks'] for d in docs.values())} chunks")


if __name__ == "__main__":
    main()
