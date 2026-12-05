"""Parsing PDF et HTML SEC EDGAR vers Markdown (texte et tableaux)."""
from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

from ..config import settings


def _open_pymupdf(path):
    try:
        import pymupdf
    except ImportError:  # anciennes versions
        import fitz as pymupdf
    return pymupdf.open(str(path))


_NUM = re.compile(r"^\(?-?\$?\d[\d,]*(?:\.\d+)?\)?%?$|^[\u2014\u2013-]$")


def _page_lines(page) -> list[list[str]]:
    """Reconstruit les lignes visuelles d'une page a partir des coordonnees des mots (y proche, tri par x)."""
    words = page.get_text("words")  # (x0, y0, x1, y1, mot, bloc, ligne, n)
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines: list[list[tuple]] = []
    cur_y = None
    for w in words:
        ym = (w[1] + w[3]) / 2
        if cur_y is None or abs(ym - cur_y) > 3.0:
            lines.append([])
            cur_y = ym
        lines[-1].append(w)
    return [[w[4] for w in sorted(ln, key=lambda w: w[0])] for ln in lines]


def _split_row(tokens: list[str]) -> tuple[str, list[str]]:
    """'Net sales $ 32,136 $ 31,657' -> ('Net sales', ['32,136', '31,657']) ; cellules numeriques en fin de ligne."""
    toks = [t for t in tokens if t != "$"]
    i = len(toks)
    while i > 0 and _NUM.match(toks[i - 1]):
        i -= 1
    return " ".join(toks[:i]), toks[i:]


def layout_to_markdown(lines: list[list[str]]) -> str:
    """Texte + tableaux Markdown : une ligne ayant >= 2 cellules numeriques finales est une ligne de tableau ;
    les series de lignes de tableau (lacunes <= 2 lignes de libelles) forment un tableau."""
    parsed = [_split_row(ln) for ln in lines]
    is_row = [len(cells) >= 2 for _, cells in parsed]
    in_table = list(is_row)
    n = len(lines)
    for i in range(n):  # comble les petites lacunes (libelles de sous-sections) entre deux lignes de tableau
        if not is_row[i]:
            j = i
            while j > 0 and j > i - 3 and not is_row[j - 1] and not in_table[j - 1]:
                j -= 1
            before = any(is_row[k] for k in range(max(0, i - 2), i))
            after = any(is_row[k] for k in range(i + 1, min(n, i + 3)))
            if before and after and len(parsed[i][0]) < 90:
                in_table[i] = True
    out: list[str] = []
    run: list[str] = []

    def flush():
        nonlocal run
        if len(run) >= 3:
            out.append("\n" + "\n".join(run) + "\n")
        else:  # trop court pour etre un tableau : on le garde comme texte
            out.extend(r.strip("| ").replace(" | ", " ") for r in run)
        run = []

    for ln, (label, cells), tab in zip(lines, parsed, in_table):
        if tab:
            run.append("| " + " | ".join([label or " "] + cells) + " |")
        else:
            flush()
            out.append(" ".join(ln))
    flush()
    return "\n".join(out)


def parse_pymupdf(path: Path) -> list[dict]:
    doc = _open_pymupdf(path)
    return [{"page": i, "markdown": layout_to_markdown(_page_lines(page))} for i, page in enumerate(doc)]


def parse_docling(path: Path) -> list[dict]:
    from docling.document_converter import DocumentConverter  # import tardif (lourd)

    doc = DocumentConverter().convert(str(path)).document
    pages = []
    for pno in sorted(doc.pages):  # numerotation Docling : a partir de 1
        pages.append({"page": pno - 1, "markdown": doc.export_to_markdown(page_no=pno)})
    return pages


def parse_pdf(path: Path, parser: str | None = None, use_cache: bool = True) -> list[dict]:
    """Retourne [{'page': index0, 'markdown': str}], avec cache JSON dans data/parsed/."""
    parser = parser or settings.pdf_parser
    path = Path(path)
    cache = settings.parsed_dir / f"{path.stem}.{parser}.pages.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text())
    pages = parse_docling(path) if parser == "docling" else parse_pymupdf(path)
    cache.write_text(json.dumps(pages))
    return pages


# HTML SEC EDGAR : un document HTML n'a pas de pages physiques.
# La valeur "page": 0 est un indice logique, PAS un numero de page PDF.

def _html_table_to_markdown(table) -> str:
    """Convertit les cellules d'un tableau HTML en lignes Markdown."""
    rows = []
    for tr in table.find_all("tr"):
        # Ignore les lignes de tableaux imbriques, pour eviter les doublons.
        if tr.find_parent("table") is not table:
            continue
        cells = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            value = " ".join(cell.stripped_strings)
            value = re.sub(r"\s+", " ", value).replace("|", r"\|")
            cells.append(value)
        if cells and any(cell.strip() for cell in cells):
            rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def parse_html(path: Path, use_cache: bool = True) -> list[dict]:
    """Extrait le texte et les tableaux d'un rapport SEC HTML.

    Format compatible avec le chunker existant :
    [{"page": 0, "markdown": "..."}].
    Les rapports HTML n'ont pas de pagination physique fiable.
    """
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    path = Path(path)
    if path.suffix.lower() not in {".html", ".htm"}:
        raise ValueError(f"Fichier HTML attendu : {path}")
    if not path.is_file():
        raise FileNotFoundError(path)

    cache_dir = settings.parsed_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Evite les collisions entre AAPL_2024 et MSFT_2024, ou des chemins homonymes.
    cache_id = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    cache = cache_dir / f"{path.stem}.{cache_id}.html.v2.pages.json"
    if use_cache and cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text(encoding="utf-8"))

    # SEC inline XBRL contient des balises techniques et des valeurs visibles.
    # L'avertissement XMLParsedAsHTMLWarning est attendu pour certains depots iXBRL.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(path.read_bytes(), "lxml")

    # Les metadonnees cachees n'appartiennent pas au texte visible du rapport.
    # IMPORTANT : ne pas supprimer ix:nonfraction / ix:nonnumeric :
    # ils contiennent les valeurs financieres affichees dans les tableaux.
    remove_names = {
        "head", "script", "style", "noscript", "svg",
        "ix:header", "ix:hidden", "ix:references", "ix:resources",
    }
    for tag in list(soup.find_all(True)):
        if tag.name and tag.name.lower() in remove_names:
            tag.decompose()

    # Retirer les enveloppes inline XBRL visibles, tout en gardant leur texte.
    for tag in list(soup.find_all(True)):
        if tag.parent is not None and tag.name and tag.name.lower().startswith("ix:"):
            tag.unwrap()

    root = soup.body or soup
    parts = []
    block_tags = {"div", "p", "table", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
    for tag in root.find_all(["div", "p", "table", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        # L'HTML des depots contient beaucoup de blocs imbriques.
        if tag.find_parent("table") and tag.name != "table":
            continue
        if tag.name != "table" and tag.find_parent(["p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
            continue
        if tag.name == "div" and tag.find(block_tags):
            continue
        if tag.name == "table":
            if tag.find_parent("table"):
                continue
            block = _html_table_to_markdown(tag)
        else:
            block = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
            if tag.name.startswith("h") and tag.name[1:].isdigit():
                block = "#" * min(int(tag.name[1]), 6) + " " + block
        if block:
            parts.append(block)

    if not parts:
        raise ValueError(f"Aucun texte exploitable trouve dans {path}")
    pages = [{"page": 0, "markdown": "\n\n".join(parts)}]
    cache.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    return pages


def parse_document(path: Path, parser: str | None = None, use_cache: bool = True) -> list[dict]:
    """Route HTML vers parse_html, PDF vers le parser PDF existant."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".htm", ".html"}:
        return parse_html(path, use_cache=use_cache)
    if suffix == ".pdf":
        return parse_pdf(path, parser=parser, use_cache=use_cache)
    raise ValueError(f"Format non pris en charge : {suffix}")
