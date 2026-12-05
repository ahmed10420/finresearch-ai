from finresearch.ingestion.chunker import chunk_page, detect_section, split_blocks

META = {"doc_name": "ACME_2022_10K", "company": "ACME", "fiscal_year": 2022, "doc_type": "10K"}
PAGE = """CONSOLIDATED BALANCE SHEETS
Some intro text that explains the statement and is long enough to be kept as a chunk.

| Item | 2022 | 2021 |
| --- | --- | --- |
| Total assets | 5,000 | 4,500 |

Trailing note text that is also long enough to be a chunk of its own."""


def test_blocks_separate_tables_from_text():
    kinds = [k for k, _ in split_blocks(PAGE)]
    assert kinds == ["text", "table", "text"]


def test_table_kept_whole_with_metadata():
    chunks = chunk_page(META, 12, PAGE)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1 and "Total assets | 5,000" in tables[0].text
    assert tables[0].page == 12 and tables[0].display_page == 13 and tables[0].section == "balance sheet"
    assert "ACME" in tables[0].contextual() and "p.13" in tables[0].contextual()


def test_long_text_split_with_overlap():
    long = "word " * 1000
    chunks = chunk_page(META, 0, long, max_chars=500, overlap=50)
    assert len(chunks) > 5 and all(len(c.text) <= 500 for c in chunks)


def test_section_detection():
    assert detect_section("Consolidated Statements of Cash Flows") == "cash flow statement"
    assert detect_section("random") == ""


def test_layout_parser_rebuilds_financial_table_rows():
    """Non-regression : PyMuPDF brut donne une cellule par ligne ('$ / 5,363 / $ / 4,869')."""
    from finresearch.ingestion.parser import layout_to_markdown

    lines = [["(Millions)", "2018", "2017"], ["Cash", "Flows", "from", "Operating", "Activities"],
             ["Net", "income", "$", "5,363", "$", "4,869"], ["Pension", "contributions", "(370)", "(967)"],
             ["Some", "narrative", "sentence", "that", "is", "plain", "text."]]
    md = layout_to_markdown(lines)
    assert "| Net income | 5,363 | 4,869 |" in md and "| Pension contributions | (370) | (967) |" in md
    assert "Some narrative sentence that is plain text." in md and "$" not in md
    kinds = [k for k, _ in split_blocks(md)]
    assert "table" in kinds
