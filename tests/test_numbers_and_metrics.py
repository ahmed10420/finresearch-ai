import pytest

from finresearch.evaluation.metrics import (faithfulness, hit_at_k, ndcg_at_k, numeric_correct, recall_at_k, mrr)
from finresearch.ingestion.docmeta import parse_doc_name
from finresearch.tools.numbers import extract_numbers, number_in_text


def test_number_in_text_exact_boundaries():
    t = "Purchases of PP&E (1,577) 2018 and 11,577 in 2017, rate 12.30%"
    assert number_in_text(1577, t)
    assert not number_in_text(577, t)        # pas de sous-chaine d'un nombre plus grand
    assert number_in_text(12.3, t)
    assert not number_in_text(0.5, "total 10 and 20")


def test_extract_numbers_skips_years_and_citations():
    assert extract_numbers("In 2022 revenue was $1,200.5 [S1] up 20.05%") == [1200.5, 20.05]


def test_numeric_correct_scale_and_tolerance():
    assert numeric_correct("Capex was $1,577 million [S1].", "$1577.00") is True
    assert numeric_correct("About 1.577 billion USD", "$1577.00") is True
    assert numeric_correct("Capex was 1,400", "$1577.00") is False
    assert numeric_correct("It is capital intensive", "Yes, capital intensive") is None  # question textuelle


def test_retrieval_metrics():
    gold = {("D", 3), ("D", 7)}
    ranked = [("D", 1), ("D", 3), ("D", 3), ("D", 9), ("D", 7)]
    assert recall_at_k(ranked, gold, 2) == 0.5 and recall_at_k(ranked, gold, 5) == 1.0
    assert hit_at_k(ranked, gold, 1) == 0.0 and mrr(ranked, gold) == 0.5
    assert 0 < ndcg_at_k(ranked, gold, 10) < 1
    assert ndcg_at_k([("D", 3), ("D", 7)], gold, 10) == pytest.approx(1.0)


def test_faithfulness_rewards_valid_citations_only():
    src = {"S1": {"text": "Net sales 1,200.5 1,000.0"}}
    assert faithfulness("Net sales were 1,200.5 million [S1].", src) == (1, 1)
    assert faithfulness("Net sales were 1,200.5 million.", src) == (0, 1)             # pas de citation
    assert faithfulness("Net sales were 1,999.5 million [S1].", src) == (0, 1)        # chiffre absent de la source
    assert faithfulness("Growth was 20.05% [S1].", src, derived=[20.05]) == (1, 1)    # calcul Python


def test_doc_name_parsing():
    assert parse_doc_name("3M_2018_10K") == {"company": "3M", "fiscal_year": 2018, "doc_type": "10K"}
    assert parse_doc_name("BESTBUY_2024Q2_10Q")["fiscal_year"] == 2024
    assert parse_doc_name("JOHNSON&JOHNSON_2022_10K")["company"] == "JOHNSON&JOHNSON"
