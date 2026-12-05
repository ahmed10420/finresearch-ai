"""Politique numerique : unites, locales EN/FR, arrondi explicite, signes."""
import pytest

from finresearch.tools.numeric_policy import NumericFact, parse_mentions, round_consistent, sign_ok, local_direction, value_match

USD = lambda v: NumericFact("f", "Z", 2024, "revenue", "yoy_change:revenue", "change", v * 1e6, "USD", (1e6,))
PCT = lambda v: NumericFact("p", "Z", 2024, "revenue", "yoy_growth:revenue", "growth", v, "%", (1.0,))


def mention(text):
    return parse_mentions(text)[0]


@pytest.mark.parametrize("text,expected", [
    ("10,97 milliards", [10.97]), ("10,969 million", [10969.0, 10.969]), ("3 219 millions", [3219.0]),
    ("1.234,5 M", [1234.5]), ("$391,035 million", [391035.0]), ("46,21 %", [46.21]), ("(3 219) M", [3219.0]),
])
def test_locale_aware_parsing_fixes_french_decimals_and_space_grouping(text, expected):
    cands = [c for c, _ in mention(text).candidates]
    assert all(e in cands for e in expected) and len(parse_mentions(text)) == 1


def test_noise_is_not_treated_as_a_figure():
    assert parse_mentions("On September 28, 2024 (FY2024), per Item 1A and Note 7 of the 10-K [S1], three segments in 2023.") == []


@pytest.mark.parametrize("written,ok", [
    ("7,750 million", True), ("7750 M USD", True), ("7.75 billion", True), ("7,75 milliards", True), ("7.8 billion", True),   # arrondis corrects
    ("7,790 million", False), ("7.7 billion", False), ("8 billion", False), ("7,750 thousand", False), ("775 million", False),   # chiffres faux / mauvaise echelle
])
def test_unit_aware_value_match_with_explicit_rounding_policy(written, ok):
    assert value_match(USD(7750), mention(written)) is ok


def test_rounding_policy_is_standard_rounding_with_a_one_percent_floor():
    assert round_consistent(10.969, 10.97, 2) and round_consistent(10.969, 11.0, 0)
    assert not round_consistent(10.969, 10.96, 2)                 # troncature refusee
    assert not round_consistent(0.4184, 0.4, 1)                   # trop imprecis (> 1 %)
    assert round_consistent(0.4184, 0.42, 2)


@pytest.mark.parametrize("text,value,ok", [
    ("declined by 3,219 million", -3219, True), ("-3,219 million", -3219, True), ("fell 3,219 M", -3219, True),
    ("recul de 3 219 M", -3219, True), ("increased by 3,219 million", -3219, False), ("3,219 million", -3219, False),
    ("rose by 3,219 million", 3219, True), ("declined by 3,219 million", 3219, False), ("-3,219 million", 3219, False),
])
def test_sign_policy_uses_written_sign_or_local_direction_words(text, value, ok):
    m, f = mention(text), USD(value)
    assert sign_ok(f, m, local_direction(text, m))[0] is ok


def test_direction_words_are_local_to_their_clause():
    t = "Services rose by 10,969 million while products declined by 3,219 million"
    a, b = parse_mentions(t)
    assert local_direction(t, a) == 1 and local_direction(t, b) == -1


def test_percent_and_amount_are_not_interchangeable():
    assert value_match(PCT(20.05), mention("20.05%")) and not value_match(PCT(20.05), mention("20.05 million"))
    assert not value_match(USD(20.05), mention("20.05%"))
