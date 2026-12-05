import pytest

from finresearch.tools.financial_calc import (CalcError, FORMULAS, evaluate, program_variables, resolve_computation,
                                              run_program, to_base, to_float)


def test_finqa_style_program():
    assert evaluate("subtract(5829, 5735), divide(#0, 5735)") == pytest.approx(0.016390584)


def test_named_formulas():
    v = dict(net_income=150.2, revenue=1200.5, current_assets=100, inventory=20, current_liabilities=40)
    assert evaluate(FORMULAS["net_margin"][0], v) == pytest.approx(12.511, abs=1e-3)
    assert evaluate(FORMULAS["quick_ratio"][0], v) == 2.0


def test_percent_change_negative_base():
    assert evaluate("pct_change(cur, prev)", {"cur": -50.0, "prev": -100.0}) == pytest.approx(50.0)


def test_cagr_program():
    _, prog, unit, meta = resolve_computation("cagr:revenue")
    out = evaluate(prog, {"end": 121.0, "start": 100.0, "n": 2.0})
    assert out == pytest.approx(10.0) and unit == "%" and meta["metric"] == "revenue"


def test_constants_and_percent_tokens():
    assert evaluate("multiply(5%, const_100)") == pytest.approx(5.0)
    assert evaluate("multiply(3, const_m1)") == -3.0


def test_greater():
    assert evaluate("greater(5, 3)") == "yes" and evaluate("greater(1, 3)") == "no"


@pytest.mark.parametrize("bad", ["divide(1, 0)", "eval(1, 2)", "add(1)", "", "__import__('os')", "add(1, 2) garbage"])
def test_rejects_unsafe_or_invalid(bad):
    with pytest.raises(CalcError):
        evaluate(bad)


def test_number_parsing_and_scales():
    assert to_float("(370)") == -370 and to_float("$5,363") == 5363 and to_float("12.5%") == 12.5
    assert to_base(5.0, "millions") == 5e6
    with pytest.raises(CalcError):
        to_base(1, "gazillions")


def test_program_variables_ignores_literals():
    assert program_variables("subtract(a, 5), divide(#0, const_100), multiply(#1, b)") == ["a", "b"]


def test_missing_variable_raises():
    with pytest.raises(CalcError):
        run_program("divide(a, b)", {"a": 1})
