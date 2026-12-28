import pytest

from rllm.rewards.math_utils import utils


@pytest.mark.parametrize(
    "expr",
    [
        "(1).\u217e\u2170ff('')",
        "x_1",
        "1 . real",
        "a[0]",
        "'x'",
        "a\\b",
    ],
)
def test_should_allow_eval_rejects_unsafe_syntax(expr: str):
    assert utils.should_allow_eval(expr) is False


@pytest.mark.parametrize(
    "expr",
    [
        "(1/2)-(0.5)",
        "(sqrt(2))-(2**0.5)",
        "(x+1.25)-(1.25+x)",
        "(2*x)-(2*x)",
    ],
)
def test_should_allow_eval_allows_arithmetic(expr: str):
    assert utils.should_allow_eval(expr) is True


def test_sympy_comparison_skips_rejected_expression(monkeypatch: pytest.MonkeyPatch):
    parsed = []

    def fail_parse(expr: str):
        parsed.append(expr)
        raise AssertionError(f"unsafe expression reached parser: {expr}")

    monkeypatch.setattr(utils, "_sympy_parse", fail_parse)
    payload = "(1).\u217e\u2170ff('')"

    assert utils.are_equal_under_sympy("1/2", payload) is False
    assert parsed == []


def test_sympy_comparison_still_evaluates_safe_expressions():
    assert utils.are_equal_under_sympy("1/2", "0.5") is True
    assert utils.are_equal_under_sympy("x+1.25", "1.25+x") is True


def test_sympy_parse_does_not_expose_python_builtins():
    with pytest.raises((TypeError, AttributeError, ValueError, SyntaxError)):
        utils._sympy_parse("__import__('os')")
