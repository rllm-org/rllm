"""Regression, equivalence, and concurrency tests for rllm.rewards.math_utils.utils."""

from __future__ import annotations

import importlib
import sys
import threading
import types

import pytest

from rllm.rewards.math_utils import utils


@pytest.fixture
def real_pylatexenc(monkeypatch):
    """Restore real pylatexenc.latex2text when tests/conftest.py installs a stub."""
    if not isinstance(utils.latex2text, types.ModuleType):
        try:
            real_l2t = importlib.import_module("pylatexenc.latex2text")
            real_lw = importlib.import_module("pylatexenc.latexwalker")
        except ImportError:
            pytest.skip("pylatexenc is not installed")
        monkeypatch.setattr(utils, "latex2text", real_l2t)
        monkeypatch.setattr(utils, "latexwalker", real_lw)
        monkeypatch.setattr(utils, "_LATEX_RESOURCES", None)
        if "pylatexenc" in sys.modules:
            monkeypatch.setattr(sys.modules["pylatexenc"], "latex2text", real_l2t, raising=False)


class TestStripProperlyFormattedCommas:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("", ""),
            ("1234", "1234"),
            ("1,000", "1000"),
            ("1,234,567", "1234567"),
            ("1,234,567,890", "1234567890"),
            ("1,000,000,000", "1000000000"),
            ("-1,234,567,890", "-1234567890"),
            ("(1,000,000, 2,000,000)", "(1000000, 2000000)"),
            ("1,234,56", "1234,56"),
            ("1,234,5678", "1234,5678"),
            ("1,234,567,89", "1234567,89"),
            ("1,23,456", "1,23456"),
        ],
    )
    def test_thousands_commas(self, raw: str, expected: str):
        assert utils._strip_properly_formatted_commas(raw) == expected

    def test_billion_scale_integer_normalized(self):
        assert utils._str_is_int("1,000,000,000") is True
        assert utils._normalize("1,234,567,890") == "1234567890"
        assert utils.split_tuple("(1,000,000, 2,000,000)") == ["1000000", "2000000"]


class TestMathdNormalizeAndStripString:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, None),
            ("", ""),
            ("   ", ""),
            (r"\frac12", r"\frac{1}{2}"),
            (r"\frac1{72}", r"\frac{1}{72}"),
            (r"\frac{1}2", r"\frac{1}2"),
            (r"\frac{1}{2} + \frac34", r"\frac{1}{2}+\frac{3}{4}"),
            (r"\dfrac{3}{4}", r"\frac{3}{4}"),
            (r"\tfrac{5}{6}", r"\frac{5}{6}"),
            (r"3\sqrt2 + 4\sqrt{5}", r"3\sqrt{2}+4\sqrt{5}"),
            ("0.5", r"\frac{1}{2}"),
            ("3/4", r"\frac{3}{4}"),
            ("-5/6", r"\frac{-5}{6}"),
            ("1/2/3", "1/2/3"),
            (".5", r"\frac{1}{2}"),
            ("{.5}", "{0.5}"),
            ("x = 5", "5"),
            ("k = 42", "42"),
            ("a = b = c", "a=b=c"),
            (r"\text{ 42 meters}", "42meters"),
            (r"\text{hello world}", "helloworld"),
            (r"\left( \frac{1}{2} \right)^{\circ}", r"(\frac{1}{2})"),
            (r"50\%", "50"),
            (r"\$100", "100"),
            (r"\frac", r"\frac"),  # malformed trailing \frac falls back cleanly
            (r"\sqrt", r"\sqrt"),  # malformed trailing \sqrt falls back cleanly
        ],
    )
    def test_mathd_normalize_cases(self, raw, expected):
        assert utils.mathd_normalize_answer(raw) == expected

    def test_multiple_text_unit_blocks_preserved_by_fallback(self):
        # Two "\text{ " markers trigger assertion in _remove_right_units, caught by mathd_normalize_answer
        raw = r"10\text{ m} + 5\text{ s}"
        assert utils.mathd_normalize_answer(raw) == raw


class TestParseLatexAndNormalize:
    @pytest.mark.parametrize(
        ("raw", "expected_latex", "expected_norm"),
        [
            (r"\frac{1}{2}", "1/2", "1/2"),
            (r"\dfrac{6}{8}", "6/8", "6/8"),
            (r"\tfrac{5}{9}", "5/9", "5/9"),
            (r"3\sqrt2 + \frac12", "3sqrt(2) +  1/2", "3sqrt(2)+1/2"),
            (r"\frac{\frac{1}{2}}{3}", "1/2/3", "1/2/3"),
            (r"\frac{1}{2}\sqrt{3}", "1/2sqrt(3)", "1/2sqrt(3)"),
            (r"\sqrt{2} + \pi", "sqrt(2) + pi", "sqrt(2)+pi"),
            (r"\pi \frac{1}{2}", "pi1/2", "pi1/2"),
            (r"2\pi + \infty", "2pi+ inf", "2pi+inf"),
            (r"A \cup B", "A UB", "aub"),
            (r"3 \times 4 - 2 \cdot 5", "3 *4 - 2 *5", "3*4-2*5"),
            (r"\frac\pi2", "pi/2", "pi/2"),
            (r"\left( \frac{1}{2} \right)^{\circ}", "(  1/2 )^∘", "(1/2)^∘"),
            (r"\sqrt[3]{8}", "sqrt(8)", "sqrt(8)"),
            (r"1 -- 2", "1 – 2", "1--2"),
            (r"5\% + \$3", "5% + $3", "5+3"),
            ("daysweek0=2inchesmilessdays", "daysweek0=2inchesmilessdays", "0=2"),
            (r"\text{42 meters}", "42 meters", "42"),
            (r"7 3/4", "7 3/4", "7+3/4"),
        ],
    )
    def test_parse_latex_and_normalize(self, real_pylatexenc, raw: str, expected_latex: str, expected_norm: str):
        assert utils._parse_latex(raw) == expected_latex
        assert utils._normalize(raw) == expected_norm

    def test_parse_latex_passthrough_without_backslash(self):
        assert utils._parse_latex("daysweek0=2inchesmilessdays") == "daysweek0=2inchesmilessdays"

    def test_parse_latex_without_latexwalker_falls_back_to_latex2text(self, monkeypatch):
        class _FakeConverter:
            def latex_to_text(self, expr: str) -> str:
                return expr.replace("\\alpha", "a")

        class _FakeLatex2Text:
            def LatexNodes2Text(self):
                return _FakeConverter()

        monkeypatch.setattr(utils, "latex2text", _FakeLatex2Text())
        monkeypatch.setattr(utils, "latexwalker", None)
        monkeypatch.setattr(utils, "_LATEX_RESOURCES", None)
        assert utils._parse_latex(r"\alpha + \frac{1}{2}") == r"a +  \frac{1}{2}"

    def test_concurrent_parse_latex_thread_safety(self, real_pylatexenc):
        exprs = [
            r"\frac{1}{2} + \frac{3}{4}",
            r"\frac{\frac{1}{2}}{3} + \sqrt{2}",
            r"\left( x + \frac{1}{2} \right)^2",
            r"\pi \cdot r^2 + \infty",
            r"3 \times 4 - 2 \cdot 5",
        ]
        expected = [utils._parse_latex(e) for e in exprs]
        errors: list[Exception] = []

        def worker():
            try:
                for _ in range(50):
                    for e, exp in zip(exprs, expected, strict=True):
                        assert utils._parse_latex(e) == exp
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors


class TestBoxExtractionAndTuples:
    @pytest.mark.parametrize(
        ("text", "expected_boxed", "expected_inner"),
        [
            (r"no box here", None, None),
            (r"answer is \boxed{42}", r"\boxed{42}", "42"),
            (r"first \boxed{1} then \boxed{\frac{1}{2}}", r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
            (r"answer is \fbox{7}", r"\fbox{7}", None),
            (r"unclosed \boxed{42", None, None),
            (r"malformed \boxed}{a}", None, None),
            (r"empty \boxed{}", r"\boxed{}", ""),
        ],
    )
    def test_boxed_extraction(self, text: str, expected_boxed, expected_inner):
        assert utils.last_boxed_only_string(text) == expected_boxed
        assert utils.extract_boxed_answer(text) == expected_inner

    def test_remove_boxed_handles_none_and_non_strings(self):
        assert utils.remove_boxed(None) is None
        assert utils.remove_boxed("") is None
        assert utils.remove_boxed(r"\boxed{") is None
        assert utils.remove_boxed(r"\boxed{}") == ""
        assert utils.remove_boxed(r"\boxed{42}") == "42"

    @pytest.mark.parametrize(
        ("passage", "expected"),
        [
            (r"step <|begin_of_box|>42<|end_of_box|> done", "42"),
            (r"<|begin_of_box|>first<|end_of_box|> mid <|begin_of_box|>second<|end_of_box|>", "second"),
            (r"<|begin_of_box|>a<|begin_of_box|>b<|end_of_box|>", "a<|begin_of_box|>b"),
            (r"<|end_of_box|><|begin_of_box|>\fbox<|end_of_box|> a<|end_of_box|>1<|begin_of_box|>", r"\fbox"),
            (r"unmatched <|begin_of_box|> 12", None),
            (r"fallback \boxed{99}", "99"),
        ],
    )
    def test_extract_answer_box_tags(self, passage: str, expected):
        assert utils.extract_answer(passage) == expected

    def test_split_tuple_and_unknown_letters(self):
        assert utils.split_tuple("") == []
        assert utils.split_tuple("42") == ["42"]
        assert utils.split_tuple("(1, 2, 3)") == ["1", "2", "3"]
        assert utils.split_tuple("[1,000, 2,000]") == ["1000", "2000"]
        assert utils.count_unknown_letters_in_expr(r"\frac{1}{2} + \sqrt{x} + y") == 2
