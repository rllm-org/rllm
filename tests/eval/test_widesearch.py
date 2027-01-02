"""Tests for WideSearch markdown table parsing and key matching."""

from __future__ import annotations

from rllm.eval.reward_fns.widesearch import _keys_match, _parse_markdown_table, evaluate
from rllm.types import Episode, Task


class TestParseMarkdownTable:
    def test_standard_table_with_outer_pipes(self):
        text = """
        | Country | Capital |
        | --- | --- |
        | France | Paris |
        | Japan | Tokyo |
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == ["Country", "Capital"]
        assert rows == [
            {"Country": "France", "Capital": "Paris"},
            {"Country": "Japan", "Capital": "Tokyo"},
        ]

    def test_table_without_outer_pipes_and_alignment_colons(self):
        text = """
        Country | Capital
        :--- | ---:
        France | Paris
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == ["Country", "Capital"]
        assert rows == [{"Country": "France", "Capital": "Paris"}]

    def test_ignores_prose_pipes_before_and_after_table(self):
        text = """
        Note: choose A | B from the table below:

        | Country | Capital |
        | --- | --- |
        | France | Paris |

        Source: Encyclopedia | 2026
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == ["Country", "Capital"]
        assert rows == [{"Country": "France", "Capital": "Paris"}]

    def test_rejects_plain_prose_with_pipes_and_no_separator(self):
        text = """
        Choose option A | option B
        Or choose option C | option D
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == []
        assert rows == []

    def test_rejects_colon_only_separator_and_mismatched_column_count(self):
        colon_only = """
        | Country | Capital |
        | : | : |
        | France | Paris |
        """
        assert _parse_markdown_table(colon_only) == ([], [])

        mismatched = """
        | Country | Capital |
        | --- |
        | France | Paris |
        """
        assert _parse_markdown_table(mismatched) == ([], [])

    def test_preserves_escaped_pipes_and_skips_blank_rows(self):
        text = """
        | Expression | Value |
        | --- | --- |
        | A \\| B | 1 |
        | | |
        | C | 2 |
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == ["Expression", "Value"]
        assert rows == [
            {"Expression": "A | B", "Value": "1"},
            {"Expression": "C", "Value": "2"},
        ]

    def test_prefers_last_non_empty_valid_table(self):
        text = """
        | Step | Status |
        | --- | --- |
        | 1 | Done |

        Final results:

        | Country | Capital |
        | --- | --- |
        | France | Paris |
        """
        headers, rows = _parse_markdown_table(text)
        assert headers == ["Country", "Capital"]
        assert rows == [{"Country": "France", "Capital": "Paris"}]


class TestKeysMatch:
    def test_empty_pred_key_does_not_match(self):
        assert _keys_match({"Country": ""}, {"Country": "Japan"}, ["Country"]) is False
        assert _keys_match({"Country": "   "}, {"Country": "Japan"}, ["Country"]) is False
        assert _keys_match({"Country": None}, {"Country": "Japan"}, ["Country"]) is False

    def test_all_empty_keys_do_not_match(self):
        assert _keys_match({"Country": ""}, {"Country": ""}, ["Country"]) is False
        assert _keys_match({"Country": "", "Year": ""}, {"Country": "", "Year": ""}, ["Country", "Year"]) is False
        assert _keys_match({"Country": "Japan"}, {"Country": "Japan"}, []) is False

    def test_multi_key_rejects_partially_missing_pred_key(self):
        assert _keys_match({"Country": "France", "Year": ""}, {"Country": "France", "Year": "2024"}, ["Country", "Year"]) is False
        assert _keys_match({"Country": "France", "Year": "2024"}, {"Country": "France", "Year": ""}, ["Country", "Year"]) is False
        assert _keys_match({"Country": "France", "Year": "2024"}, {"Country": "France", "Year": "2024"}, ["Country", "Year"]) is True
        assert _keys_match({"Country": "France", "Year": ""}, {"Country": "France", "Year": ""}, ["Country", "Year"]) is True


class TestEvaluateEndToEnd:
    def test_prose_pipes_do_not_corrupt_perfect_table_reward(self):
        task = Task(
            id="ws-1",
            instruction="List country and capital",
            metadata={
                "evaluation": {
                    "columns": ["Country", "Capital"],
                    "rows": [{"Country": "France", "Capital": "Paris"}],
                }
            },
        )
        answer = """
        Here is the comparison (A | B):

        | Country | Capital |
        | --- | --- |
        | France | Paris |

        Note: verified | complete
        """
        out = evaluate(task, Episode(artifacts={"answer": answer}))
        assert out.is_correct is True
        assert out.reward == 1.0

    def test_empty_key_row_does_not_steal_gold_match(self):
        task = Task(
            id="ws-2",
            instruction="List country and capital",
            metadata={
                "evaluation": {
                    "columns": ["Country", "Capital"],
                    "rows": [{"Country": "France", "Capital": "Paris"}],
                }
            },
        )
        answer = """
        | Country | Capital |
        | --- | --- |
        | | Paris |
        """
        out = evaluate(task, Episode(artifacts={"answer": answer}))
        assert out.is_correct is False
        assert out.reward == 0.0
