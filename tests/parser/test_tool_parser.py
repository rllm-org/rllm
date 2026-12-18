import pytest

from rllm.parser import QwenToolParser, R1ToolParser
from rllm.tools.tool_base import ToolCall


class TestQwenToolParser:
    @pytest.fixture
    def parser(self):
        return QwenToolParser()

    def test_empty_response(self, parser):
        """Test parsing empty response."""
        result = parser.parse("")
        assert len(result) == 0

    def test_no_tool_calls(self, parser):
        """Test response with no tool calls."""
        response = "This is a normal response without any tool calls."
        result = parser.parse(response)
        assert len(result) == 0

    def test_single_valid_tool_call(self, parser):
        """Test parsing a single valid tool call."""
        response = """
        <tool_call>{"name": "search_weather", "arguments": {"location": "New York", "unit": "celsius"}}</tool_call>
        """
        result = parser.parse(response)
        assert len(result) == 1
        assert isinstance(result[0], ToolCall)
        assert result[0].name == "search_weather"
        assert result[0].arguments == {"location": "New York", "unit": "celsius"}

    def test_multiple_valid_tool_calls(self, parser):
        """Test parsing multiple valid tool calls."""
        response = """
        <tool_call>{"name": "search_weather", "arguments": {"location": "New York"}}</tool_call>
        <tool_call>{"name": "search_restaurants", "arguments": {"location": "New York", "cuisine": "Italian"}}</tool_call>
        """
        result = parser.parse(response)
        assert len(result) == 2
        assert result[0].name == "search_weather"
        assert result[1].name == "search_restaurants"

    def test_invalid_json_tool_call(self, parser):
        """Test parsing tool call with invalid JSON."""
        response = """
        <tool_call>{"name": "search_weather", "arguments": {invalid json}}</tool_call>
        """
        result = parser.parse(response)
        assert len(result) == 0

    def test_missing_tool_call_end(self, parser):
        """Test parsing tool call with missing end tag."""
        response = """
        <tool_call>{"name": "search_weather", "arguments": {"location": "New York"}}
        """
        result = parser.parse(response)
        assert len(result) == 0

    def test_call_without_arguments_defaults_to_empty_dict(self, parser):
        """A call to a parameterless tool may omit "arguments"; it must not raise."""
        result = parser.parse('<tool_call>\n{"name": "finish"}\n</tool_call>')
        assert result == [ToolCall(name="finish", arguments={})]

        result = parser.parse('<tool_call>{"name": "finish", "arguments": null}</tool_call>')
        assert result == [ToolCall(name="finish", arguments={})]

    def test_arguments_as_json_string_are_decoded(self, parser):
        result = parser.parse('<tool_call>{"name": "search", "arguments": "{\\"q\\": \\"rllm\\"}"}</tool_call>')
        assert result == [ToolCall(name="search", arguments={"q": "rllm"})]

    @pytest.mark.parametrize(
        "block",
        [
            '{"function": "search", "arguments": {}}',  # no "name"
            '{"name": 3, "arguments": {}}',  # non-string name
            '[{"name": "search", "arguments": {}}]',  # JSON array, not an object
            '"search"',  # bare JSON string
            '{"name": "search", "arguments": [1, 2]}',  # non-object arguments
            '{"name": "search", "arguments": "not json"}',  # undecodable string arguments
        ],
    )
    def test_malformed_call_is_skipped_not_raised(self, parser, block):
        response = f'<tool_call>{block}</tool_call>\n<tool_call>{{"name": "ok", "arguments": {{"x": 1}}}}</tool_call>'
        result = parser.parse(response)
        assert result == [ToolCall(name="ok", arguments={"x": 1})]

    def test_valid_calls_after_a_malformed_one_are_kept(self, parser):
        response = (
            '<tool_call>{"name": "a", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "b"}</tool_call>\n'
            '<tool_call>{"oops": 1}</tool_call>\n'
            '<tool_call>{"name": "c", "arguments": {"k": "v"}}</tool_call>'
        )
        result = parser.parse(response)
        assert [tc.name for tc in result] == ["a", "b", "c"]
        assert result[2].arguments == {"k": "v"}

    def test_stray_closing_tag_before_call(self, parser):
        response = 'I will not use </tool_call> here.\n<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
        result = parser.parse(response)
        assert result == [ToolCall(name="a", arguments={"x": 1})]

    def test_parse_completion_does_not_raise_on_call_without_arguments(self):
        """End to end through QwenChatTemplateParser.parse_completion, which every rollout engine calls."""
        from rllm.parser import QwenChatTemplateParser

        class _StubTokenizer:
            bos_token = None
            eos_token = "<|im_end|>"
            name_or_path = "Qwen/stub"

            def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False, **kwargs):
                text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
                return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

            def decode(self, ids, skip_special_tokens=False):
                return ids  # the "ids" below are already text

        chat_parser = QwenChatTemplateParser(_StubTokenizer())
        completion = '<think>\ndone\n</think>\n\n<tool_call>\n{"name": "finish"}\n</tool_call><|im_end|>'
        parsed = chat_parser.parse_completion(completion)
        assert parsed["reasoning"] == "done"
        assert parsed["tool_calls"] == [ToolCall(name="finish", arguments={})]

    def test_get_tool_prompt(self, parser):
        """Test tool prompt generation."""
        tools_schema = """
        {
            "name": "search_weather",
            "description": "Search for weather information",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"}
                }
            }
        }
        """
        prompt = parser.get_tool_prompt(tools_schema)
        assert "<tools>" in prompt
        assert tools_schema in prompt
        assert "<tool_call>" in prompt


class TestR1ToolParser:
    @pytest.fixture
    def parser(self):
        return R1ToolParser()

    def test_empty_response(self, parser):
        """Test parsing empty response."""
        result = parser.parse("")
        assert len(result) == 0

    def test_no_tool_calls(self, parser):
        """Test response with no tool calls."""
        response = "This is a normal response without any tool calls."
        result = parser.parse(response)
        assert len(result) == 0

    def test_single_valid_tool_call(self, parser):
        """Test parsing a single valid tool call."""
        response = f"""
        {parser.tool_call_begin}function{parser.tool_sep}search_weather
        ```json
        {{"location": "New York", "unit": "celsius"}}
        ```
        {parser.tool_call_end}
        """
        result = parser.parse(response)
        assert len(result) == 1
        assert isinstance(result[0], ToolCall)
        assert result[0].name == "search_weather"
        assert result[0].arguments == {"location": "New York", "unit": "celsius"}

    def test_multiple_valid_tool_calls(self, parser):
        """Test parsing multiple valid tool calls."""
        response = f"""
        {parser.tool_call_begin}function{parser.tool_sep}search_weather
        ```json
        {{"location": "New York"}}
        ```
        {parser.tool_call_end}
        {parser.tool_call_begin}function{parser.tool_sep}search_restaurants
        ```json
        {{"location": "New York", "cuisine": "Italian"}}
        ```
        {parser.tool_call_end}
        """
        result = parser.parse(response)
        assert len(result) == 2
        assert result[0].name == "search_weather"
        assert result[1].name == "search_restaurants"

    def test_invalid_json_tool_call(self, parser):
        """Test parsing tool call with invalid JSON."""
        response = f"""
        {parser.tool_call_begin}function{parser.tool_sep}search_weather
        ```json
        {{"location": "New York", invalid json}}
        ```
        {parser.tool_call_end}
        """
        result = parser.parse(response)
        assert len(result) == 0

    def test_missing_tool_call_end(self, parser):
        """Test parsing tool call with missing end tag."""
        response = f"""
        {parser.tool_call_begin}function{parser.tool_sep}search_weather
        ```json
        {{"location": "New York"}}
        ```
        """
        result = parser.parse(response)
        assert len(result) == 0

    def test_missing_function_prefix(self, parser):
        """Test parsing tool call with missing function prefix."""
        response = f"""
        {parser.tool_call_begin}search_weather
        ```json
        {{"location": "New York"}}
        ```
        {parser.tool_call_end}
        """
        result = parser.parse(response)
        assert len(result) == 0

    def test_missing_json_block(self, parser):
        """Test parsing tool call with missing JSON block."""
        response = f"""
        {parser.tool_call_begin}function{parser.tool_sep}search_weather
        {parser.tool_call_end}
        """
        result = parser.parse(response)
        assert len(result) == 0
