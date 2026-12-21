from transformers import AutoTokenizer

from rllm.parser import (
    ChatTemplateParser,
    DeepseekQwenChatTemplateParser,
    LlamaChatTemplateParser,
    QwenChatTemplateParser,
)
from rllm.parser.utils import PARSER_TEST_MESSAGES


def test_qwen_chat_template_parser():
    # Test with Qwen tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    parser = QwenChatTemplateParser(tokenizer)

    # Test equivalence check
    assert parser.verify_equivalence(PARSER_TEST_MESSAGES)

    # Test parsing with generation prompt
    result = parser.parse(PARSER_TEST_MESSAGES, add_generation_prompt=True)
    assert isinstance(result, str)
    assert len(result) > 0
    assert parser.assistant_token in result


def test_deepseek_qwen_chat_template_parser():
    # Test with Deepseek-Qwen tokenizer
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser = DeepseekQwenChatTemplateParser(tokenizer)

    # Test equivalence check
    assert parser.verify_equivalence(PARSER_TEST_MESSAGES)

    # Test basic parsing
    result = parser.parse(PARSER_TEST_MESSAGES)
    assert isinstance(result, str)
    assert len(result) > 0


def test_llama_chat_template_parser():
    # Use a public Llama model instead of gated Meta-Llama
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser = LlamaChatTemplateParser(tokenizer)

    # Test equivalence check
    assert parser.verify_equivalence(PARSER_TEST_MESSAGES)

    # Test basic parsing
    result = parser.parse(PARSER_TEST_MESSAGES)
    assert isinstance(result, str)
    assert len(result) > 0
    assert parser.assistant_token in result


def test_parser_factory():
    # Test Qwen model
    qwen_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    qwen_parser = ChatTemplateParser.get_parser(qwen_tokenizer)
    assert isinstance(qwen_parser, QwenChatTemplateParser)
    assert qwen_parser.verify_equivalence(PARSER_TEST_MESSAGES)

    # Test Deepseek-Qwen model
    deepseek_tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    deepseek_parser = ChatTemplateParser.get_parser(deepseek_tokenizer)
    assert isinstance(deepseek_parser, DeepseekQwenChatTemplateParser)
    assert deepseek_parser.verify_equivalence(PARSER_TEST_MESSAGES)


def test_parser_with_disable_thinking():
    # Test Qwen parser with thinking disabled
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    parser = QwenChatTemplateParser(tokenizer, disable_thinking=True)

    # Verify that thinking is disabled in the generation prompt
    assert "<think>\n\n</think>\n\n" in parser.assistant_token

    # Test equivalence check
    assert parser.verify_equivalence(PARSER_TEST_MESSAGES)


# Mimics the strict alternation rule used by some newer chat templates
# (e.g. Qwen3.5): the first message must be `system` or `user`.
_STRICT_ALTERNATION_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if loop.index0 == 0 and message['role'] not in ['system', 'user'] -%}"
    "{{ raise_exception('First message must be system or user') }}"
    "{%- endif -%}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}"
)


def test_get_generation_prompt_handles_strict_alternation_templates():
    """Regression test for Qwen3.5-style chat templates."""
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    tokenizer.chat_template = _STRICT_ALTERNATION_TEMPLATE

    parser = ChatTemplateParser(tokenizer)
    assert parser.generation_prompt
    assert "assistant" in parser.generation_prompt


def test_qwen3_5_chat_template_parser():
    """End-to-end test on the actual Qwen3.5 tokenizer."""
    import pytest

    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
    except Exception as e:
        pytest.skip(f"Qwen3.5 tokenizer unavailable: {e}")

    parser = ChatTemplateParser.get_parser(tokenizer)
    assert isinstance(parser, QwenChatTemplateParser)
    assert parser.generation_prompt
    assert parser.verify_equivalence(PARSER_TEST_MESSAGES)


def test_deepseek_qwen_parser_keeps_tool_calls_in_history():
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser = DeepseekQwenChatTemplateParser(tokenizer)
    tp = parser.tool_parser
    call = f'{tp.tool_calls_begin}\n{tp.tool_call_begin}function{tp.tool_sep}calculator\n```json\n{{"expr": "123*456"}}\n```\n{tp.tool_call_end}\n{tp.tool_calls_end}'
    eos = tokenizer.eos_token

    # Round trip: the engine parses the completion, then renders it as history on the next turn.
    completion = "Need to multiply.\n</think>\n\nLet me compute.\n" + call + eos
    parsed = parser.parse_completion(tokenizer.encode(completion, add_special_tokens=False))
    assert parsed["content"] == "Let me compute."
    message = {"role": "assistant", **parsed}

    # Default (accumulate_reasoning=False): reasoning is dropped, the tool call is not.
    assert parser.parse_assistant(message) == "<｜Assistant｜>Let me compute.\n" + call + eos
    assert parser.parse_assistant(message, accumulate_reasoning=True) == "<｜Assistant｜><think>\nNeed to multiply.\n</think>\n\nLet me compute.\n" + call + eos
    # Tool call without reasoning, with and without accumulation.
    no_reasoning = {"role": "assistant", "content": "", "tool_calls": parsed["tool_calls"]}
    assert parser.parse_assistant(no_reasoning) == "<｜Assistant｜>" + call + eos
    assert parser.parse_assistant(no_reasoning, accumulate_reasoning=True) == "<｜Assistant｜><think>\n" + call + eos


def test_deepseek_qwen_parser_assistant_without_tool_calls_unchanged():
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser = DeepseekQwenChatTemplateParser(tokenizer)
    eos = tokenizer.eos_token
    message = {"role": "assistant", "content": "The answer is 5.", "reasoning": "2+3"}
    assert parser.parse_assistant(message) == "<｜Assistant｜>The answer is 5." + eos
    assert parser.parse_assistant(message, accumulate_reasoning=True) == "<｜Assistant｜><think>\n2+3\n</think>\n\nThe answer is 5." + eos
    assert parser.parse_assistant({"role": "assistant", "content": "5"}, accumulate_reasoning=True) == "<｜Assistant｜><think>\n5" + eos
