import re
import string
from collections import Counter
from typing import Any

from rllm.rewards.reward_types import RewardConfig, RewardInput, RewardOutput

_PRE_NEGATION_RE = re.compile(
    r"\b(?:"
    r"not|never|neither|nor"
    r"|isn't|aren't|wasn't|weren't"
    r"|cannot|can't|couldn't|won't|wouldn't|don't|doesn't|didn't"
    r"|without|except|excluding|unlike"
    r"|rather\s+than|instead\s+of|ruled\s+out|incorrect|wrong"
    r"|no\s+(?:longer|way)"
    r")\b",
    re.IGNORECASE,
)

_POST_NEGATION_RE = re.compile(
    r"\b(?:"
    r"(?:is|was|are|were)\s+(?:not|incorrect|wrong|false|ruled\s+out)"
    r"|isn't|wasn't|aren't|weren't"
    r"|(?:cannot|can't)\s+be"
    r")\b",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:do\s+not|don't)\s+know"
    r"|i\s+(?:do\s+not|don't)\s+(?:have|possess)\s+(?:enough\s+)?(?:information|knowledge|context)"
    r"|i\s+(?:cannot|can\s+not|can't)\s+(?:answer|determine|say|tell|verify|confirm|solve|recall|remember|provide)"
    r"|i\s+(?:am|'m)\s+(?:unable|not\s+able)\s+to\s+(?:answer|determine|say|tell|verify|confirm|solve)"
    r"|i\s+(?:am|'m)\s+(?:not\s+sure|unsure|uncertain)"
    r"|(?:have|has)\s+no\s+(?:idea|clue)"
    r"|(?:cannot|can't|unable\s+to)\s+be\s+determined"
    r"|insufficient\s+information"
    r")\b",
    re.IGNORECASE,
)

_EXPLICIT_AFTER_REFUSAL_RE = re.compile(
    r"\b(?:but|however|still|nevertheless)\b[^.!?]*\b(?:final\s+|correct\s+)?answer\s+is\s*:?\s*([^.!?]+)",
    re.IGNORECASE,
)

_LEADING_NON_NAME_WORDS = frozenset(
    {
        "The",
        "This",
        "That",
        "These",
        "Those",
        "Could",
        "Would",
        "Should",
        "Might",
        "Maybe",
        "However",
        "Interestingly",
        "Unfortunately",
        "Sorry",
        "Please",
        "Although",
        "Though",
        "Because",
        "Since",
        "While",
        "When",
        "Where",
        "What",
        "Who",
        "Why",
        "How",
        "Yes",
        "No",
        "Not",
        "Never",
        "Perhaps",
    }
)


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    clause_start = 0
    for m in re.finditer(r"[.!?;,:]", text[:start]):
        clause_start = m.end()
    m_end = re.search(r"[.!?;,:]", text[end:])
    clause_end = end + m_end.start() if m_end else len(text)
    return clause_start, clause_end


def _is_negated_span(text: str, start: int, end: int) -> bool:
    clause_start, clause_end = _clause_bounds(text, start, end)
    prefix = text[clause_start:start]
    suffix = text[end:clause_end]
    return bool(_PRE_NEGATION_RE.search(prefix) or _POST_NEGATION_RE.search(suffix))


def _is_in_question(text: str, start: int, end: int) -> bool:
    m_end = re.search(r"[.!?]", text[end:])
    return bool(m_end and m_end.group(0) == "?")


def _find_all_boxed(text: str) -> list[tuple[str, int, int]]:
    """Find all ``\\boxed{...}`` (or ``boxed{...}``) spans with proper nesting."""
    results: list[tuple[str, int, int]] = []
    pos = 0
    while pos < len(text):
        i = text.find("boxed{", pos)
        if i == -1:
            break
        full_start = i - 1 if i > 0 and text[i - 1] == "\\" else i
        content_start = i + 6
        depth = 1
        j = content_start
        while depth and j < len(text):
            depth += (text[j] == "{") - (text[j] == "}")
            j += 1
        if depth:
            break
        results.append((text[content_start : j - 1].strip(), full_start, j))
        pos = j
    return results


def _split_affirmative_sentences(text: str) -> list[str]:
    """Return non-question, non-negated sentences for fallback extraction."""
    sentences: list[str] = []
    for m in re.finditer(r"[^.!?]+[.!?]?", text):
        raw = m.group(0).strip()
        if not raw or raw.endswith("?"):
            continue
        clean = raw.rstrip(".!?").strip()
        if not clean:
            continue
        if _PRE_NEGATION_RE.search(clean) or _POST_NEGATION_RE.search(clean) or _REFUSAL_RE.search(clean):
            continue
        sentences.append(clean)
    return sentences


class RewardSearchFn:
    def __init__(self, config: RewardConfig):
        self.config = config

    def normalize_answer(self, s: str) -> str:
        """Normalize answer text for evaluation (following HotpotQA/SQuAD standards)"""

        def remove_articles(text):
            return re.sub(r"\b(a|an|the)\b", " ", text)

        def white_space_fix(text):
            return " ".join(text.split())

        def remove_punc(text):
            exclude = set(string.punctuation)
            return "".join(ch for ch in text if ch not in exclude)

        def lower(text):
            return text.lower()

        return white_space_fix(remove_articles(remove_punc(lower(s))))

    def f1_score(self, prediction: str, ground_truth: str) -> tuple[float, float, float]:
        """Calculate F1 score between prediction and ground truth"""
        normalized_prediction = self.normalize_answer(prediction)
        normalized_ground_truth = self.normalize_answer(ground_truth)

        ZERO_METRIC = (0, 0, 0)

        if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
            return ZERO_METRIC
        if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
            return ZERO_METRIC

        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return ZERO_METRIC
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1, precision, recall

    def exact_match_score(self, prediction: str, ground_truth: str) -> bool:
        """Calculate exact match score"""
        return self.normalize_answer(prediction) == self.normalize_answer(ground_truth)

    def extract_answer_from_response(self, response: str) -> str:
        response = response.strip()

        # Remove thinking tags first
        response = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        response = re.sub(r"\s+", " ", response).strip()

        if not response:
            return ""

        # 1. HIGHEST PRIORITY: Look for non-negated \boxed{} content
        boxed_matches = _find_all_boxed(response)
        valid_boxed = [
            content
            for content, start, end in boxed_matches
            if content and not _is_negated_span(response, start, end) and not _is_in_question(response, start, end) and not _PRE_NEGATION_RE.match(content)
        ]
        if valid_boxed:
            return valid_boxed[-1]

        # Guard against refusals (e.g., "I don't know...") unless followed by an explicit answer
        if _REFUSAL_RE.search(response):
            explicit_match = _EXPLICIT_AFTER_REFUSAL_RE.search(response)
            if explicit_match:
                candidate = re.sub(r"^\W+|\W+$", "", explicit_match.group(1).strip())
                if candidate and not _PRE_NEGATION_RE.search(candidate):
                    return candidate
            return ""

        bold_patterns = [
            r"\*\*([^*]+)\*\*",
            r"\*([^*]+)\*",
        ]
        for pattern in bold_patterns:
            for m in re.finditer(pattern, response):
                cand = m.group(1).strip()
                if (
                    len(cand) > 2
                    and not re.match(r"^[^\w]*$", cand)
                    and not _PRE_NEGATION_RE.match(cand)
                    and not _is_negated_span(response, m.start(), m.end())
                    and not _is_in_question(response, m.start(), m.end())
                ):
                    return cand

        # 3. Extract dates (years, full dates)
        date_patterns = [
            r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{4}\b",
            r"\b(?:March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b",
            r"\b\d{4}\b",
        ]
        for pattern in date_patterns:
            for m in re.finditer(pattern, response, re.IGNORECASE):
                if not _is_negated_span(response, m.start(), m.end()) and not _is_in_question(response, m.start(), m.end()):
                    return m.group(0)

        # 4. Extract names (proper nouns - capitalized words)
        name_pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
        non_names = {"United States", "New York", "Los Angeles", "Great Britain", "Middle East", "South Africa"}
        for m in re.finditer(name_pattern, response):
            name = m.group(0)
            words = name.split()
            if name in non_names or len(words) > 4 or words[0] in _LEADING_NON_NAME_WORDS:
                continue
            if not _is_negated_span(response, m.start(), m.end()) and not _is_in_question(response, m.start(), m.end()):
                return name

        # 5. Extract numbers with context (for "how many", "when", etc.)
        number_patterns = [
            r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:votes?|dollars?|years?|months?|days?|people|million|billion|percent|%)\b",
            r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\b",
        ]
        for pattern in number_patterns:
            for m in re.finditer(pattern, response):
                if not _is_negated_span(response, m.start(), m.end()) and not _is_in_question(response, m.start(), m.end()):
                    return m.group(1)

        # 6. Look for direct answer patterns (improved)
        answer_patterns = [
            r"(?:the\s+)?(?:correct\s+)?answer\s+is\s*:?\s*([^.!?,;]+)",
            r"(?:therefore|thus|so|hence)\s*,?\s*([^.!?,;]+)",
            r"(?:in\s+conclusion|to\s+summarize|in\s+summary)\s*,?\s*([^.!?,;]+)",
            r"(?:^|\.\s+)([A-Z][^.!?]*(?:was|is|are|were)\s+[^.!?]+)",  # Declarative statements
            r"(?:the\s+answer\s+would\s+be|it\s+(?:is|was))\s*:?\s*([^.!?,;]+)",
        ]

        for pattern in answer_patterns:
            for match in re.finditer(pattern, response, re.IGNORECASE | re.MULTILINE):
                if _is_negated_span(response, match.start(1), match.end(1)) or _is_in_question(response, match.start(1), match.end(1)):
                    continue
                answer = match.group(1).strip()
                answer = re.sub(r"^\W+|\W+$", "", answer)  # Remove leading/trailing punctuation
                if len(answer) > 3 and not _PRE_NEGATION_RE.search(answer) and not _POST_NEGATION_RE.search(answer):
                    return answer

        # 7. Try to find the most informative affirmative sentence
        affirmative_sentences = _split_affirmative_sentences(response)
        long_sentences = [s for s in affirmative_sentences if len(s) > 10]
        if long_sentences:
            # Score sentences based on information content
            def score_sentence(sentence):
                score = 0
                # Prefer sentences with specific information
                if re.search(r"\b\d{4}\b", sentence):  # Contains year
                    score += 3
                if re.search(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", sentence):  # Contains proper names
                    score += 2
                if re.search(r"\b(?:was|is|are|were)\b", sentence, re.IGNORECASE):  # Declarative
                    score += 1
                if len(sentence.split()) < 15:  # Prefer concise answers
                    score += 1
                return score

            scored_sentences = [(score_sentence(s), s) for s in long_sentences]
            scored_sentences.sort(reverse=True, key=lambda x: x[0])

            if scored_sentences[0][0] > 0:  # If best sentence has positive score
                return scored_sentences[0][1]

        # 8. Fallback: take first substantial affirmative sentence
        substantive_sentences = [s for s in affirmative_sentences if len(s) > 5]
        if substantive_sentences:
            return substantive_sentences[0]

        # 9. Last resort: return cleaned affirmative text if any exists
        if affirmative_sentences:
            return affirmative_sentences[0][:100].strip()

        return ""

    def evaluate_answer(self, model_answer: str, ground_truth: str | list[str]) -> tuple[bool, float, dict[str, Any]]:
        extracted_answer = self.extract_answer_from_response(model_answer)

        if isinstance(ground_truth, str):
            ground_truths = [ground_truth]
        else:
            ground_truths = ground_truth

        max_f1 = 0.0
        max_em = False
        best_match = ""
        best_precision = 0.0
        best_recall = 0.0

        metadata: dict[str, Any] = {"extracted_answer": extracted_answer, "ground_truths": ground_truths, "evaluation_method": None}

        for gt in ground_truths:
            gt_str = str(gt).strip()

            # Calculate exact match
            em = self.exact_match_score(extracted_answer, gt_str)
            if em:
                max_em = True
                max_f1 = 1.0  # Perfect F1 for exact match
                best_match = gt_str
                best_precision = 1.0
                best_recall = 1.0
                metadata["evaluation_method"] = "exact_match"
                break

            # Calculate F1 score
            f1, precision, recall = self.f1_score(extracted_answer, gt_str)
            if f1 > max_f1:
                max_f1 = f1
                best_match = gt_str
                best_precision = precision
                best_recall = recall
                metadata["evaluation_method"] = "f1_score"

        # Determine if answer is "correct" based on threshold
        # Use lower threshold for F1 score (0.3) as it's more lenient than exact match
        f1_threshold = 0.3
        is_correct = max_em or max_f1 >= f1_threshold

        metadata.update({"best_match": best_match, "f1_score": max_f1, "precision": best_precision, "recall": best_recall, "exact_match": max_em, "f1_threshold": f1_threshold})

        return is_correct, max_f1, metadata

    def __call__(self, input: RewardInput) -> RewardOutput:
        # Extract information from task_info and action
        model_response = input.action
        ground_truth = input.task_info.get("ground_truth") or input.task_info.get("answer")

        if ground_truth is None:
            return RewardOutput(reward=self.config.unk_error_reward, is_correct=False, metadata={"error": "No ground truth provided"})

        is_correct, score, metadata = self.evaluate_answer(model_response, ground_truth)

        if is_correct:
            # For exact matches, give full reward
            # For F1 matches, scale reward by F1 score
            if metadata.get("exact_match", False):
                reward = self.config.correct_reward
            else:
                # Scale reward by F1 score for partial matches
                reward = self.config.correct_reward * score
        else:
            reward = self.config.incorrect_reward

        return RewardOutput(reward=reward, is_correct=is_correct, metadata=metadata)
