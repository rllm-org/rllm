"""
Answer checker API that uses sympy to simplify expressions and check for equality.

Call grade_answer(given_answer: str, ground_truth: str).
"""

import os
import re
import signal
import threading

try:
    import sympy
    from pylatexenc import latex2text
    from sympy.parsing import sympy_parser
except ImportError:
    sympy = None
    latex2text = None
    sympy_parser = None

try:
    from pylatexenc import latexwalker
except ImportError:
    latexwalker = None


def _check_rewards_deps():
    if sympy is None:
        raise ImportError("Math reward utilities require extra dependencies. Install with: pip install rllm[rewards]")


_TEXT_PREFIX_RE = re.compile(r"^\\text\{(?P<text>.+?)\}")
_UNIT_NAMES = (
    "degree",
    "cm",
    "centimeter",
    "meter",
    "mile",
    "second",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "year",
    "foot",
    "feet",
    "inch",
    "yard",
)
_ANY_UNIT_RE = re.compile("|".join(_UNIT_NAMES))
_UNIT_REGEXES = tuple((unit, re.compile(rf"{unit}(?:es)?(?:s)? *(?:\^[0-9]+)?")) for unit in _UNIT_NAMES)
_CIRC_RE = re.compile(r"\^ *\\circ")
_COMMA_BANG_RE = re.compile(r",\\! *")
_MINUS_SPACE_RE = re.compile(r"- *")
_MIXED_NUMBER_RE = re.compile(r"([0-9]) +([0-9])")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d\d\d(?:\D|$))")
_IS_FRAC_RE = re.compile(r"^-?[0-9]+.?/0*[1-9][0-9]*.?$")
_BOX_TAG_RE = re.compile(r"<\|begin_of_box\|>([\s\S]*?)<\|end_of_box\|>")

_LATEX_SPACE_CHARS = frozenset(" \t\n\r")
_LATEX_BAILOUT_CHARS = frozenset("%$~&`'!?#-")
_LATEX_ZERO_ARG_MACROS = (
    ("\\infty", "inf"),
    ("\\times", "*"),
    ("\\cdot", "*"),
    ("\\cup", "U"),
    ("\\pi", "pi"),
)
_LATEX_UNICODE_MAP = {
    "√": "sqrt",
    "π": "pi",
    "∞": "inf",
    "∪": "U",
    "·": "*",
    "×": "*",
}

_LATEX_RESOURCES: tuple | None = None
_LATEX_LOCK = threading.Lock()


def _get_latex_resources():
    global _LATEX_RESOURCES
    if _LATEX_RESOURCES is None:
        with _LATEX_LOCK:
            if _LATEX_RESOURCES is None:
                _LATEX_RESOURCES = (
                    latex2text.LatexNodes2Text(),
                    latexwalker.get_default_latex_context_db() if latexwalker is not None else None,
                )
    return _LATEX_RESOURCES


def _slow_parse_latex(expr: str) -> str:
    _check_rewards_deps()
    conv, walker_ctx = _get_latex_resources()
    if walker_ctx is None:
        expr = latex2text.LatexNodes2Text().latex_to_text(expr)
    else:
        nodes = latexwalker.LatexWalker(expr, latex_context=walker_ctx).get_latex_nodes()[0]
        expr = conv.nodelist_to_text(nodes)

    # Replace the specific characters that this parser uses.
    expr = expr.replace("√", "sqrt")
    expr = expr.replace("π", "pi")
    expr = expr.replace("∞", "inf")
    expr = expr.replace("∪", "U")
    expr = expr.replace("·", "*")
    expr = expr.replace("×", "*")

    return expr.strip()


def _parse_latex_arg(expr: str, i: int, n: int) -> tuple[str, int] | None:
    """Parse one mandatory LaTeX argument (braced group, zero-arg macro, or ASCII char)."""
    if i >= n:
        return None
    ch = expr[i]
    if ch == "{":
        depth = 1
        start = i + 1
        i += 1
        while i < n and depth > 0:
            c = expr[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            elif c in _LATEX_BAILOUT_CHARS:
                return None
            i += 1
        if depth != 0:
            return None
        raw = expr[start:i]
        if "\\" in raw or "{" in raw:
            arg = _fast_parse_latex_core(raw, strip_outer=False)
            if arg is None:
                return None
        else:
            arg = raw.translate(_LATEX_UNICODE_MAP) if not raw.isascii() else raw
        return arg, i + 1

    if ch == "\\":
        for mname, repl in _LATEX_ZERO_ARG_MACROS:
            if expr.startswith(mname, i):
                end_name = i + len(mname)
                if end_name < n and expr[end_name].isascii() and expr[end_name].isalpha():
                    return None
                i = end_name
                while i < n and expr[i] in _LATEX_SPACE_CHARS:
                    i += 1
                return repl, i
        return None

    if ch in "{}[]\\" or ord(ch) >= 128 or ch in _LATEX_BAILOUT_CHARS:
        return None
    return ch, i + 1


def _fast_parse_latex_core(expr: str, *, strip_outer: bool) -> str | None:
    """Single-pass O(L) parser for common balanced math LaTeX expressions.

    Returns ``None`` to fall back to ``pylatexenc`` whenever an unhandled macro,
    special character, comment, math delimiter, optional argument, non-ASCII
    character, or unbalanced brace is encountered.
    """
    n = len(expr)
    out: list[str] = []
    i = 0

    while i < n:
        ch = expr[i]
        if ch == "\\":
            if expr.startswith("\\frac", i):
                end_name = i + 5
                if end_name < n and expr[end_name].isascii() and expr[end_name].isalpha():
                    return None
                i = end_name
                while i < n and expr[i] in _LATEX_SPACE_CHARS:
                    i += 1
                parsed1 = _parse_latex_arg(expr, i, n)
                if parsed1 is None:
                    return None
                arg1, i = parsed1
                while i < n and expr[i] in _LATEX_SPACE_CHARS:
                    i += 1
                parsed2 = _parse_latex_arg(expr, i, n)
                if parsed2 is None:
                    return None
                arg2, i = parsed2
                out.append(arg1)
                out.append("/")
                out.append(arg2)
            elif expr.startswith("\\sqrt", i):
                end_name = i + 5
                if end_name < n and expr[end_name].isascii() and expr[end_name].isalpha():
                    return None
                i = end_name
                while i < n and expr[i] in _LATEX_SPACE_CHARS:
                    i += 1
                if i >= n or expr[i] == "[":
                    return None
                parsed = _parse_latex_arg(expr, i, n)
                if parsed is None:
                    return None
                arg1, i = parsed
                out.append("sqrt(")
                out.append(arg1)
                out.append(")")
            else:
                for mname, repl in _LATEX_ZERO_ARG_MACROS:
                    if expr.startswith(mname, i):
                        end_name = i + len(mname)
                        if end_name < n and expr[end_name].isascii() and expr[end_name].isalpha():
                            return None
                        out.append(repl)
                        i = end_name
                        while i < n and expr[i] in _LATEX_SPACE_CHARS:
                            i += 1
                        break
                else:
                    return None
        elif ch == "{":
            parsed = _parse_latex_arg(expr, i, n)
            if parsed is None:
                return None
            inner, i = parsed
            out.append(inner)
        elif ch in "}%$~&`'!?#":
            return None
        elif ord(ch) < 128:
            if ch == "-" and i + 1 < n and expr[i + 1] == "-":
                return None
            out.append(ch)
            i += 1
        else:
            return None

    res = "".join(out)
    return res.strip() if strip_outer else res


def _fix_fracs(string: str) -> str:
    if "\\frac" not in string:
        return string
    parts = string.split("\\frac")
    first, rest = parts[0], parts[1]
    if len(parts) == 2:
        if rest[0] == "{":
            return first + "\\frac" + rest
        if len(rest) < 2:
            return string
        a, b = rest[0], rest[1]
        if b != "{":
            return f"{first}\\frac{{{a}}}{{{b}}}{rest[2:]}"
        return f"{first}\\frac{{{a}}}{b}{rest[2:]}"

    out = [first]
    for substr in parts[1:]:
        if substr[0] == "{":
            out.append("\\frac" + substr)
        else:
            if len(substr) < 2:
                return string
            a, b = substr[0], substr[1]
            if b != "{":
                out.append(f"\\frac{{{a}}}{{{b}}}{substr[2:]}")
            else:
                out.append(f"\\frac{{{a}}}{b}{substr[2:]}")
    return "".join(out)


def _fix_a_slash_b(string: str) -> str:
    idx = string.find("/")
    if idx == -1 or string.find("/", idx + 1) != -1:
        return string
    try:
        a = int(string[:idx])
        b = int(string[idx + 1 :])
        if string != f"{a}/{b}":
            return string
        return f"\\frac{{{a}}}{{{b}}}"
    except Exception:
        return string


def _remove_right_units(string: str) -> str:
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    idx = string.find("\\text{ ")
    if idx == -1:
        return string
    assert string.find("\\text{ ", idx + 1) == -1
    return string[:idx]


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    parts = string.split("\\sqrt")
    first, rest = parts[0], parts[1]
    if len(parts) == 2:
        if rest[0] != "{":
            return f"{first}\\sqrt{{{rest[0]}}}{rest[1:]}"
        return first + "\\sqrt" + rest

    out = [first]
    for split in parts[1:]:
        if split[0] != "{":
            out.append(f"\\sqrt{{{split[0]}}}{split[1:]}")
        else:
            out.append("\\sqrt" + split)
    return "".join(out)


# Dan Hendrycks' code
def mathd_normalize_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    answer = answer.strip()
    try:
        # Remove enclosing `\text{}`.
        if answer.startswith("\\text{"):
            m = _TEXT_PREFIX_RE.search(answer)
            if m is not None:
                answer = m.group("text").strip()
        return _strip_string(answer)
    except Exception:
        return answer


def _strip_string(string: str):
    # linebreaks
    if "\n" in string:
        string = string.replace("\n", "")

    # remove inverse spaces
    if "\\!" in string:
        string = string.replace("\\!", "")

    # replace \\ with \
    if "\\\\" in string:
        string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    if "tfrac" in string:
        string = string.replace("tfrac", "frac")
    if "dfrac" in string:
        string = string.replace("dfrac", "frac")

    # remove \left and \right
    if "\\left" in string:
        string = string.replace("\\left", "")
    if "\\right" in string:
        string = string.replace("\\right", "")

    # Remove circ (degrees)
    if "^{\\circ}" in string:
        string = string.replace("^{\\circ}", "")
    if "^\\circ" in string:
        string = string.replace("^\\circ", "")

    # remove dollar signs
    if "\\$" in string:
        string = string.replace("\\$", "")

    # remove units (on the right)
    if "\\text{ " in string:
        string = _remove_right_units(string)

    # remove percentage
    if "\\%" in string:
        string = string.replace("\\%", "")

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    if "." in string:
        if " ." in string:
            string = string.replace(" .", " 0.")
        if "{." in string:
            string = string.replace("{.", "{0.")
        # if empty, return empty string
        if not string:
            return string
        if string[0] == ".":
            string = "0" + string
    elif not string:
        return string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    eq_idx = string.find("=")
    if eq_idx != -1 and eq_idx <= 2 and string.find("=", eq_idx + 1) == -1:
        string = string[eq_idx + 1 :]

    # fix sqrt3 --> sqrt{3}
    if "\\sqrt" in string:
        string = _fix_sqrt(string)

    # remove spaces
    if " " in string:
        string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    if "\\frac" in string:
        string = _fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    if "/" in string:
        string = _fix_a_slash_b(string)

    return string


# sympy might hang -- we don't care about trying to be lenient in these cases
BAD_SUBSTRINGS = ["^{", "^("]
BAD_REGEXES = [r"\^[0-9]+\^", r"\^[0-9][0-9]+"]
TUPLE_CHARS = "()[]"


def _sympy_parse(expr: str):
    """Parses an expression with sympy."""
    _check_rewards_deps()
    py_expr = expr.replace("^", "**")
    return sympy_parser.parse_expr(
        py_expr,
        transformations=(sympy_parser.standard_transformations + (sympy_parser.implicit_multiplication_application,)),
    )


def _parse_latex(expr: str) -> str:
    """Attempts to parse latex to an expression sympy can read."""
    _check_rewards_deps()
    expr = expr.replace("\\tfrac", "\\frac")
    expr = expr.replace("\\dfrac", "\\frac")
    expr = expr.replace("\\frac", " \\frac")  # Play nice with mixed numbers.

    fast = _fast_parse_latex_core(expr, strip_outer=True)
    if fast is not None:
        return fast
    return _slow_parse_latex(expr)


def _is_float(num: str) -> bool:
    try:
        float(num)
        return True
    except ValueError:
        return False


def _is_int(x: float) -> bool:
    try:
        return abs(x - int(round(x))) <= 1e-7
    except Exception:
        return False


def _is_frac(expr: str) -> bool:
    return "/" in expr and _IS_FRAC_RE.search(expr) is not None


def _str_is_int(x: str) -> bool:
    try:
        x = _strip_properly_formatted_commas(x)
        x = float(x)
        rval = round(x)
        return abs(x - rval) <= 1e-7
    except Exception:
        return False


def _str_to_int(x: str) -> int:
    x = x.replace(",", "")
    x = float(x)
    return int(round(x))


def _inject_implicit_mixed_number(step: str):
    """
    Automatically make a mixed number evalable
    e.g. 7 3/4 => 7+3/4
    """
    return _MIXED_NUMBER_RE.sub("\\1+\\2", step)  ## implicit mults


def _strip_properly_formatted_commas(expr: str):
    # We want to be careful because we don't want to strip tuple commas
    if "," not in expr:
        return expr
    return _THOUSANDS_COMMA_RE.sub("", expr)


def _normalize(expr: str) -> str:
    """Normalize answer expressions."""
    if expr is None:
        return None

    # Remove enclosing `\text{}`.
    if expr.startswith("\\text{"):
        m = _TEXT_PREFIX_RE.search(expr)
        if m is not None:
            expr = m.group("text")

    if "%" in expr:
        expr = expr.replace("\\%", "%").replace("%", "")
    if "$" in expr:
        expr = expr.replace("\\$", "$").replace("$", "")
    if " or " in expr:
        expr = expr.replace(" or ", " , ")
    if " and " in expr:
        expr = expr.replace(" and ", " , ")

    if "million" in expr:
        expr = expr.replace("million", "*10^6")
    if "billion" in expr:
        expr = expr.replace("billion", "*10^9")
    if "trillion" in expr:
        expr = expr.replace("trillion", "*10^12")

    if _ANY_UNIT_RE.search(expr) is not None:
        for unit, pat in _UNIT_REGEXES:
            if unit in expr:
                expr = pat.sub("", expr)
    if "\\circ" in expr:
        expr = _CIRC_RE.sub("", expr)

    if len(expr) > 0 and expr[0] == "{" and expr[-1] == "}":
        expr = expr[1:-1]

    if "\\!" in expr:
        expr = _COMMA_BANG_RE.sub("", expr)

    try:
        fval = float(expr)
    except ValueError:
        pass
    else:
        try:
            rval = round(fval)
            if abs(fval - rval) <= 1e-7:
                expr = str(int(rval))
        except (OverflowError, ValueError):
            pass

    if "\\" in expr:
        try:
            expr = _parse_latex(expr)
        except Exception:
            pass

    # edge case with mixed numbers and negative signs
    if "-" in expr:
        expr = _MINUS_SPACE_RE.sub("-", expr)

    if " " in expr:
        expr = _MIXED_NUMBER_RE.sub("\\1+\\2", expr)
        expr = expr.replace(" ", "")

    # if we somehow still have latex braces here, just drop them
    if "{" in expr:
        expr = expr.replace("{", "")
    if "}" in expr:
        expr = expr.replace("}", "")

    # don't be case sensitive for text answers
    if not expr.islower():
        expr = expr.lower()

    cleaned = _strip_properly_formatted_commas(expr)
    try:
        fval = float(cleaned)
        rval = round(fval)
        if abs(fval - rval) <= 1e-7:
            expr = str(int(rval))
    except (ValueError, OverflowError):
        pass

    return expr


def count_unknown_letters_in_expr(expr: str):
    if "sqrt" in expr:
        expr = expr.replace("sqrt", "")
    if "frac" in expr:
        expr = expr.replace("frac", "")
    return len({x for x in expr if x.isalpha()})


def should_allow_eval(expr: str):
    # we don't want to try parsing unknown text or functions of more than two variables
    if count_unknown_letters_in_expr(expr) > 2:
        return False

    for bad_string in BAD_SUBSTRINGS:
        if bad_string in expr:
            return False

    for bad_regex in BAD_REGEXES:
        if re.search(bad_regex, expr) is not None:
            return False

    return True


def _get_sympy_timeout_s() -> float:
    """Timeout (in seconds) for sympy parsing/simplification.

    Sympy can hang on adversarial / very complex expressions. In long-running
    training (e.g. Ray workers), a single stuck simplify can block progress.

    Set via env var `RLLM_SYMPY_TIMEOUT_S`.
    - <= 0 disables the timeout.
    """

    try:
        return float(os.getenv("RLLM_SYMPY_TIMEOUT_S", "2.0"))
    except Exception:
        return 2.0


def _run_with_alarm_timeout(timeout_s: float, fn):
    """Run `fn()` with a SIGALRM timeout (main-thread only)."""

    if timeout_s <= 0:
        return fn()

    # SIGALRM only works reliably in the main thread.
    if threading.current_thread() is not threading.main_thread():
        return fn()

    # Windows doesn't have SIGALRM.
    if not hasattr(signal, "SIGALRM"):
        return fn()

    old_handler = signal.getsignal(signal.SIGALRM)

    def _handler(signum, frame):  # noqa: ARG001
        raise TimeoutError("sympy operation timed out")

    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        return fn()
    finally:
        # Disable timer and restore original handler.
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        except Exception:
            pass
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except Exception:
            pass


def are_equal_under_sympy(ground_truth_normalized: str, given_normalized: str):
    _check_rewards_deps()
    are_equal = False

    def _compute():
        nonlocal are_equal
        expr = f"({ground_truth_normalized})-({given_normalized})"
        if should_allow_eval(expr):
            sympy_diff = _sympy_parse(expr)
            simplified = sympy.simplify(sympy_diff)
            if simplified == 0:
                are_equal = True

    try:
        _run_with_alarm_timeout(_get_sympy_timeout_s(), _compute)
    except Exception:
        pass

    return are_equal


def split_tuple(expr: str):
    """
    Split the elements in a tuple/interval, while handling well-formatted commas in large numbers
    """
    if len(expr) == 0:
        return []
    if "," not in expr:
        return [expr]
    expr = _strip_properly_formatted_commas(expr)
    if len(expr) > 2 and expr[0] in TUPLE_CHARS and expr[-1] in TUPLE_CHARS and all(ch not in expr[1:-1] for ch in TUPLE_CHARS):
        elems = [elem.strip() for elem in expr[1:-1].split(",")]
    else:
        elems = [expr]
    return elems


def last_boxed_only_string(string):
    idx = string.rfind("\\boxed")
    prefix_len = 6
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
        prefix_len = 5

    brace_pos = idx + prefix_len
    if brace_pos < len(string) and string[brace_pos] == "{":
        pos = brace_pos + 1
        num_open = 1
        n = len(string)
        find_open = string.find
        while pos < n:
            next_open = find_open("{", pos)
            next_close = find_open("}", pos)
            if next_close < 0:
                return None
            if next_open != -1 and next_open < next_close:
                num_open += 1
                pos = next_open + 1
            else:
                num_open -= 1
                if num_open == 0:
                    return string[idx : next_close + 1]
                pos = next_close + 1
        return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    n = len(string)
    while i < n:
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def remove_boxed(s):
    left = "\\boxed{"
    if isinstance(s, str) and s.startswith(left) and s.endswith("}"):
        return s[len(left) : -1]
    return None


def extract_boxed_answer(solution: str) -> str:
    """Extract the answer from inside a LaTeX \\boxed{} command"""
    solution = last_boxed_only_string(solution)
    solution = remove_boxed(solution)
    return solution


def grade_answer_sympy(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized = _normalize(ground_truth)
    given_normalized = _normalize(given_answer)

    if ground_truth_normalized is None:
        return False

    if ground_truth_normalized == given_normalized:
        return True

    if len(given_normalized) == 0:
        return False

    ground_truth_elems = split_tuple(ground_truth_normalized)
    given_elems = split_tuple(given_normalized)

    if len(ground_truth_elems) > 1 and (ground_truth_normalized[0] != given_normalized[0] or ground_truth_normalized[-1] != given_normalized[-1]):
        is_correct = False
    elif len(ground_truth_elems) != len(given_elems):
        is_correct = False
    else:
        for ground_truth_elem, given_elem in zip(ground_truth_elems, given_elems, strict=False):
            if _is_frac(ground_truth_elem) and _is_frac(given_elem):
                # if fractions aren't reduced, then shouldn't be marked as correct
                # so, we don't want to allow sympy.simplify in this case
                is_correct = ground_truth_elem == given_elem
            elif _str_is_int(ground_truth_elem) != _str_is_int(given_elem):
                # if the ground truth answer is an integer, we require the given answer to be a strict match (no sympy.simplify)
                is_correct = False
            else:
                is_correct = are_equal_under_sympy(ground_truth_elem, given_elem)
            if not is_correct:
                break

    return is_correct


def grade_answer_mathd(given_answer: str, ground_truth: str) -> bool:
    ground_truth_normalized_mathd = mathd_normalize_answer(ground_truth)
    given_answer_normalized_mathd = mathd_normalize_answer(given_answer)

    # be at least as lenient as mathd
    if ground_truth_normalized_mathd == given_answer_normalized_mathd:
        return True
    return False


def extract_answer(passage: str) -> str | None:
    begin_tag = "<|begin_of_box|>"
    end_tag = "<|end_of_box|>"
    first_begin = passage.find(begin_tag)
    if first_begin >= 0:
        last_end = passage.rfind(end_tag)
        content_start = first_begin + len(begin_tag)
        if last_end >= content_start:
            if passage.find(end_tag, content_start, last_end) == -1 and passage.find(begin_tag, content_start, last_end) == -1:
                return passage[content_start:last_end].strip()
            matches = _BOX_TAG_RE.findall(passage)
            if matches:
                return matches[-1].strip()
    if "\\boxed" in passage:
        return extract_boxed_answer(passage)
    return None


def grade_answer_verl(solution_str, ground_truth):
    if not ground_truth:
        return False
    if "\\boxed" in ground_truth:
        ground_truth = extract_answer(ground_truth)
    given_answer = extract_answer(solution_str)
    if given_answer is None:
        return False
    return grade_answer_mathd(given_answer, ground_truth) or grade_answer_sympy(given_answer, ground_truth)
