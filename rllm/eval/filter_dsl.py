"""A tiny, safe boolean DSL for filtering eval tasks by aggregate metrics.

Used by :mod:`rllm.eval.curation` to decide which tasks survive into an SFT
dataset. A filter is a boolean expression evaluated *per task* over that task's
pooled attempts, e.g.::

    "solved"                      # >= 1 successful attempt
    "0 < avg < 1"                 # difficulty band (avg is k-invariant)
    "pass@4 >= 0.5"               # solvable >=50% of the time within 4 tries
    "best == 1 and avg < 0.5"     # solvable but usually fails

Mechanics
---------
``<name>@<k>`` tokens (``pass@4``) are rewritten to a single whitelisted accessor
call (``_at("pass", 4)``) before parsing, so the metric stays expressible with a
budget while remaining valid Python. The resulting AST is then validated against
a node whitelist — comparisons, boolean/unary ops, numeric/bool literals, the
whitelisted names, and the single ``_at`` call. No attribute access, no other
calls, no names outside the whitelist. The validated AST is compiled directly
into Python closures without ``eval()`` or ``exec()``, eliminating per-task
globals/frame overhead while keeping runtime errors wrapped in :class:`FilterError`.

The available names are documented on :data:`ALLOWED_NAMES`; the caller
(:mod:`rllm.eval.curation`) is responsible for binding them to real values.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Names a filter expression may reference, bound per-task by the caller.
#   avg        mean of the chosen metric over the task's attempts (k-invariant)
#   best/worst observed max/min of the metric
#   solved     bool: at least one successful attempt
#   n          number of attempts
#   n_correct  number of successful attempts
#   _at        accessor for "<name>@<k>" forms (e.g. pass@k); injected by the rewrite
ALLOWED_NAMES = frozenset({"avg", "best", "worst", "solved", "n", "n_correct", "_at"})

# "<name>@<k>"  ->  _at("<name>", <k>)
_AT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)@(\d+)\b")

# AST node types permitted in a filter expression.
_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.UAdd,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Compare,
    ast.Load,
    ast.Name,
    ast.Constant,
    ast.Call,
    # comparison operators
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.Not: operator.not_,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class FilterError(ValueError):
    """Raised when a filter expression is malformed or references unknown names."""


def _make_evaluator(source: str, fn: Callable[[dict[str, Any]], Any]) -> Callable[[dict[str, Any]], bool]:
    def _evaluate(namespace: dict[str, Any]) -> bool:
        try:
            return bool(fn(namespace))
        except Exception as e:  # pragma: no cover - defensive; arithmetic/type errors
            raise FilterError(f"Error evaluating filter {source!r}: {e}") from e

    return _evaluate


def _compile_root_evaluator(node: ast.AST, source: str) -> Callable[[dict[str, Any]], bool]:
    """Compile common root AST shapes into a single-frame closure with native ops.

    Falls back to :func:`_compile_node` for arbitrarily nested expressions.
    """
    err_prefix = f"Error evaluating filter {source!r}: "

    # Single name: "solved"
    if isinstance(node, ast.Name):
        key = node.id

        def _eval_name(namespace: dict[str, Any]) -> bool:
            try:
                return bool(namespace[key])
            except Exception as e:
                raise FilterError(err_prefix + str(e)) from e

        return _eval_name

    # Single budget call: "pass@4"
    if isinstance(node, ast.Call):
        arg0 = node.args[0].value
        arg1 = node.args[1].value

        def _eval_call(namespace: dict[str, Any]) -> bool:
            try:
                return bool(namespace["_at"](arg0, arg1))
            except Exception as e:
                raise FilterError(err_prefix + str(e)) from e

        return _eval_call

    # Negated name: "not solved"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Name):
        key = node.operand.id

        def _eval_not_name(namespace: dict[str, Any]) -> bool:
            try:
                return not namespace[key]
            except Exception as e:
                raise FilterError(err_prefix + str(e)) from e

        return _eval_not_name

    # Single comparison or 2-op chained band on a name: "n_correct >= 3", "0 < avg < 1", "pass@4 >= 0.5", "n_correct / n > 0.4"
    if isinstance(node, ast.Compare):
        if len(node.ops) == 1:
            left, right = node.left, node.comparators[0]
            op_t = type(node.ops[0])
            if isinstance(left, ast.Name) and isinstance(right, ast.Constant):
                key, const, op = left.id, right.value, _CMP_OPS[op_t]

                def _eval_cmp_nc(namespace: dict[str, Any]) -> bool:
                    try:
                        return op(namespace[key], const)
                    except Exception as e:
                        raise FilterError(err_prefix + str(e)) from e

                return _eval_cmp_nc

            if isinstance(left, ast.Call) and isinstance(right, ast.Constant):
                a0, a1, const, op = left.args[0].value, left.args[1].value, right.value, _CMP_OPS[op_t]

                def _eval_cmp_cc(namespace: dict[str, Any]) -> bool:
                    try:
                        return op(namespace["_at"](a0, a1), const)
                    except Exception as e:
                        raise FilterError(err_prefix + str(e)) from e

                return _eval_cmp_cc

            if isinstance(left, ast.BinOp) and isinstance(left.left, ast.Name) and isinstance(left.right, ast.Name) and isinstance(right, ast.Constant):
                lk, rk, bop, op, const = left.left.id, left.right.id, _BIN_OPS[type(left.op)], _CMP_OPS[op_t], right.value

                def _eval_cmp_bin(namespace: dict[str, Any]) -> bool:
                    try:
                        return op(bop(namespace[lk], namespace[rk]), const)
                    except Exception as e:
                        raise FilterError(err_prefix + str(e)) from e

                return _eval_cmp_bin

        elif len(node.ops) == 2 and isinstance(node.left, ast.Constant) and isinstance(node.comparators[0], ast.Name) and isinstance(node.comparators[1], ast.Constant):
            c0, key, c1 = node.left.value, node.comparators[0].id, node.comparators[1].value
            op0, op1 = _CMP_OPS[type(node.ops[0])], _CMP_OPS[type(node.ops[1])]

            def _eval_band(namespace: dict[str, Any]) -> bool:
                try:
                    val = namespace[key]
                    return op0(c0, val) and op1(val, c1)
                except Exception as e:
                    raise FilterError(err_prefix + str(e)) from e

            return _eval_band

    # Single-frame native short-circuit for common 2-predicate BoolOps
    if isinstance(node, ast.BoolOp):
        values = node.values
        is_and = isinstance(node.op, ast.And)
        if len(values) == 2:
            v0, v1 = values
            if len(v0.ops) == 1 and len(v1.ops) == 1 if isinstance(v0, ast.Compare) and isinstance(v1, ast.Compare) else False:
                l0, r0 = v0.left, v0.comparators[0]
                l1, r1 = v1.left, v1.comparators[0]
                if isinstance(l0, ast.Name) and isinstance(r0, ast.Constant) and isinstance(l1, ast.Name) and isinstance(r1, ast.Constant):
                    k0, c0, op0 = l0.id, r0.value, _CMP_OPS[type(v0.ops[0])]
                    k1, c1, op1 = l1.id, r1.value, _CMP_OPS[type(v1.ops[0])]
                    if is_and:

                        def _eval_and_nn(namespace: dict[str, Any]) -> bool:
                            try:
                                return op0(namespace[k0], c0) and op1(namespace[k1], c1)
                            except Exception as e:
                                raise FilterError(err_prefix + str(e)) from e

                        return _eval_and_nn

                    def _eval_or_nn(namespace: dict[str, Any]) -> bool:
                        try:
                            return op0(namespace[k0], c0) or op1(namespace[k1], c1)
                        except Exception as e:
                            raise FilterError(err_prefix + str(e)) from e

                    return _eval_or_nn

                if (
                    isinstance(l0, ast.Call)
                    and isinstance(r0, ast.Constant)
                    and isinstance(l1, ast.BinOp)
                    and isinstance(l1.left, ast.Name)
                    and isinstance(l1.right, ast.Name)
                    and isinstance(r1, ast.Constant)
                ):
                    a0, a1, c0, op0 = l0.args[0].value, l0.args[1].value, r0.value, _CMP_OPS[type(v0.ops[0])]
                    lk, rk, bop, c1, op1 = l1.left.id, l1.right.id, _BIN_OPS[type(l1.op)], r1.value, _CMP_OPS[type(v1.ops[0])]
                    if is_and:

                        def _eval_and_cb(namespace: dict[str, Any]) -> bool:
                            try:
                                return op0(namespace["_at"](a0, a1), c0) and op1(bop(namespace[lk], namespace[rk]), c1)
                            except Exception as e:
                                raise FilterError(err_prefix + str(e)) from e

                        return _eval_and_cb

                    def _eval_or_cb(namespace: dict[str, Any]) -> bool:
                        try:
                            return op0(namespace["_at"](a0, a1), c0) or op1(bop(namespace[lk], namespace[rk]), c1)
                        except Exception as e:
                            raise FilterError(err_prefix + str(e)) from e

                    return _eval_or_cb

            elif (
                not is_and
                and isinstance(v0, ast.UnaryOp)
                and isinstance(v0.op, ast.Not)
                and isinstance(v0.operand, ast.Name)
                and isinstance(v1, ast.BoolOp)
                and isinstance(v1.op, ast.And)
                and len(v1.values) == 2
            ):
                b0, b1 = v1.values
                if (
                    isinstance(b0, ast.Compare)
                    and isinstance(b1, ast.Compare)
                    and len(b0.ops) == 1
                    and len(b1.ops) == 1
                    and isinstance(b0.left, ast.Name)
                    and isinstance(b0.comparators[0], ast.Constant)
                    and isinstance(b1.left, ast.Name)
                    and isinstance(b1.comparators[0], ast.Constant)
                ):
                    k0 = v0.operand.id
                    k1, c1, op1 = b0.left.id, b0.comparators[0].value, _CMP_OPS[type(b0.ops[0])]
                    k2, c2, op2 = b1.left.id, b1.comparators[0].value, _CMP_OPS[type(b1.ops[0])]

                    def _eval_not_or_and(namespace: dict[str, Any]) -> bool:
                        try:
                            return (not namespace[k0]) or (op1(namespace[k1], c1) and op2(namespace[k2], c2))
                        except Exception as e:
                            raise FilterError(err_prefix + str(e)) from e

                    return _eval_not_or_and

    return _make_evaluator(source, _compile_node(node))


@dataclass
class CompiledFilter:
    """A validated, reusable filter expression.

    Evaluate it against a per-task ``namespace`` (a dict binding the names in
    :data:`ALLOWED_NAMES`). Returns ``bool``.
    """

    source: str
    _fn: Callable[[dict[str, Any]], bool]

    def __post_init__(self) -> None:
        self.evaluate = self._fn  # type: ignore[method-assign]

    def evaluate(self, namespace: dict) -> bool:
        return self._fn(namespace)


def _rewrite_at_tokens(expr: str) -> str:
    """Rewrite ``name@k`` budget tokens to ``_at("name", k)`` calls."""
    return _AT_RE.sub(lambda m: f'_at("{m.group(1)}", {m.group(2)})', expr)


def _validate(tree: ast.AST, source: str) -> None:
    # The "<name>@<k>" rewrite produces _at("<name>", <k>) calls. Approve those
    # injected string name-args so the generic "numbers/bools only" rule below
    # can still reject user-written string literals.
    approved_strings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id == "_at"):
                raise FilterError(f"Filter {source!r}: function calls are not allowed.")
            if node.keywords or len(node.args) != 2:
                raise FilterError(f"Filter {source!r}: malformed metric@k expression.")
            name_arg = node.args[0]
            if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
                raise FilterError(f"Filter {source!r}: malformed metric@k expression.")
            approved_strings.add(id(name_arg))

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise FilterError(f"Filter {source!r}: disallowed syntax {type(node).__name__!r}.")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_NAMES:
            allowed = ", ".join(sorted(n for n in ALLOWED_NAMES if n != "_at"))
            raise FilterError(f"Filter {source!r}: unknown name {node.id!r}. Available: {allowed}, plus name@k forms (e.g. pass@8).")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or isinstance(node.value, int | float):
                continue
            if isinstance(node.value, str) and id(node) in approved_strings:
                continue
            raise FilterError(f"Filter {source!r}: only numeric/bool literals are allowed.")


def _is_leaf_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant | ast.Name | ast.Call):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub | ast.UAdd) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, ast.BinOp):
        return _is_leaf_expr(node.left) and _is_leaf_expr(node.right)
    return False


def _compile_flat_expr(node: ast.AST) -> Callable[[dict[str, Any]], Any]:
    """Compile a leaf arithmetic/lookup expression into a single flat closure."""
    if isinstance(node, ast.Constant):
        val = node.value
        return lambda ns, _v=val: _v
    if isinstance(node, ast.Name):
        key = node.id
        return lambda ns, _k=key: ns[_k]
    if isinstance(node, ast.Call):
        arg0 = node.args[0].value
        arg1 = node.args[1].value
        return lambda ns, _a0=arg0, _a1=arg1: ns["_at"](_a0, _a1)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
            val = -node.operand.value
            return lambda ns, _v=val: _v
        if isinstance(node.op, ast.UAdd) and isinstance(node.operand, ast.Constant):
            val = +node.operand.value
            return lambda ns, _v=val: _v
        op = _UNARY_OPS[type(node.op)]
        operand = _compile_node(node.operand)
        return lambda ns, _op=op, _x=operand: _op(_x(ns))
    if isinstance(node, ast.BinOp):
        left, right = node.left, node.right
        op_t = type(node.op)
        if isinstance(left, ast.Name) and isinstance(right, ast.Name):
            lk, rk = left.id, right.id
            if op_t is ast.Div:
                return lambda ns, _l=lk, _r=rk: ns[_l] / ns[_r]
            if op_t is ast.Sub:
                return lambda ns, _l=lk, _r=rk: ns[_l] - ns[_r]
            if op_t is ast.Add:
                return lambda ns, _l=lk, _r=rk: ns[_l] + ns[_r]
            if op_t is ast.Mult:
                return lambda ns, _l=lk, _r=rk: ns[_l] * ns[_r]
        if isinstance(left, ast.Name) and isinstance(right, ast.Constant):
            lk, rv = left.id, right.value
            if op_t is ast.Div:
                return lambda ns, _l=lk, _r=rv: ns[_l] / _r
            if op_t is ast.Sub:
                return lambda ns, _l=lk, _r=rv: ns[_l] - _r
            if op_t is ast.Add:
                return lambda ns, _l=lk, _r=rv: ns[_l] + _r
            if op_t is ast.Mult:
                return lambda ns, _l=lk, _r=rv: ns[_l] * _r
        lf = _compile_flat_expr(left)
        rf = _compile_flat_expr(right)
        op = _BIN_OPS[op_t]
        return lambda ns, _op=op, _l=lf, _r=rf: _op(_l(ns), _r(ns))
    return _compile_node(node)


def _compile_leaf_cmp(node: ast.Compare) -> Callable[[dict[str, Any]], bool]:
    """Compile a 1-op comparison whose sides are leaf expressions without sub-calls."""
    left, right = node.left, node.comparators[0]
    op_t = type(node.ops[0])
    if isinstance(left, ast.Name) and isinstance(right, ast.Constant):
        key, const = left.id, right.value
        if op_t is ast.GtE:
            return lambda ns, _k=key, _c=const: ns[_k] >= _c
        if op_t is ast.Gt:
            return lambda ns, _k=key, _c=const: ns[_k] > _c
        if op_t is ast.LtE:
            return lambda ns, _k=key, _c=const: ns[_k] <= _c
        if op_t is ast.Lt:
            return lambda ns, _k=key, _c=const: ns[_k] < _c
        if op_t is ast.Eq:
            return lambda ns, _k=key, _c=const: ns[_k] == _c
        if op_t is ast.NotEq:
            return lambda ns, _k=key, _c=const: ns[_k] != _c
    if isinstance(left, ast.Name) and isinstance(right, ast.Name):
        lk, rk = left.id, right.id
        if op_t is ast.GtE:
            return lambda ns, _l=lk, _r=rk: ns[_l] >= ns[_r]
        if op_t is ast.Gt:
            return lambda ns, _l=lk, _r=rk: ns[_l] > ns[_r]
        if op_t is ast.LtE:
            return lambda ns, _l=lk, _r=rk: ns[_l] <= ns[_r]
        if op_t is ast.Lt:
            return lambda ns, _l=lk, _r=rk: ns[_l] < ns[_r]
        if op_t is ast.Eq:
            return lambda ns, _l=lk, _r=rk: ns[_l] == ns[_r]
        if op_t is ast.NotEq:
            return lambda ns, _l=lk, _r=rk: ns[_l] != ns[_r]
    if isinstance(left, ast.Call) and isinstance(right, ast.Constant):
        a0, a1, const = left.args[0].value, left.args[1].value, right.value
        if op_t is ast.GtE:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) >= _c
        if op_t is ast.Gt:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) > _c
        if op_t is ast.LtE:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) <= _c
        if op_t is ast.Lt:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) < _c
        if op_t is ast.Eq:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) == _c
        if op_t is ast.NotEq:
            return lambda ns, _a0=a0, _a1=a1, _c=const: ns["_at"](_a0, _a1) != _c
    if isinstance(left, ast.BinOp) and isinstance(right, ast.Constant):
        bl, br, const = left.left, left.right, right.value
        bop_t = type(left.op)
        if isinstance(bl, ast.Name) and isinstance(br, ast.Name):
            lk, rk = bl.id, br.id
            if bop_t is ast.Div:
                if op_t is ast.GtE:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] >= _c
                if op_t is ast.Gt:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] > _c
                if op_t is ast.LtE:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] <= _c
                if op_t is ast.Lt:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] < _c
                if op_t is ast.Eq:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] == _c
                if op_t is ast.NotEq:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] / ns[_r] != _c
            if bop_t is ast.Sub:
                if op_t is ast.GtE:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] >= _c
                if op_t is ast.Gt:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] > _c
                if op_t is ast.LtE:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] <= _c
                if op_t is ast.Lt:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] < _c
                if op_t is ast.Eq:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] == _c
                if op_t is ast.NotEq:
                    return lambda ns, _l=lk, _r=rk, _c=const: ns[_l] - ns[_r] != _c
    lf = _compile_flat_expr(left)
    rf = _compile_flat_expr(right)
    op = _CMP_OPS[op_t]
    return lambda ns, _op=op, _l=lf, _r=rf: _op(_l(ns), _r(ns))


def _compile_compare(node: ast.Compare) -> Callable[[dict[str, Any]], bool]:
    if len(node.ops) == 1:
        return _compile_leaf_cmp(node)

    left, mid, right = node.left, node.comparators[0], node.comparators[1]
    if len(node.ops) == 2 and isinstance(left, ast.Constant) and isinstance(mid, ast.Name) and isinstance(right, ast.Constant):
        c0, key, c1 = left.value, mid.id, right.value
        op0_t, op1_t = type(node.ops[0]), type(node.ops[1])
        if op0_t is ast.Lt and op1_t is ast.Lt:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 < ns[_k] < _c1
        if op0_t is ast.LtE and op1_t is ast.LtE:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 <= ns[_k] <= _c1
        if op0_t is ast.LtE and op1_t is ast.Lt:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 <= ns[_k] < _c1
        if op0_t is ast.Lt and op1_t is ast.LtE:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 < ns[_k] <= _c1
        if op0_t is ast.Gt and op1_t is ast.Gt:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 > ns[_k] > _c1
        if op0_t is ast.GtE and op1_t is ast.GtE:
            return lambda ns, _c0=c0, _k=key, _c1=c1: _c0 >= ns[_k] >= _c1

    left_fn = _compile_flat_expr(left)
    ops = [_CMP_OPS[type(o)] for o in node.ops]
    comps = [_compile_flat_expr(c) for c in node.comparators]

    def _chained(ns: dict[str, Any]) -> bool:
        cur = left_fn(ns)
        for op, comp in zip(ops, comps, strict=True):
            nxt = comp(ns)
            if not op(cur, nxt):
                return False
            cur = nxt
        return True

    return _chained


def _compile_node(node: ast.AST) -> Callable[[dict[str, Any]], Any]:
    if isinstance(node, ast.Compare):
        return _compile_compare(node)
    if isinstance(node, ast.Name):
        key = node.id
        return lambda ns, _k=key: ns[_k]
    if isinstance(node, ast.Call):
        arg0 = node.args[0].value
        arg1 = node.args[1].value
        return lambda ns, _a0=arg0, _a1=arg1: ns["_at"](_a0, _a1)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.Not):
            inner = node.operand
            if isinstance(inner, ast.Name):
                key = inner.id
                return lambda ns, _k=key: not ns[_k]
            if isinstance(inner, ast.Call):
                arg0, arg1 = inner.args[0].value, inner.args[1].value
                return lambda ns, _a0=arg0, _a1=arg1: not ns["_at"](_a0, _a1)
            if isinstance(inner, ast.Compare) and _is_leaf_expr(inner.left) and all(_is_leaf_expr(c) for c in inner.comparators):
                cmp_fn = _compile_compare(inner)
                return lambda ns, _f=cmp_fn: not _f(ns)
            operand = _compile_node(inner)
            return lambda ns, _x=operand: not _x(ns)
        op = _UNARY_OPS[type(node.op)]
        operand = _compile_flat_expr(node.operand)
        return lambda ns, _op=op, _x=operand: _op(_x(ns))
    if isinstance(node, ast.BoolOp):
        values = node.values
        is_and = isinstance(node.op, ast.And)
        if len(values) == 2:
            v0, v1 = values
            if isinstance(v0, ast.Name):
                k0 = v0.id
                rhs = _compile_node(v1)
                if is_and:
                    return lambda ns, _k0=k0, _rhs=rhs: ns[_k0] and _rhs(ns)
                return lambda ns, _k0=k0, _rhs=rhs: ns[_k0] or _rhs(ns)
            if isinstance(v0, ast.UnaryOp) and isinstance(v0.op, ast.Not) and isinstance(v0.operand, ast.Name):
                k0 = v0.operand.id
                rhs = _compile_node(v1)
                if is_and:
                    return lambda ns, _k0=k0, _rhs=rhs: (not ns[_k0]) and _rhs(ns)
                return lambda ns, _k0=k0, _rhs=rhs: (not ns[_k0]) or _rhs(ns)
        preds = [_compile_node(v) for v in values]
        if is_and:
            if len(preds) == 2:
                p0, p1 = preds
                return lambda ns, _p0=p0, _p1=p1: _p0(ns) and _p1(ns)
            if len(preds) == 3:
                p0, p1, p2 = preds
                return lambda ns, _p0=p0, _p1=p1, _p2=p2: _p0(ns) and _p1(ns) and _p2(ns)

            def _and(ns: dict[str, Any]) -> Any:
                val: Any = True
                for pred in preds:
                    val = pred(ns)
                    if not val:
                        return val
                return val

            return _and
        if len(preds) == 2:
            p0, p1 = preds
            return lambda ns, _p0=p0, _p1=p1: _p0(ns) or _p1(ns)
        if len(preds) == 3:
            p0, p1, p2 = preds
            return lambda ns, _p0=p0, _p1=p1, _p2=p2: _p0(ns) or _p1(ns) or _p2(ns)

        def _or(ns: dict[str, Any]) -> Any:
            val: Any = False
            for pred in preds:
                val = pred(ns)
                if val:
                    return val
            return val

        return _or
    if isinstance(node, ast.Constant):
        val = node.value
        return lambda ns, _v=val: _v
    return _compile_flat_expr(node)


def compile_filter(expr: str) -> CompiledFilter:
    """Compile a filter expression into a reusable :class:`CompiledFilter`.

    Raises :class:`FilterError` if the expression is empty, unparseable, uses
    disallowed syntax, or references unknown names.
    """
    if expr is None or not str(expr).strip():
        raise FilterError("Empty filter expression.")
    source = str(expr).strip()
    rewritten = _rewrite_at_tokens(source)
    try:
        tree = ast.parse(rewritten, mode="eval")
        _validate(tree, source)
        evaluator = _compile_root_evaluator(tree.body, source)
    except (SyntaxError, RecursionError) as e:
        raise FilterError(f"Could not compile filter {source!r}: {e}") from e
    return CompiledFilter(source=source, _fn=evaluator)
