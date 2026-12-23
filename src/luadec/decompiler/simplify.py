"""Fold value-producing control flow without speculating across side effects."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .ast import Expr, Statement, invert


def _assignment(s: Statement) -> bool:
    return s.kind == "assign" and len(s.lhs) == len(s.rhs) == 1 and s.lhs[0].kind == "reg"


def _same(a: Expr, b: Expr) -> bool:
    return a.kind == b.kind == "reg" and a.text == b.text


def _reads(expr: Expr, dst: Expr) -> bool:
    return any(e.kind in ("reg", "capture") and e.text == dst.text for e in expr.walk())


def _as_test(expr: Expr) -> tuple[Expr, bool]:
    if expr.kind == "un" and expr.text == "not ":
        return expr.args[0], False
    return expr, True


def _guard(stmt: Statement, dst: Expr, label: int | None) -> tuple[Expr, bool] | None:
    """Recognize a conditional arm whose successful value skips the default."""
    if stmt.kind != "if" or stmt.other:
        return None
    body = stmt.body
    if len(body) == 1 and body[0].kind == "if" and not body[0].other and len(body[0].body) == 2:
        gate = body[0]
        assign, jump = gate.body
        test, positive = _as_test(gate.rhs[0])
        if not _assignment(assign) or not _same(test, assign.rhs[0]):
            return None
    elif (
        len(body) == 2
        and _assignment(body[0])
        and body[1].kind == "if"
        and not body[1].other
        and len(body[1].body) == 1
    ):
        assign, gate = body
        jump = gate.body[0]
        test, positive = _as_test(gate.rhs[0])
        if not _same(test, dst):
            return None
    else:
        return None
    if jump.kind != "goto" or jump.dest != label or not _same(assign.lhs[0], dst):
        return None
    value = assign.rhs[0].single()
    if positive:
        return Expr("bin", "and", (stmt.rhs[0], value)), True
    return Expr("bin", "or", (invert(stmt.rhs[0]), value)), False


def _diamonds(items: list[Statement], counts: Counter[int], volatile: set[str]) -> None:
    """An arm can be folded only when it accounts for every use of the join label."""
    at = 1
    while at < len(items):
        label = items[at]
        fallback = items[at - 1]
        if label.kind != "label" or label.dest is None or not _assignment(fallback):
            at += 1
            continue
        dst = fallback.lhs[0]
        value = fallback.rhs[0].single()
        if dst.text in volatile or _reads(value, dst):
            at += 1
            continue
        start = at - 1
        while start and (arm := _guard(items[start - 1], dst, label.dest)):
            guard, positive = arm
            if _reads(guard, dst):
                break
            value = Expr("bin", "or" if positive else "and", (guard, value))
            start -= 1
        if at - 1 - start == counts[label.dest] and start != at - 1:
            items[start : at + 1] = [replace(fallback, rhs=(value,), start=items[start].start)]
            at = start + 1
        else:
            at += 1


def _group(
    items: list[Statement],
    volatile: set[str],
    named: set[str],
    historical: bool,
    retained: set[tuple[int, int]],
) -> None:
    result: list[Statement] = []
    for s in items:
        if s.kind == "if" and not s.other and len(s.body) == 1 and _assignment(s.body[0]):
            test, positive = _as_test(s.rhs[0])
            write = s.body[0]
            if (
                test.kind == "reg"
                and test.text not in volatile
                and _same(write.lhs[0], test)
                and not _reads(write.rhs[0], test)
            ):
                value = write.rhs[0].single()
                left = test
                start = s.start
                if (
                    result
                    and _assignment(result[-1])
                    and _same(result[-1].lhs[0], test)
                    and result[-1].rhs[0].kind != "literal"
                ):
                    start = result[-1].start
                    left = result.pop().rhs[0].single()
                expr = Expr("bin", "and" if positive else "or", (left, value))
                s = replace(write, rhs=(expr,), start=start)
        if (
            s.kind == "return"
            and len(s.rhs) == 1
            and result
            and _assignment(result[-1])
            and _same(result[-1].lhs[0], s.rhs[0])
            and not (historical and result[-1].rhs[0].kind in ("call", "method"))
            and (result[-1].pc, s.pc) not in retained
            and s.rhs[0].text not in named
            and s.rhs[0].text not in volatile
        ):
            s.start = result[-1].start
            s.rhs = (result.pop().rhs[0].single(),)
        if s.kind in ("if", "while", "repeat"):
            test = s.rhs[0]
            if (
                test.kind == "un"
                and test.text == "not "
                and test.args[0].kind == "bin"
                and test.args[0].text in ("and", "or")
                and any(x.kind == "un" and x.text == "not " for x in test.args[0].args)
            ):
                sub = test.args[0]
                s.rhs = (
                    Expr(
                        "bin",
                        "and" if sub.text == "or" else "or",
                        tuple(invert(x) for x in sub.args),
                    ),
                )
        result.append(s)
    items[:] = result


def _disabled(items: list[Statement], counts: Counter[int], dead: frozenset[int]) -> None:
    """Retain a LuaJIT dead arm behind a literal guard, with no fake live edge."""
    out: list[Statement] = []
    at = 0
    while at < len(items):
        jump = items[at]
        at += 1
        if jump.kind != "goto" or jump.dest is None:
            out.append(jump)
            continue
        start = at
        while at < len(items) and all(
            s.pc in dead and s.kind not in ("goto", "label") for s in items[at].walk()
        ):
            at += 1
        if at == start:
            out.append(jump)
            continue
        disabled = items[start:at]
        # The target may belong to an outer block. Retain that transfer
        # and its label, but never turn the dead suffix into a live branch
        # merely because a synthetic skip flag has an unknown value.
        if (
            at < len(items)
            and items[at].kind == "label"
            and items[at].dest == jump.dest
            and counts[jump.dest] == 1
        ):
            at += 1
        else:
            out.append(jump)
        out.append(
            Statement(
                "if", jump.pc, rhs=(Expr("literal", "false"),), body=disabled, start=jump.start
            )
        )
    items[:] = out


def simplify(
    items: list[Statement],
    volatile: set[str],
    named: set[str],
    *,
    retained: set[tuple[int, int]],
    historical: bool = False,
    jit_dead: frozenset[int] = frozenset(),
) -> set[int]:
    counts = Counter(
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    )

    def visit(body: list[Statement]) -> None:
        for stmt in body:
            if stmt.body:
                visit(stmt.body)
            if stmt.other:
                visit(stmt.other)
        if jit_dead:
            _disabled(body, counts, jit_dead)
        _diamonds(body, counts, volatile)
        _group(body, volatile, named, historical, retained)

    visit(items)
    return {
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    }
