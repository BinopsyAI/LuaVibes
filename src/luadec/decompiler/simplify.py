"""Fold value-producing control flow without speculating across side effects."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .ast import Expr, Statement, invert, truth
from .fold import Folder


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


def _guard(
    stmt: Statement, dst: Expr, label: int | None, folder: Folder
) -> tuple[Expr, bool] | None:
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
        and len(body[1].body) in (1, 2)
    ):
        assign, gate = body
        jump = gate.body[-1]
        test, positive = _as_test(gate.rhs[0])
        if len(gate.body) == 1:
            if not _same(test, dst):
                return None
        else:
            # TESTSET may copy a literal through a separate scratch slot.
            # Its only reads must be the test and its paired edge copy.
            copy = gate.body[0]
            tmp = assign.lhs[0]
            ssa = folder.ssa
            definition = ssa.writes[assign.pc].get(tmp.reg)
            if (
                not _assignment(copy)
                or not _same(test, tmp)
                or not _same(copy.rhs[0], tmp)
                or assign.rhs[0].kind != "literal"
                or tmp.text in folder.local_names
                or folder.observed(tmp, gate.pc)
                or not ssa.cfg.code[gate.pc].test_copy
                or definition is None
                or ssa.uses.get(definition) != [gate.pc, gate.pc + 1]
            ):
                return None
            assign = replace(copy, rhs=assign.rhs)
    else:
        return None
    if jump.kind != "goto" or jump.dest != label or not _same(assign.lhs[0], dst):
        return None
    value = assign.rhs[0].single()
    if positive:
        return Expr("bin", "and", (stmt.rhs[0], value)), True
    return Expr("bin", "or", (invert(stmt.rhs[0]), value)), False


def _diamonds(
    items: list[Statement], counts: Counter[int], folder: Folder, follow: Statement | None
) -> None:
    """Internal labels require all uses. A shared outer join can survive one arm."""
    at = 1
    while at < len(items):
        label = items[at]
        fallback = items[at - 1]
        if label.kind != "label" or label.dest is None or not _assignment(fallback):
            at += 1
            continue
        dst = fallback.lhs[0]
        value = fallback.rhs[0].single()
        if folder.observed(dst, fallback.pc) or _reads(value, dst):
            at += 1
            continue
        start = at - 1
        while start and (arm := _guard(items[start - 1], dst, label.dest, folder)):
            guard, positive = arm
            value = Expr("bin", "or" if positive else "and", (guard, value))
            start -= 1
            # The earliest guard can read the previous value. An earlier
            # assignment must then stay outside the combined expression.
            if _reads(guard, dst):
                break
        removed = at - 1 - start
        if removed and (label is follow or removed == counts[label.dest]):
            counts[label.dest] -= removed
            items[start : at + 1] = [replace(fallback, rhs=(value,), start=items[start].start)]
            at = start + 1
        else:
            at += 1


def _condition(test: Expr) -> Expr:
    """Choose the polarity with fewer negations in a truth-only context.

    Keep short-circuit order and never exchange less-than with greater-or-equal.
    These rules do not apply to value-producing and/or expressions.
    """
    pending = [test]
    order = []
    while pending:
        part = pending.pop()
        order.append(part)
        if (part.kind == "un" and part.text == "not ") or (
            part.kind == "bin" and part.text in ("and", "or")
        ):
            pending.extend(part.args)
    choices: dict[int, tuple[Expr, int, Expr, int]] = {}
    for part in reversed(order):
        if part.kind == "un" and part.text == "not ":
            yes, pos, no, neg = choices[id(part.args[0])]
            choices[id(part)] = no, neg, yes, pos
        elif part.kind == "bin" and part.text in ("and", "or"):
            left, lp, inv_left, ln = choices[id(part.args[0])]
            right, rp, inv_right, rn = choices[id(part.args[1])]
            yes = replace(part, args=(left, right))
            pos = lp + rp
            if ln + rn <= pos + 1:
                no = Expr("bin", "or" if part.text == "and" else "and", (inv_left, inv_right))
                neg = ln + rn
            else:
                no, neg = invert(yes), pos + 1
            choices[id(part)] = yes, pos, no, neg
        else:
            inverse = invert(part)
            choices[id(part)] = part, 0, inverse, int(inverse.kind == "un")
    return choices[id(test)][0]


def _logical_value(expr: Expr) -> Expr:
    """Simplify boolean subexpressions while keeping the actual short-circuit value."""
    if expr.kind == "un" and expr.text == "not ":
        equivalent = _condition(expr)
        if truth(equivalent) is equivalent:
            return equivalent
    elif expr.kind == "bin" and expr.text in ("and", "or"):
        left, right = map(_logical_value, expr.args)
        if left is not expr.args[0] or right is not expr.args[1]:
            return replace(expr, args=(left, right))
    return expr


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
            s.rhs = (_condition(s.rhs[0]),)
        elif not historical and s.kind in ("assign", "return"):
            s.rhs = tuple(_logical_value(e) for e in s.rhs)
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
    folder: Folder,
    named: set[str],
    *,
    retained: set[tuple[int, int]],
    historical: bool = False,
    jit_dead: frozenset[int] = frozenset(),
) -> set[int]:
    counts = Counter(
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    )

    consumed: set[int] = set()

    def visit(body: list[Statement], follow: Statement | None = None) -> None:
        # The join after an if is also the natural successor of both its
        # arms. It is not the successor of a loop body or a closing scope.
        for i, stmt in enumerate(body):
            after = body[i + 1] if i + 1 < len(body) else follow
            join = after if stmt.kind == "if" and after and after.kind == "label" else None
            if stmt.body:
                visit(stmt.body, join)
            if stmt.other:
                visit(stmt.other, join)
        if (
            follow
            and follow.dest is not None
            and body
            and body[-1].kind == "goto"
            and body[-1].dest == follow.dest
        ):
            # An arm already flows to the join after the containing if.
            body.pop()
            counts[follow.dest] -= 1
            if not counts[follow.dest]:
                consumed.add(follow.dest)
        if follow and follow.dest is not None and counts[follow.dest]:
            body.append(follow)
        else:
            follow = None
        if jit_dead:
            _disabled(body, counts, jit_dead)
            if follow and follow.dest is not None and body[-1] is not follow:
                counts[follow.dest] = 0
        _diamonds(body, counts, folder, follow)
        # A fallback can itself end in a short circuit (e.g. a and b
        # or read() or default). Folding that inner assignment exposes
        # the enclosing diamond at the next label.
        before = len(body)
        _group(body, folder.captured, named, historical, retained)
        if len(body) < before:
            _diamonds(body, counts, folder, follow)
        if follow and follow.dest is not None:
            if body and body[-1] is follow:
                body.pop()
            elif not counts[follow.dest]:
                consumed.add(follow.dest)
        if consumed:
            body[:] = [s for s in body if s.kind != "label" or s.dest not in consumed]

    visit(items)
    return {
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    }
