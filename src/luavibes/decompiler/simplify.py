"""Fold value-producing control flow without speculating across side effects."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from functools import cache
from itertools import pairwise

from ..analysis import Value
from ..opcodes import Instruction
from ..opcodes.tables import COMPARE
from .assignments import upvalue_field_tables
from .ast import Expr, Statement, invert, truth
from .bindings import close_level
from .fold import Folder, _single_value
from .structure import _test_pair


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
    stmt: Statement, dst: Expr, label: int | None, folder: Folder, reads_default: bool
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
        # The fallback can read the old destination when TESTSET copies
        # only on success. An unconditional write before the test would
        # instead expose the new value on the failed path.
        if reads_default and _same(assign.lhs[0], dst):
            return None
        jump = gate.body[-1]
        test, positive = _as_test(gate.rhs[0])
        if len(gate.body) == 1:
            if not _same(test, dst):
                return None
        else:
            # A temporary can feed a test and its paired copy. LuaJIT
            # also uses this shape after a call or field lookup. Inline
            # only if the value is consumed exactly once on this path.
            copy = gate.body[0]
            tmp = assign.lhs[0]
            ssa = folder.ssa
            definition = ssa.writes[assign.pc].get(tmp.reg)
            if (
                not _assignment(copy)
                or not _same(test, tmp)
                or not _same(copy.rhs[0], tmp)
                or (
                    assign.rhs[0].kind != "literal"
                    and (
                        not folder.paired_tests
                        or assign.last + 1 != gate.start
                        or (assign.pc, gate.pc) in folder.guidance.retain
                        or assign.rhs[0].kind in ("wrapped", "function")
                    )
                )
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


def _nested_field_guard(
    arm: Statement, default: Statement, label: Statement, store: Statement, folder: Folder
) -> Expr | None:
    """Recover chained tests whose private value feeds a named field."""
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    dst = default.lhs[0]
    start, end = arm.start, label.start
    if (
        not 0 <= start < default.start <= default.last == end - 1
        or not end == store.pc < len(code)
        or end - start > 64
        or store.kind != "assign"
        or len(store.lhs) != 1
        or store.lhs[0].kind != "field"
        or len(store.rhs) != 1
        or not _same(store.rhs[0], dst)
        or dst.text in folder.local_names
        or _reads(default.rhs[0], dst)
        or code[end].name != "SETFIELD"
        or code[end].k
        or code[end].a + 1 != code[end].c
        or code[end].c != dst.reg
        or folder.observed(dst, end)
        or folder.jit
        or not code[end].modern
        or (phi := ssa.phis.get(end, {}).get(dst.reg)) is None
        or ssa.reads[end].get(dst.reg) != phi.value
        or ssa.uses.get(phi.value) != [end]
        or not ssa.private_join(phi, start, end)
        or any(reg > dst.reg for reg in cfg.blocks[end].live_in)
    ):
        return None
    for pc in range(start, end):
        if (
            code[pc].name in ("CLOSE", "TBC")
            or any(reg < dst.reg for reg in cfg.effects[pc].writes)
            or (folder.visible and folder.visible[pc] >> dst.reg)
            or (
                pc > start
                and (block := cfg.blocks.get(pc)) is not None
                and any(
                    pred < 0 or not start < cfg.blocks[pred].stop <= end
                    for pred in block.predecessors
                )
            )
        ):
            return None

    tests: list[Expr] = []
    expected = start
    prefix: list[Statement] = []
    while arm.kind == "if" and not arm.other and len(arm.rhs) == 1 and arm.body:
        if not (
            expected == (prefix[0].start if prefix else arm.start)
            and expected <= arm.start <= arm.pc < arm.last < default.start
            and arm.last == arm.pc + 1
            and code[arm.last].name == "JMP"
            and code[arm.last].target == default.start
            and (code[arm.pc].name == "TEST" or code[arm.pc].semantic in COMPARE)
        ):
            return None
        test = arm.rhs[0]
        predicate = arm
        for tmp in reversed(prefix):
            if (
                not _assignment(tmp)
                or tmp.lhs[0].reg < dst.reg
                or any(
                    (tmp.pc, node.pc) in folder.retained_slots
                    for node in test.walk()
                    if node.reg == tmp.lhs[0].reg
                )
                or (inlined := folder.inline_temporary(tmp, predicate, test)) is None
            ):
                return None
            test = inlined
            predicate = replace(predicate, start=tmp.start, rhs=(test,))
        if (
            predicate.start < arm.start
            and code[arm.pc].name == "EQK"
            and test.kind == "bin"
            and test.text in ("==", "~=")
            and test.args[1].kind == "literal"
            and test.args[0].kind != "literal"
            and folder._constant_order(replace(predicate, last=arm.pc - 1), arm.pc, code[arm.pc].b)
            == "key"
        ):
            test = replace(test, args=(test.args[1], test.args[0]))
        tests.append(replace(test, span=(predicate.start, arm.last)))
        expected = arm.last + 1
        body = arm.body
        if body[-1].kind == "if" and body[-1].last == default.start - 1:
            break
        prefix, arm = body[:-1], body[-1]
    else:
        return None

    if len(body) != 2:
        return None
    value, gate = body
    if (
        not _assignment(value)
        or not _same(value.lhs[0], dst)
        or value.lhs[0].reg != dst.reg
        or value.start != expected
        or not value.last + 1 == gate.start == gate.pc
        or gate.last != gate.pc + 1
        or gate.other
        or len(gate.body) != 1
        or gate.body[0].kind != "goto"
        or gate.body[0].dest != label.dest
        or len(gate.rhs) != 1
        or not _same(gate.rhs[0], dst)
        or code[gate.pc].name != "TEST"
        or code[gate.pc].a != dst.reg
        or not code[gate.pc].k
        or code[gate.last].name != "JMP"
        or code[gate.last].target != end
        or (chosen := ssa.writes[value.pc].get(dst.reg)) is None
        or ssa.reads[gate.pc].get(dst.reg) != chosen
        or phi.incoming.get(cfg.owner[gate.last]) != chosen
    ):
        return None
    result = _single_value(value)
    for test in reversed(tests):
        result = Expr("bin", "and", (test, result))
    if any(
        node.reg >= dst.reg or node.kind in ("function", "wrapped", "raw")
        for expr in (result, default.rhs[0])
        for node in expr.walk()
    ):
        return None
    return result


def _diamonds(
    items: list[Statement], counts: Counter[int], folder: Folder, follow: Statement | None
) -> None:
    """Internal labels require all uses. A shared outer join can survive one arm."""
    if counts and folder.register_windows:
        _guarded_values(items, counts, folder)
    at = 1
    while at < len(items):
        label = items[at]
        fallback = items[at - 1]
        if label.kind != "label" or label.dest is None or not _assignment(fallback):
            at += 1
            continue
        dst = fallback.lhs[0]
        value = _single_value(fallback)
        reads_default = _reads(value, dst)
        if folder.observed(dst, fallback.pc) or (reads_default and not folder.paired_tests):
            at += 1
            continue
        start = at - 1
        while start and (arm := _guard(items[start - 1], dst, label.dest, folder, reads_default)):
            guard, positive = arm
            value = Expr("bin", "or" if positive else "and", (guard, value))
            start -= 1
            # The earliest guard can read the previous value. An earlier
            # assignment must then stay outside the combined expression.
            if _reads(guard, dst):
                break
        if (
            start == at - 1
            and counts[label.dest] == 1
            and start > 0
            and at + 1 < len(items)
            and (
                field_guard := _nested_field_guard(
                    items[start - 1], fallback, label, items[at + 1], folder
                )
            )
            is not None
        ):
            start -= 1
            value = Expr("bin", "or", (field_guard, value))
        removed = at - 1 - start
        if removed and (label is follow or removed == counts[label.dest]):
            counts[label.dest] -= removed
            items[start : at + 1] = [replace(fallback, rhs=(value,), start=items[start].start)]
            at = start + 1
        else:
            at += 1


def _jit_table_tail(
    items: list[Statement], end: int, folder: Folder, live: bool
) -> tuple[int, Statement] | None:
    """Find a completed constructor or a single elided named reservation."""
    jit = folder.jit
    assert jit is not None
    last = items[end - 1]
    if _assignment(last) and last.rhs[0].kind == "table":
        return end - 1, last
    if (
        live
        or end < 2
        or last.kind != "assign"
        or not len(last.lhs) == len(last.rhs) == 1
        or last.pc < 0
    ):
        return None
    left = last.lhs[0]
    code = folder.ssa.cfg.code
    op = code[last.pc]
    if (
        left.kind not in ("field", "index")
        or op.name != "SETTABLE"
        or op.b < op.rk_base
        or not isinstance(jit.constants[op.b - op.rk_base], bytes)
        or op.c != op.a + 1
    ):
        return None
    at = end - 2
    temp = None
    if _assignment(items[at]) and items[at].lhs[0].reg == op.c:
        temp = items[at]
        at -= 1
        if at < 0:
            return None
    init = items[at]
    field_start = temp.start if temp else last.start
    if (
        not _assignment(init)
        or not 0 <= init.start == init.pc == init.last == field_start - 1
        or jit.templates.get(init.pc) != []
        or jit.jit_tables[init.pc].capacity
        or init.rhs[0].kind != "table"
        or not _same(init.lhs[0], left.args[0])
        or init.lhs[0].reg != op.a
        or (owner := folder.ssa.writes[init.pc].get(op.a)) is None
        or folder.ssa.reads[last.pc].get(op.a) != owner
        or folder.local_starts.get(owner, last.pc + 1) <= last.pc
        or set(folder.ssa.uses.get(owner, ())) != {last.pc}
        or not folder._private_fill(init.pc, last.pc, op.a)
        or folder._field_order(replace(last, start=field_start, last=last.pc - 1), last) == "key"
    ):
        return None
    value = (
        folder.inline_temporary(temp, last, last.rhs[0])
        if temp is not None
        else last.rhs[0].single()
    )
    if value is None or value.kind == "literal":
        return None
    # The dump erased the sole named reservation. Keep its write inside
    # the allocation using the same private value and the same field order.
    pair = Expr(
        "pair",
        left.text,
        (*left.args[1:], value.single()),
        pc=last.pc,
        span=(field_start, last.last),
    )
    table = replace(init.rhs[0], args=(pair,))
    return at, replace(init, rhs=(table,), last=last.last)


def _jit_table_arm(
    arm: Statement, dst: Expr, label: Statement, after: int, folder: Folder
) -> tuple[Expr, int, Value] | None:
    """Prove that only the successful producer reaches the result join."""
    jit = folder.jit
    assert jit is not None
    ssa = folder.ssa
    code = ssa.cfg.code
    reg = dst.reg
    if arm.kind != "if" or arm.other or len(arm.body) != 2 or len(arm.rhs) != 1:
        return None
    producer, gate = arm.body
    operand, positive = _as_test(arm.rhs[0])
    if (
        not _assignment(producer)
        or producer.lhs[0].reg != reg
        or not 0 <= operand.reg < reg
        or not arm.start == arm.pc == arm.last - 1 == producer.start - 2
        or not producer.last + 1 == gate.start == gate.pc == gate.last - 1 == after - 2
        or (code[arm.pc].name, code[arm.pc].a, code[arm.pc].c)
        != ("TEST", operand.reg, int(not positive))
        or (code[gate.pc].name, code[gate.pc].a, code[gate.pc].c) != ("TEST", reg, 1)
        or code[arm.last].name != "JMP"
        or code[arm.last].target != after
        or jit.jit_jump_bases.get(jit.native_pcs[arm.last]) != reg
        or code[gate.last].name != "JMP"
        or code[gate.last].target != label.start
        or jit.jit_jump_bases.get(jit.native_pcs[gate.last]) != reg + 1
        or (chosen := ssa.writes[producer.pc].get(reg)) is None
        or ssa.reads[gate.pc].get(reg) != chosen
        or (producer.pc, gate.pc) in folder.guidance.retain
        or (producer.pc, gate.pc) in folder.retained_slots
        or (guard := _guard(arm, dst, label.dest, folder, False)) is None
        or not guard[1]
    ):
        return None
    return replace(guard[0], span=(arm.start, gate.last)), ssa.cfg.owner[gate.last], chosen


def jit_table_fallbacks(items: list[Statement], folder: Folder, *, live: bool) -> set[int]:
    """Rejoin a lazy constructor once deferred field reconstruction has run."""
    ssa = folder.ssa
    cfg = ssa.cfg
    counts = Counter(
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    )

    def visit(body: list[Statement]) -> None:
        out: list[Statement] = []
        for label in body:
            if label.body:
                visit(label.body)
            if label.other:
                visit(label.other)
            out.append(label)
            join = label.start
            if (
                label.kind != "label"
                or label.dest is None
                or not counts[label.dest]
                or len(out) < 3
            ):
                continue
            found = _jit_table_tail(out, len(out) - 1, folder, live)
            if found is None:
                continue
            at, fallback = found
            dst = fallback.lhs[0]
            reg = dst.reg
            alloc = fallback.pc
            if (
                reg < 0
                or not 0 <= alloc == fallback.start <= fallback.last == join - 1
                or cfg.code[alloc].name != "NEWTABLE"
                or folder.observed(dst, join)
                or (phi := ssa.phis.get(join, {}).get(reg)) is None
                or (owner := ssa.writes[alloc].get(reg)) is None
                or any(r > reg for r in cfg.blocks[join].live_in)
            ):
                continue
            after = alloc
            value = _single_value(fallback)
            incoming = {cfg.owner[fallback.last]: owner}
            start = at
            while start and join - out[start - 1].start <= 128:
                arm = out[start - 1]
                match = _jit_table_arm(arm, dst, label, after, folder)
                if match is None:
                    break
                guard, pred, definition = match
                incoming[pred] = definition
                value = Expr("bin", "or", (guard, value))
                start -= 1
                after = arm.start
            # No bypass can enter the expression or contribute a different
            # result. All writes belong to its scratch window.
            if (
                at - start != counts[label.dest]
                or incoming != phi.incoming
                or set(incoming) != set(cfg.blocks[join].predecessors)
                or any(
                    e.reg >= reg or e.kind in ("function", "raw", "wrapped") for e in value.walk()
                )
                or any(
                    cfg.code[pc].name == "CLOSE"
                    or any(r < reg for r in cfg.effects[pc].writes)
                    or (folder.visible and folder.visible[pc] >> reg)
                    or (
                        pc > after
                        and (block := cfg.blocks.get(pc)) is not None
                        and any(
                            pred < cfg.owner[after] or pred >= pc for pred in block.predecessors
                        )
                    )
                    for pc in range(after, join)
                )
            ):
                continue
            counts[label.dest] = 0
            out[start:] = [replace(fallback, rhs=(value,), start=after)]
        body[:] = out

    visit(items)
    return {dest for dest, count in counts.items() if count}


def _guarded_values(items: list[Statement], counts: Counter[int], folder: Folder) -> None:
    """Recognize a copied short-circuit result nested inside a Boolean choice."""
    # In (p or (x and q)) and v the three exits carry v, the original
    # falsy x, or false from a failed comparison. They cannot be merged
    # by simply materializing the predicate as a Boolean.
    cfg = folder.ssa.cfg
    out: list[Statement] = []
    width = 8 if folder.jit else 6
    for join in items:
        out.append(join)
        if (
            join.kind != "label"
            or join.dest is None
            or counts[join.dest] != (3 if folder.jit else 2)
            or len(out) < width
        ):
            continue
        outer, chosen, skip, *rest = out[-width:-1]
        if (
            outer.kind != "if"
            or outer.other
            or len(outer.body) != 2
            or not _assignment(chosen)
            or skip.kind != "goto"
            or skip.dest != join.dest
        ):
            continue
        gate, test = outer.body
        if (
            gate.kind != "if"
            or gate.other
            or len(gate.body) != 2
            or test.kind != "if"
            or test.other
            or len(test.body) != 1
            or test.body[0].kind != "goto"
            or not 0 <= gate.pc < skip.pc
            or not cfg.code[gate.pc].test_copy
        ):
            continue
        copy, done = gate.body
        ref, positive = _as_test(gate.rhs[0])
        if folder.jit:
            # LuaJIT keeps both Boolean loads and a jump between them.
            if positive:
                disabled, branch, label, fallback = rest
            else:
                label, fallback, branch, disabled = rest
            if (
                branch.kind != "goto"
                or branch.dest != join.dest
                or disabled.kind != "if"
                or disabled.rhs != (Expr("literal", "false"),)
                or disabled.other
                or not disabled.body
                or any(
                    s.kind not in ("assign", "raw") or cfg.owner[s.pc] in cfg.idom
                    for s in disabled.body
                )
            ):
                continue
        else:
            label, fallback = rest
        op, dst = cfg.code[gate.pc], chosen.lhs[0]
        terminal = (
            not folder.jit
            and 0 <= chosen.pc < fallback.pc < len(cfg.code)
            and cfg.code[chosen.pc].version == "5.4"
            and cfg.code[chosen.pc].name == "LFALSESKIP"
            and cfg.code[fallback.pc].name == "LOADTRUE"
            and chosen.rhs[0].kind == "literal"
            and chosen.rhs[0].text == "false"
            and chosen.start == chosen.last == chosen.pc
            and fallback.start == fallback.last == fallback.pc == chosen.pc + 1
            and label.start == fallback.pc
        )
        if (
            label.kind != "label"
            or label.dest is None
            or counts[label.dest] != 1
            or test.body[0].dest != label.dest
            or done.kind != "goto"
            or done.dest != join.dest
            or not _assignment(copy)
            or not _assignment(fallback)
            or not _same(ref, copy.rhs[0])
            or not _same(dst, copy.lhs[0])
            or not _same(dst, fallback.lhs[0])
            or (dst.reg, ref.reg) != (op.a, op.b)
            or fallback.rhs[0].kind != "literal"
            or fallback.rhs[0].text != ("true" if terminal or positive else "false")
            or folder.observed(dst, skip.pc)
            or gate.start != outer.last + 1
            or test.start != gate.last + 1
            or chosen.start != test.last + 1
            or chosen.last + int(not terminal) != skip.pc
            or join.start != skip.pc + (4 if folder.jit else 2 if terminal else 3)
            or any(
                close_level(cfg.code[pc]) >= 0 for pc in (outer.last, gate.last, test.last, skip.pc)
            )
        ):
            continue
        if terminal:
            phi = folder.ssa.phis.get(join.start, {}).get(dst.reg)
            if not phi or not folder.ssa.private_join(phi, outer.start, join.start):
                continue
            # The tail comparison already supplies the two Boolean
            # values. Keep the TESTSET's copied operand on its own edge.
            inner = Expr("bin", "or" if positive else "and", (ref, truth(_condition(test.rhs[0]))))
            value = Expr("bin", "and", (truth(_condition(outer.rhs[0])), inner))
        else:
            first, second = ("or", "and") if positive else ("and", "or")
            left = outer.rhs[0] if positive else invert(outer.rhs[0])
            comparison = test.rhs[0] if positive else invert(test.rhs[0])
            inner = Expr("bin", first, (ref, truth(_condition(comparison))))
            predicate = Expr("bin", second, (_condition(left), inner))
            value = Expr("bin", first, (predicate, _single_value(chosen)))
        out[-width:] = [replace(chosen, rhs=(value,), start=outer.start, last=join.start - 1)]
        counts[label.dest] = counts[join.dest] = 0
    items[:] = out


def _opposite_bools(left: Statement, right: Statement) -> bool:
    return (
        _assignment(left)
        and _assignment(right)
        and _same(left.lhs[0], right.lhs[0])
        and left.rhs[0].kind == right.rhs[0].kind == "literal"
        and {left.rhs[0].text, right.rhs[0].text} == {"true", "false"}
    )


def _boolean_exits(
    items: list[Statement],
    counts: Counter[int],
    follow: Statement | None,
    consumed: set[int],
) -> None:
    """Resolve a private true/false pair with a jump around the second load."""
    result: list[Statement] = []
    for pos, value in enumerate(items):
        join = items[pos + 1] if pos + 1 < len(items) else follow
        if len(result) < 4 or not join or join.kind != "label" or not _assignment(value):
            result.append(value)
            continue
        arm, default, skip, target = result[-4:]
        if (
            arm.kind != "if"
            or arm.other
            or not arm.body
            or not _opposite_bools(default, value)
            or skip.kind != "goto"
            or skip.dest is None
            or skip.dest != join.dest
            or target.kind != "label"
            or target.dest is None
            or counts[target.dest] != 1
        ):
            result.append(value)
            continue
        # A boolean result can depend on several short-circuit tests.
        # Keep every earlier statement inside the outer guard. Only the
        # literal fallback may appear in both arms.
        gate = arm if len(arm.body) == 1 else arm.body[-1]
        node = gate
        terms = []
        while node.kind == "if" and not node.other and len(node.body) == 1:
            terms.append(node.rhs[0])
            node = node.body[0]
        if not terms or node.kind != "goto" or node.dest != target.dest:
            result.append(value)
            continue
        test = terms[0]
        for term in terms[1:]:
            test = Expr("bin", "and", (test, term))
        choice = _test_pair(_condition(test), [value], [default], gate.pc)
        choice.start = gate.start
        if choice.kind == "if":
            choice.last = node.last
        if gate is not arm:
            choice = replace(arm, body=[*arm.body[:-1], choice], other=[replace(default)])
        counts[target.dest] = 0
        counts[skip.dest] -= 1
        if not counts[skip.dest]:
            consumed.add(skip.dest)
        result[-4:] = [choice]
    items[:] = [s for s in result if s.kind != "label" or s.dest not in consumed]


def _boolean_choice(arm: Statement, alternate: Statement, end: int) -> Statement | None:
    """Collapse a private branch assigning opposite booleans before a join."""
    node = arm
    terms: list[Expr] = []
    while node.kind == "if" and not node.other and len(node.body) == 1:
        terms.append(node.rhs[0])
        node = node.body[0]
    if node.kind != "if" or node.other or len(node.body) != 2:
        return None
    first, jump = node.body
    if jump.kind != "goto" or jump.dest != end or not _opposite_bools(first, alternate):
        return None
    test = node.rhs[0]
    for term in reversed(terms):
        test = Expr("bin", "and", (term, test))
    if first.rhs[0].text == "false":
        test = invert(test)
    return replace(alternate, rhs=(truth(_condition(test)),), start=arm.start)


def _private_joins(items: list[Statement], counts: Counter[int], folder: Folder) -> None:
    """Reduce private boolean exits and guarded literal defaults emitted by LuaJIT."""
    output: list[Statement] = []
    for label in items:
        end = label.dest
        if (
            label.kind != "label"
            or end is None
            or counts[end] != 1
            or len(output) < 2
            or not _assignment(output[-1])
            or output[-1].rhs[0].kind != "literal"
        ):
            output.append(label)
            continue
        arm, default = output[-2:]
        dst = default.lhs[0]
        if folder.observed(dst, default.pc) or dst.text in folder.local_names:
            output.append(label)
            continue
        choice = _boolean_choice(arm, default, end)
        if choice:
            counts[end] = 0
            output[-2:] = [choice]
            continue
        if (
            arm.kind == "if"
            and not arm.other
            and len(arm.body) > 2
            and all(_assignment(s) for s in arm.body[:-1])
        ):
            # The successful path may have an effectful prefix. Keep it
            # guarded, with only the literal fallback shared by the two arms.
            producer, gate = arm.body[-2:]
            if (
                _same(producer.lhs[0], dst)
                and gate.kind == "if"
                and not gate.other
                and len(gate.body) == 1
                and gate.body[0].kind == "goto"
                and gate.body[0].dest == end
            ):
                test, positive = _as_test(gate.rhs[0])
                if _same(test, dst):
                    value = Expr(
                        "bin",
                        "or" if positive else "and",
                        (producer.rhs[0].single(), default.rhs[0]),
                    )
                    merged = replace(producer, rhs=(value,), last=default.last)
                    counts[end] = 0
                    output[-2:] = [replace(arm, body=[*arm.body[:-2], merged], other=[default])]
                    continue
        output.append(label)
    items[:] = output


def _guard_prefix(arm: Statement, folder: Folder) -> Statement:
    """Fold private, single-use temporaries into the next test without hoisting it."""
    if arm.kind != "if" or arm.other or len(arm.body) <= 1:
        return arm
    gate = arm.body[-1]
    if gate.kind != "if" or gate.other or len(gate.body) != 1 or gate.body[0].kind != "goto":
        return arm
    for tmp in reversed(arm.body[:-1]):
        if not _assignment(tmp) or tmp.pc < 0:
            return arm
        test = folder.inline_temporary(tmp, gate, gate.rhs[0])
        if test is None:
            return arm
        gate = replace(gate, rhs=(test,), start=tmp.start)
    return replace(arm, body=[gate])


def _table_exit(body: list[Statement], folder: Folder) -> Statement | None:
    """An uncaptured, still-current table is always truthy."""
    init, gate = body[0], body[-1]
    if (
        gate.kind != "if"
        or gate.other
        or len(gate.body) != 1
        or not _assignment(init)
        or init.rhs[0].kind != "table"
        or not _same(init.lhs[0], gate.rhs[0])
    ):
        return None
    test = gate.rhs[0]
    if test.pc < 0 or "[" in test.text or folder.observed(test, test.pc):
        return None
    definition = folder.ssa.writes[init.pc].get(test.reg)
    if definition is None or folder.ssa.reads[test.pc].get(test.reg) != definition:
        return None
    return gate.body[0]


def _structured(stmt: Statement) -> bool:
    """No jump can enter the middle of this region or leave it for a label."""
    return all(s.kind in ("assign", "call", "return", "break", "if") for s in stmt.walk())


def _alternatives(items: list[Statement], counts: Counter[int]) -> None:
    """Recover successive conditional arms that jump to one shared join."""
    out: list[Statement] = []
    for join in items:
        end = join.dest
        if join.kind != "label" or end is None or counts[end] < 1:
            out.append(join)
            continue
        while len(out) >= 5:
            arm, taken, jump, label, other = out[-5:]
            if (
                label.kind != "label"
                or label.dest is None
                or counts[label.dest] != 1
                or jump.kind != "goto"
                or jump.dest != end
                or taken.kind not in ("assign", "call")
                or not _structured(other)
            ):
                break
            # Nested tests all have to pass to reach the next alternative.
            # Leave a temporary assignment or side exit in its original arm.
            node = arm
            terms = []
            last = arm.last
            while node.kind == "if" and not node.other and len(node.body) == 1:
                terms.append(node.rhs[0])
                last = node.last
                node = node.body[0]
            if not terms or node.kind != "goto" or node.dest != label.dest:
                break
            test = terms[0]
            for term in terms[1:]:
                test = Expr("bin", "and", (test, term))
            counts[label.dest] = 0
            counts[end] -= 1
            out[-5:] = [
                replace(
                    arm, rhs=(_condition(invert(test)),), body=[taken], other=[other], last=last
                )
            ]
        if counts[end]:
            out.append(join)
    items[:] = out


def _skip_guard(items: list[Statement], counts: Counter[int], folder: Folder) -> None:
    """Replace a private jump over structured statements with a guard."""
    out: list[Statement] = []
    for item in items:
        if item.kind != "label" or item.dest is None or counts[item.dest] != 1:
            out.append(item)
            continue
        first = len(out)
        while first and _structured(out[first - 1]):
            first -= 1
        if not first or first == len(out):
            out.append(item)
            continue
        arm = out[first - 1]
        node = _guard_prefix(arm, folder)
        terms = []
        taken: list[Statement] = []
        test_end = arm.last
        while node.kind == "if" and not node.other and node.body:
            test_end = node.last
            terms.append(node.rhs[0])
            if len(node.body) > 1:
                taken = node.body[:-1]
                if any(s.kind not in ("assign", "call") for s in taken):
                    break
                node = _table_exit(node.body, folder) or node.body[-1]
                break
            node = node.body[0]
        if not terms or node.kind != "goto" or node.dest != item.dest:
            out.append(item)
            continue
        # A failed test reaches the skipped block. Preserve evaluation
        # order and read every predicate at most once.
        guard = terms[0]
        for term in terms[1:]:
            guard = Expr("bin", "and", (guard, term))
        skipped = out[first:]
        if not taken:
            guard, taken, skipped = invert(guard), skipped, []
        counts[item.dest] = 0
        out[first - 1 :] = [
            replace(
                arm,
                rhs=(_condition(guard),),
                body=taken,
                other=skipped,
                last=test_end if skipped else node.last,
            )
        ]
    items[:] = out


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


def _truth_leaves(test: Expr) -> list[tuple[Expr, int]]:
    """The parser emits NOT only for the last operand of a negated chain."""
    leaves = []
    pending = [(test, 0)]
    while pending:
        part, count = pending.pop()
        if part.kind == "un" and part.text == "not ":
            pending.append((part.args[0], count + 1))
        elif part.kind == "bin" and part.text in ("and", "or"):
            pending.extend(((part.args[1], count), (part.args[0], 0)))
        else:
            leaves.append((part, count))
    return leaves


def _leaf_negation(test: Expr, reverse: bool = False) -> Expr:
    if test.kind == "un" and test.text == "not ":
        return _leaf_negation(test.args[0], not reverse)
    if test.kind == "bin" and test.text in ("and", "or"):
        op = ("or" if test.text == "and" else "and") if reverse else test.text
        return replace(test, text=op, args=tuple(_leaf_negation(a, reverse) for a in test.args))
    return invert(test) if reverse else test


def _group_truth_negations(test: Expr, needed: dict[int, int], truth_tests: set[int]) -> Expr:
    """Choose which subexpressions keep a negation around their last operand."""

    @cache
    def solve(part: Expr, first: int, reverse: bool, trailing: int) -> Expr | None:
        if part.kind == "un" and part.text == "not ":
            return solve(part.args[0], first, not reverse, trailing)
        if part.kind != "bin" or part.text not in ("and", "or"):
            count = trailing + int(reverse)
            if first in truth_tests and (count > 1 or count != needed.get(first, count)):
                return None
            return invert(part) if reverse else part

        a, b = part.args
        right = first + len(_truth_leaves(a))
        if reverse and not trailing:
            # A NOT around the whole group releases only the value of
            # its last test. The earlier operands retain their polarity.
            left_operand = solve(a, first, False, 0)
            right_operand = solve(b, right, False, 1)
            if left_operand is not None and right_operand is not None:
                return invert(replace(part, args=(left_operand, right_operand)))
        left_operand = solve(a, first, reverse, 0)
        right_operand = solve(b, right, reverse, trailing)
        if left_operand is None or right_operand is None:
            return None
        op = ("or" if part.text == "and" else "and") if reverse else part.text
        return replace(part, text=op, args=(left_operand, right_operand))

    return solve(test, 0, False, 0) or test


def _jit_truth_frames(stmt: Statement, folder: Folder) -> Expr:
    """Distribute a Boolean negation only when every test's jump frame agrees."""
    test = stmt.rhs[0]
    jit = folder.jit
    ssa = folder.ssa
    code = ssa.cfg.code
    if (
        jit is None
        or stmt.last - stmt.start > 64
        or any(op.name == "NOT" for op in code[stmt.start : stmt.last])
    ):
        return test
    leaves = _truth_leaves(test)
    tests = [
        op for op in code[stmt.pc : stmt.last] if op.name in ("TEST", "TESTSET", "EQ", "LT", "LE")
    ]
    if len(leaves) != len(tests) or len(tests) < 2 or tests[-1].pc + 1 != stmt.last:
        return test
    needed = {}
    for i, ((leaf, _), op) in enumerate(zip(leaves, tests, strict=True)):
        if code[op.pc + 1].name != "JMP":
            return test
        if op.name in ("EQ", "LT", "LE"):
            if leaf.kind != "bin" or leaf.text not in ("==", "~=", "<", "<=", ">", ">="):
                return test
            continue  # NOT swaps the comparison without reserving a slot.
        if op.name != "TEST":
            return test
        if leaf.kind == "reg" and leaf.reg == op.a:
            continue
        if leaf.kind not in ("name", "field", "index", "call", "method") or op.pc <= stmt.start:
            return test
        owner = ssa.writes[op.pc - 1].get(op.a)
        base = jit.jit_jump_bases.get(jit.native_pcs[op.pc + 1])
        if owner is None or ssa.uses.get(owner) != [op.pc] or base not in (op.a, op.a + 1):
            return test
        needed[i] = int(base == op.a)
    if not any(leaves[i][1] != count for i, count in needed.items()):
        return test
    for result in (_leaf_negation(test), invert(_leaf_negation(invert(test)))):
        restored = _truth_leaves(result)
        if all(
            count == needed.get(i, count) and (op.name != "TEST" or count <= 1)
            for i, ((_, count), op) in enumerate(zip(restored, tests, strict=True))
        ):
            return result
    return _group_truth_negations(
        test, needed, {i for i, op in enumerate(tests) if op.name == "TEST"}
    )


def _jit_negations(stmt: Statement, folder: Folder) -> Expr:
    """Recover negated test groups using LuaJIT's live slot at each jump."""
    test = stmt.rhs[0]
    jit = folder.jit
    code = folder.ssa.cfg.code
    if jit is None or not 0 <= stmt.start <= stmt.pc < stmt.last < len(code):
        return test
    if stmt.last == stmt.pc + 1:
        # The final NOT becomes an IST. Earlier NOT instructions still
        # consume a slot, even when the truth-only simplifier removed them.
        op = code[stmt.pc]
        if op.name != "TEST" or not op.c:
            return test
        count = 1
        reg = op.a
        for pc in range(stmt.pc - 1, stmt.start - 1, -1):
            if code[pc].name != "NOT" or code[pc].a != reg:
                break
            count += 1
            reg = code[pc].b
        if not 2 <= count <= 8:
            return test
        leaf = test
        while leaf.kind == "un" and leaf.text == "not ":
            leaf = leaf.args[0]
            count -= 1
        if leaf.kind in ("reg", "name", "field", "index", "call", "method") and not count % 2:
            for _ in range(count):
                test = Expr("un", "not ", (test,))
        return test
    restored = _jit_truth_frames(stmt, folder)
    if restored is not test:
        return restored
    if test.kind != "un" or test.text != "not ":
        return test
    root = test.args[0]
    if root.kind != "bin" or root.text not in ("and", "or"):
        return test
    parts = []
    pending = [root]
    while pending:
        part = pending.pop()
        if part.kind == "bin" and part.text == root.text:
            pending.extend(reversed(part.args))
        elif part.kind in ("reg", "field", "index", "name", "call", "method"):
            parts.append(part)
        else:
            return test
    tests = [pc for pc in range(stmt.pc, stmt.last) if code[pc].name == "TEST"]
    if len(tests) != len(parts) or tests[-1] + 1 != stmt.last:
        return test
    # An explicit NOT frees its temporary before emitting the jump.
    # Ordinary inner operands retain the temporary until after the jump.
    # Split only at a proven release, preserving every operand and its order.
    groups = []
    group = parts[0]
    for i, pc in enumerate(tests[:-1]):
        op = code[pc]
        if code[pc + 1].name != "JMP" or bool(op.c) != (root.text == "or"):
            return test
        base = jit.jit_jump_bases.get(jit.native_pcs[pc + 1])
        if (
            base == op.a
            and parts[i].kind != "reg"
            and pc > stmt.start
            and (v := folder.ssa.writes[pc - 1].get(op.a)) is not None
            and folder.ssa.uses.get(v) == [pc]
        ):
            groups.append(invert(group))
            group = parts[i + 1]
        else:
            group = Expr("bin", root.text, (group, parts[i + 1]))
    if not groups:
        return test
    value = invert(group)
    for left in reversed(groups):
        value = Expr("bin", "or" if root.text == "and" else "and", (left, value))
    return value


def _negated_call_value(stmt: Statement, folder: Folder) -> Expr:
    """Use jump frames to group negations before a final materialized NOT."""
    root = stmt.rhs[0]
    jit = folder.jit
    if jit is None or root.kind != "bin" or root.text not in ("and", "or"):
        return root
    op = "or" if root.text == "and" else "and"
    terms: list[Expr] = []
    pending = [(root, False)]
    while pending:
        part, negated = pending.pop()
        if part.kind == "bin" and part.text == (op if negated else root.text):
            pending.extend((item, negated) for item in reversed(part.args))
        elif not negated and part.kind == "un" and part.text == "not ":
            pending.append((part.args[0], True))
        elif negated and part.kind in ("method", "call"):
            terms.append(part)
        else:
            return root
    if len(terms) < 2:
        return root
    ssa = folder.ssa
    code = ssa.cfg.code
    if not all(
        0 <= v.pc < len(code) - 1 and code[v.pc].name == "CALL" and code[v.pc].c == 2 for v in terms
    ):
        return root
    last = terms[-1].pc + 1
    reg = code[last - 1].a
    if not stmt.start <= terms[0].pc < last <= stmt.last or (
        code[last].name,
        code[last].a,
        code[last].b,
    ) != ("NOT", reg, reg):
        return root
    group = terms[0]
    result = None
    for current, following in pairwise(terms):
        if current.pc + 2 >= following.pc:
            return root
        test, jump = code[current.pc + 1 : current.pc + 3]
        base = jit.jit_jump_bases.get(jit.native_pcs[jump.pc])
        if (
            code[current.pc].a != reg
            or (test.name, test.a, test.c) != ("TEST", reg, int(op == "or"))
            or jump.name != "JMP"
            or jump.target != last + (2 if op == "or" else 4)
            or base not in (reg, reg + 1)
            or (owner := ssa.writes[current.pc].get(reg)) is None
            or ssa.uses.get(owner) != [test.pc]
        ):
            return root
        if base == reg:
            term = invert(group)
            result = Expr("bin", root.text, (result, term)) if result else term
            group = following
        else:
            group = Expr("bin", op, (group, following))
    tail = invert(group)
    return Expr("bin", root.text, (result, tail)) if result else tail


def _logical_value(expr: Expr, outer: str = "") -> Expr:
    """Simplify boolean subexpressions while keeping the actual short-circuit value."""
    if expr.kind == "un" and expr.text == "not ":
        equivalent = _condition(expr)
        if truth(equivalent) is equivalent:
            return equivalent
    elif expr.kind == "bin" and expr.text in ("and", "or"):
        # In (a and b) or c, only the truth of a survives. Its false
        # path always evaluates c. The dual holds for (a or b) and c.
        # Keep b and c as values, including the distinction between nil
        # and false. Never remove repeated field reads or calls.
        left = (
            _condition(expr.args[0])
            if outer and outer != expr.text
            else _logical_value(expr.args[0], expr.text)
        )
        right = _logical_value(expr.args[1], outer)
        if left is not expr.args[0] or right is not expr.args[1]:
            return replace(expr, args=(left, right))
    return expr


def _literal_alternative(stmt: Statement, folder: Folder) -> Statement:
    """Recover an explicit 'or false' or 'and true' after a comparison."""
    if (
        folder.jit
        or not _assignment(stmt)
        or stmt.rhs[0].kind != "bin"
        or stmt.rhs[0].text not in ("==", "~=", "<", ">", "<=", ">=")
        or stmt.pc < 0
        or stmt.pc + 5 >= len(folder.ssa.cfg.code)
    ):
        return stmt
    cfg = folder.ssa.cfg
    branch, alternative, skip, no, yes = cfg.code[stmt.pc + 1 : stmt.pc + 6]
    if (
        branch.name != "JMP"
        or skip.name != "JMP"
        or skip.target != yes.pc + 1
        or (skip.version in ("5.2", "5.3") and (skip.a or branch.a))
        or not (alternative.a == no.a == yes.a == stmt.lhs[0].reg)
    ):
        return stmt
    if alternative.modern:
        if alternative.name not in ("LOADTRUE", "LOADFALSE") or (no.name, yes.name) != (
            "LFALSESKIP",
            "LOADTRUE",
        ):
            return stmt
        positive = alternative.name == "LOADTRUE"
    else:
        if (
            alternative.name != "LOADBOOL"
            or alternative.c
            or (no.name, no.b, no.c) != ("LOADBOOL", 0, 1)
            or (yes.name, yes.b, yes.c) != ("LOADBOOL", 1, 0)
        ):
            return stmt
        positive = bool(alternative.b)
    live, dead = (no, yes) if positive else (yes, no)
    if branch.target != live.pc or stmt.last != live.pc or cfg.owner[dead.pc] in cfg.idom:
        return stmt
    literal = Expr("literal", "true" if positive else "false", pc=alternative.pc)
    expr = Expr("bin", "and" if positive else "or", (stmt.rhs[0], literal))
    return replace(stmt, last=yes.pc, rhs=(expr,))


def _fallback_operand(
    out: list[Statement], gate: Statement, test: Expr, folder: Folder
) -> tuple[Expr, int]:
    """Read a private temporary at its paired test and conditional copy."""
    if not out or not _assignment(out[-1]):
        return test, gate.start
    part = out[-1]
    ssa = folder.ssa
    definition = ssa.writes[part.pc].get(test.reg)
    if (
        not _same(part.lhs[0], test)
        or part.lhs[0].reg != test.reg
        or part.last + 1 != gate.start
        or gate.start in folder.targets
        or (part.pc, gate.pc) in folder.guidance.retain
        or part.rhs[0].kind in ("wrapped", "function")
        or test.text in folder.local_names
        or folder.observed(test, gate.pc)
        or definition is None
        or ssa.reads[gate.pc].get(test.reg) != definition
        or ssa.reads[gate.last].get(test.reg) != definition
        or folder.starts_above(test.reg, gate.last + 1)
    ):
        return test, gate.start
    uses = ssa.uses.get(definition, [])
    if uses != [gate.pc, gate.last] and not (
        part.rhs[0].kind == "table"
        and uses[-2:] == [gate.pc, gate.last]
        and all(part.start <= pc <= part.last for pc in uses[:-2])
    ):
        return test, gate.start
    return _single_value(out.pop()), part.start


def _jit_released_fallback(out: list[Statement], stmt: Statement, folder: Folder) -> Statement:
    """Use a comparison at the TESTSET join to identify a released operand."""
    jit = folder.jit
    if jit is None or not out or not _assignment(out[-1]) or not _assignment(stmt):
        return stmt
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    part = out[-1]
    value = stmt.rhs[0]
    if (
        value.kind != "bin"
        or value.text not in ("and", "or")
        or not 0 <= part.start <= part.pc == part.last == stmt.pc - 1
        or not stmt.start == stmt.pc == stmt.last - 2
        or stmt.last + 2 >= len(code)
        or part.local
        or part.rhs[0].kind not in ("call", "method", "field", "index")
    ):
        return stmt
    ref, fallback = value.args
    dest = stmt.lhs[0].reg
    reg = ref.reg
    producer = code[part.pc]
    test, jump, load, compare, branch = code[stmt.pc : stmt.last + 3]
    if (
        not 0 <= dest < reg
        or producer.a != reg
        or not (producer.name == "GETTABLE" or (producer.name == "CALL" and producer.c == 2))
        or ref.pc != test.pc
        or fallback.kind != "literal"
        or (test.name, test.a, test.b, test.c) != ("TESTSET", dest, reg, int(value.text == "or"))
        or (jump.name, jump.target) != ("JMP", compare.pc)
        or jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) != reg + 1
        or set(ssa.writes[load.pc]) != {dest}
        or compare.semantic not in COMPARE
        or any(slot >= reg for slot in ssa.reads[compare.pc])
        or branch.name != "JMP"
        or (branch.target or 0) <= branch.pc
        or jit.jit_jump_bases.get(jit.native_pcs[branch.pc]) != reg
        or cfg.owner[part.start] != cfg.owner[test.pc]
        or (phi := ssa.phis.get(compare.pc, {}).get(dest)) is None
        or ssa.reads[compare.pc].get(dest) != phi.value
        or phi.incoming
        != {cfg.owner[jump.pc]: ssa.writes[jump.pc].get(dest), load.pc: ssa.writes[load.pc][dest]}
    ):
        return stmt

    # TESTSET's own jump includes the tested register even for an inline
    # operand. The next comparison's jump gives the base after both arms.
    gate = replace(stmt, last=jump.pc)
    operand, start = _fallback_operand(out, gate, ref, folder)
    if operand is ref:
        return stmt
    return replace(stmt, start=start, rhs=(replace(value, args=(operand, fallback)),))


def _self_fallback(out: list[Statement], arm: Statement, folder: Folder) -> Statement:
    """Recover a destination read which the compiler omitted as a self-copy."""
    if arm.kind != "if" or arm.pc < 0 or len(arm.body) != 1 or not _assignment(arm.body[0]):
        return arm
    write = arm.body[0]
    dst, value = write.lhs[0], write.rhs[0]
    code = folder.ssa.cfg.code
    if not 0 <= write.pc < len(code) - 1 or not code[write.pc].test_copy:
        return arm
    test, jump = code[write.pc : write.pc + 2]
    if jump.name != "JMP" or jump.target != write.pc + 2 or test.a != dst.reg:
        return arm
    if write.pc == arm.pc:
        # On success TESTSET copies the tested value. On failure the
        # previous contents survive, even when the operand changed them.
        ref, positive = _as_test(arm.rhs[0])
        if (
            arm.other
            or arm.last != arm.pc + 1
            or ref.reg != test.b
            or not _same(ref, value)
            or dst.reg == ref.reg
        ):
            return arm
        expression, start = _fallback_operand(out, arm, ref, folder)
        op = "or" if positive else "and"
        result = Expr("bin", op, (expression, dst))
        return replace(write, start=start, last=arm.last, rhs=(result,))
    # An earlier guard can go to the same join, leaving the same
    # destination untouched. Keep the fallback after the guarded read.
    if (
        write.start != arm.last + 1
        or write.last != write.pc + 1
        or value.kind != "bin"
        or value.text not in ("and", "or")
        or not _same(value.args[1], dst)
        or code[arm.last].name != "JMP"
        or code[arm.last].target != jump.target
    ):
        return arm
    if arm.other:
        if (
            len(arm.other) != 1
            or not _assignment(arm.other[0])
            or arm.other[0].pc != arm.pc
            or not _same(arm.other[0].lhs[0], dst)
            or not code[arm.pc].test_copy
        ):
            return arm
        choice = _test_pair(arm.rhs[0], arm.body, arm.other, arm.pc)
        if choice.kind != "assign":
            return arm
        return replace(choice, start=arm.start)
    op = value.text
    left = arm.rhs[0] if op == "or" else invert(arm.rhs[0])
    joined = Expr("bin", "and" if op == "or" else "or", (left, value.args[0]))
    return replace(write, start=arm.start, rhs=(replace(value, args=(joined, dst)),))


def _joined_call(body: list[Statement], destination: Expr, folder: Folder) -> list[Statement]:
    """Try a complete guarded call without committing a partial branch rewrite."""
    if (
        len(body) > 1
        and _assignment(call := body[-1])
        and _same(call.lhs[0], destination)
        and call.rhs[0].kind == "call"
        and call.rhs[0].pc == call.pc
    ):
        prefix = body[:-1]
        if all(
            not part.local and (part.pc, call.pc) not in folder.retained_slots for part in prefix
        ):
            joined = replace(call)
            folder._guarded_arguments(prefix, joined)
            if not prefix:
                return [joined]
    return body


def _jit_open_fallback(
    producer: Statement, gate: Statement, ref: Expr, folder: Folder
) -> Statement | None:
    """Recover an open argument before folding the enclosing self-test."""
    jit = folder.jit
    if jit is None or len(gate.body) < 3 or not _assignment(write := gate.body[-1]):
        return None
    outer = write.rhs[0]
    if (
        outer.kind != "call"
        or len(outer.args) != 2
        or write.local
        or not _same(write.lhs[0], ref)
        or not 0 <= producer.start <= producer.pc <= producer.last
        or gate.pc != gate.start
        or gate.start != producer.last + 1
        or gate.last != gate.pc + 1
        or not 0 <= write.pc == write.last
    ):
        return None
    callee, inner = outer.args
    ssa = folder.ssa
    cfg = ssa.cfg
    test, jump = cfg.code[gate.pc : gate.last + 1]
    reg = ref.reg
    join = write.last + 1
    call = cfg.code[write.pc]
    first = gate.body[0]
    if (
        (test.name, test.a) != ("TEST", reg)
        or (jump.name, jump.target) != ("JMP", join)
        or jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) != reg + 1
        or (call.name, call.a, call.b, call.c) != ("CALL", reg, 0, 2)
        or outer.pc != call.pc
        or (callee.kind, callee.reg, callee.pc) != ("reg", reg, call.pc)
        or inner.kind != "call"
        or not inner.expand
        or inner.pc != call.pc - 1
        or not _assignment(first)
        or first.local
        or first.start != gate.last + 1
        or (first.lhs[0].text, first.lhs[0].reg) != (callee.text, reg)
        or callee.text in folder.local_names
        or (first.pc, call.pc) in folder.retained_slots
        or (first.pc, call.pc) in folder.guidance.retain
        or not folder._single_use(first, reg, callee)
        or folder.observed(ref, write.last)
    ):
        return None
    open_call = cfg.code[inner.pc]
    phi = ssa.phis.get(join, {}).get(reg)
    initial = ssa.writes[producer.pc].get(reg)
    fallback = ssa.writes[write.pc].get(reg)
    if (
        (open_call.name, open_call.a, open_call.c) != ("CALL", reg + jit.call_gap + 1, 0)
        or open_call.b != len(inner.args)
        or initial is None
        or fallback is None
        or ssa.reads[test.pc].get(reg) != initial
        or phi is None
        or phi.incoming != {cfg.owner[jump.pc]: initial, cfg.owner[write.pc]: fallback}
        or not ssa.private_join(phi, producer.start, join)
    ):
        return None
    # Recovery must consume the entire ordered argument window. In
    # particular a local assignment or a separate evaluation cannot move
    # across the inner call, which supplies an unadjusted result list.
    prefix = gate.body[1:-1]
    if any(part.local or (part.pc, inner.pc) in folder.retained_slots for part in prefix):
        return None
    nested = replace(write, pc=inner.pc, last=inner.pc, rhs=(inner,))
    folder._guarded_arguments(prefix, nested)
    if prefix or first.last + 1 != nested.start or nested.start in folder.targets:
        return None
    return replace(
        write, start=first.start, rhs=(replace(outer, args=(_single_value(first), *nested.rhs)),)
    )


def _copied_alternative(arm: Statement, folder: Folder) -> Statement | None:
    """Retry a TESTSET pair after its nested alternative became one value."""
    if arm.pc < 0 or not arm.body or not arm.other:
        return None
    code = folder.ssa.cfg.code
    test = code[arm.pc]
    if not test.test_copy or test.a == test.b or arm.last != arm.pc + 1:
        return None
    yes = arm.body[0]
    copies, fallback = (arm.body, arm.other) if yes.pc == arm.pc else (arm.other, arm.body)
    if len(copies) != 1 or not _assignment(copies[0]):
        return None
    fallback = _joined_call(fallback, copies[0].lhs[0], folder)
    if len(fallback) not in (1, 2):
        return None
    copy, alternative = copies[0], fallback[-1]
    if not _assignment(alternative):
        return None
    if len(fallback) == 2:
        if not 0 <= alternative.pc < len(code) - 1:
            return None
        inner = code[alternative.pc]
        value = alternative.rhs[0]
        # The tests share a scratch slot for their operands and take the same
        # result edge. The nested test's operand can stay inside the arm.
        if (
            not inner.test_copy
            or (inner.a, inner.b) != (test.a, test.b)
            or inner.b <= inner.a
            or value.kind != "bin"
            or value.text not in ("and", "or")
            or value.args[0].pc != inner.pc
            or value.args[0].reg != inner.b
            or code[alternative.pc + 1].name != "JMP"
            or code[alternative.pc + 1].target != code[arm.last].target
        ):
            return None
        pending = fallback[:1]
        gate = replace(alternative, last=alternative.pc + 1)
        operand, start = _fallback_operand(pending, gate, value.args[0], folder)
        if pending:
            return None
        alternative = replace(
            alternative, start=start, rhs=(replace(value, args=(operand, value.args[1])),)
        )
    src, positive = _as_test(arm.rhs[0])
    dest = copy.lhs[0]
    if (
        copy.pc != arm.pc
        or dest.reg != test.a
        or src.reg != test.b
        or not _same(copy.rhs[0], src)
        or not _same(dest, alternative.lhs[0])
        or alternative.start != arm.last + 1
        or code[arm.last].target != alternative.last + 1
        or folder.observed(dest, arm.pc)
    ):
        return None
    # The VM copies the operand itself on one path. Converting that
    # operand to a Boolean would lose nil or a truthy non-Boolean.
    op = "or" if (copy is yes) == positive else "and"
    value = Expr("bin", op, (src, _single_value(alternative)))
    return Statement("assign", arm.pc, copy.lhs, (value,), start=arm.start, last=alternative.last)


def _logical_result(arm: Statement, folder: Folder) -> Statement:
    """Recognize a skipped Boolean materializer at the end of a value expression."""
    if arm.kind == "assign":
        return _literal_alternative(arm, folder)
    if arm.kind != "if" or not arm.body or not arm.other:
        return arm
    if copied := _copied_alternative(arm, folder):
        return copied
    other = arm.other[0]
    if (
        not _assignment(other)
        or other.rhs[0].kind != "literal"
        or other.rhs[0].text not in ("true", "false")
    ):
        return arm

    body = arm.body
    if folder.paired_tests and not folder.jit and len(arm.other) == 1:
        body = _joined_call(body, other.lhs[0], folder)

    value = body[0]
    # In "x = predicate and x" the successful path jumps straight
    # over both Boolean loads. Only the false store is reachable.
    implicit = value.kind == "empty" or (value.kind == "if" and folder.jit is not None)
    if (
        (
            not implicit
            and (
                not _assignment(value)
                or not _same(value.lhs[0], other.lhs[0])
                or value.lhs[0].reg != other.lhs[0].reg
            )
        )
        or value.start != arm.last + 1
        or other.start != other.last
        or folder.observed(other.lhs[0], other.pc)
    ):
        return arm
    reg = other.lhs[0].reg
    cfg = folder.ssa.cfg
    skip = value.last if implicit else value.last + 1
    first, second = skip + 1, skip + (3 if folder.jit else 2)
    yes = other.rhs[0].text == "true"
    unused = first if yes else second
    if (
        reg < 0
        or second >= len(cfg.code)
        or other.pc != (second if yes else first)
        or cfg.code[skip].name != "JMP"
        or cfg.code[skip].target != second + 1
        or cfg.owner[unused] in cfg.idom
        or cfg.code[first].a != reg
        or cfg.code[second].a != reg
    ):
        return arm
    a, b = cfg.code[first], cfg.code[second]
    if folder.jit:
        # LuaJIT emits KPRI false, a jump over KPRI true, and keeps
        # both constants even when only one is reachable.
        disabled = arm.body if yes else arm.other
        if (
            len(arm.body) != (1 if implicit or not yes else 2)
            or len(arm.other) != (1 if yes else 2)
            or (implicit and (value.kind == "if") != yes)
            or a.name != "LOADK"
            or b.name != "LOADK"
            or folder.jit.constants[a.bx] is not False
            or folder.jit.constants[b.bx] is not True
            or cfg.code[first + 1].name != "JMP"
            or cfg.code[first + 1].target != second + 1
        ):
            return arm
        marker = disabled[-1]
        if (
            marker.kind != "if"
            or marker.rhs != (Expr("literal", "false"),)
            or marker.other
            or not marker.body
            or any(s.pc != unused or s.kind not in ("assign", "raw") for s in marker.body)
        ):
            return arm
    elif (
        len(body) != 1
        or len(arm.other) != 1
        or not (
            (a.name, b.name) == ("LFALSESKIP", "LOADTRUE")
            or (
                (a.name, a.b, a.c) == ("LOADBOOL", 0, 1)
                and (b.name, b.b, b.c) == ("LOADBOOL", 1, 0)
            )
        )
    ):
        return arm
    test = truth(_condition(invert(arm.rhs[0]) if yes else arm.rhs[0]))
    right = other.lhs[0] if implicit else _single_value(value)
    result = Expr("bin", "or" if yes else "and", (test, right))
    return replace(other, start=arm.start, last=second, rhs=(result,))


def jit_boolean_return(folder: Folder, out: list[Statement], ret: Statement) -> None:
    """Retry a Boolean/call join once the guarded call arguments have folded."""
    if (
        folder.jit is None
        or ret.kind != "return"
        or len(ret.rhs) != 1
        or (ref := ret.rhs[0]).kind != "reg"
        or ref.text in folder.local_names
        or not out
        or (arm := out[-1]).kind != "if"
        or not arm.body
        or not arm.other
        or len(arm.body) + len(arm.other) != 3
        or not _assignment(value := arm.body[0])
        or value.rhs[0].kind not in ("call", "method")
        or (joined := _logical_result(arm, folder)) is arm
        or not _same(joined.lhs[0], ref)
        or joined.lhs[0].reg != ref.reg
        or not ret.start == ret.pc == ret.last == joined.last + 1
        or folder.returned_local(joined, ret)
    ):
        return
    op = folder.ssa.cfg.code[ret.pc]
    if (op.name, op.a, op.b) != ("RETURN", ref.reg, 2):
        return
    predicate = _jit_boolean_return_test(arm, value, joined, ret, folder)
    if predicate is not None:
        out.pop()
        ret.rhs = (replace(joined.rhs[0], args=(predicate, joined.rhs[0].args[1])),)
        ret.start = arm.start


def _jit_boolean_return_test(
    arm: Statement, value: Statement, joined: Statement, ret: Statement, folder: Folder
) -> Expr | None:
    """Prove the branch materializes an explicit negation in a fresh return slot."""
    jit = folder.jit
    assert jit is not None
    cfg = folder.ssa.cfg
    code = cfg.code
    reg = joined.lhs[0].reg
    skip = value.last + 1
    test, branch = code[arm.pc], code[arm.last]
    alternate = arm.other[0]
    # The conditional jump releases the guard's temporary, and the two
    # jumps to the join reserve exactly one slot for their result.
    if (
        arm.last != arm.pc + 1
        or test.name != "TEST"
        or bool(test.c) != (joined.rhs[0].text == "and")
        or branch.name != "JMP"
        or branch.target != alternate.pc
        or (code[value.pc].name, code[value.pc].a, code[value.pc].c) != ("CALL", reg, 2)
        or jit.jit_jump_bases.get(jit.native_pcs[branch.pc]) != reg
        or any(jit.jit_jump_bases.get(jit.native_pcs[pc]) != reg + 1 for pc in (skip, skip + 2))
    ):
        return None
    ssa = folder.ssa
    phi = ssa.phis.get(ret.pc, {}).get(reg)
    if phi is None or phi.incoming != {
        cfg.owner[value.pc]: ssa.writes[value.pc].get(reg),
        cfg.owner[alternate.pc]: ssa.writes[alternate.pc].get(reg),
    }:
        return None

    leaf = arm.rhs[0]
    while leaf.kind == "un" and leaf.text == "not ":
        leaf = leaf.args[0]
    if leaf.kind not in ("reg", "name", "field", "index", "call", "method"):
        return None
    # The final NOT is encoded in the test and the released jump slot.
    # Earlier NOTs remain in the bytecode, even if condition folding
    # already removed them from the truth-only AST.
    count, source, pc = 1, test.a, test.pc
    while pc > arm.start and code[pc - 1].name == "NOT" and code[pc - 1].a == source:
        pc -= 1
        source = code[pc].b
        count += 1
        if count > 8:
            return None
    if leaf.kind == "reg":
        if pc != arm.start or source != leaf.reg:
            return None
    elif not (
        arm.start < pc
        and source in ssa.writes[pc - 1]
        and (
            (leaf.kind in ("field", "index") and code[pc - 1].name == "GETTABLE")
            or (leaf.kind == "name" and code[pc - 1].name in ("GETGLOBAL", "GETUPVAL"))
            or (leaf.kind in ("call", "method") and leaf.pc == pc - 1)
        )
    ):
        return None
    for _ in range(count):
        leaf = Expr("un", "not ", (leaf,))
    return leaf


def _explicit_fallback(stmt: Statement, folder: Folder) -> Statement:
    """Retain the literal-first branch of a LuaJIT fallback expression."""
    jit = folder.jit
    code = folder.ssa.cfg.code
    if (
        jit is None
        or not _assignment(stmt)
        or not 0 <= stmt.pc == stmt.start
        or stmt.last != stmt.pc + 4
        or stmt.last >= len(code)
    ):
        return stmt
    value = stmt.rhs[0]
    if value.kind != "bin" or value.text != "or":
        return stmt
    ref, literal = value.args
    if ref.kind != "reg" or literal.kind != "literal" or literal.text in ("nil", "false"):
        return stmt
    test, branch, load, skip, move = code[stmt.pc : stmt.last + 1]
    dst = stmt.lhs[0].reg
    if (
        (test.name, test.a, test.c) != ("TEST", ref.reg, 1)
        or branch.name != "JMP"
        or branch.target != move.pc
        or (load.name, load.a) != ("LOADK", dst)
        or skip.name != "JMP"
        or skip.target != move.pc + 1
        or (move.name, move.a, move.b) != ("MOVE", dst, ref.reg)
        or jit.jit_jump_bases.get(jit.native_pcs[branch.pc]) != dst
        or jit.jit_jump_bases.get(jit.native_pcs[skip.pc]) != dst + 1
    ):
        return stmt
    # A truthy literal lets this arm jump past the separate read of the
    # tested register. The two native jump bases encode a temporary
    # result, whereas a direct `ref or literal` uses ISTC to copy it.
    guard = Expr("un", "not ", (replace(ref, pc=test.pc),))
    literal_arm = Expr("bin", "and", (guard, literal))
    return replace(stmt, rhs=(replace(value, args=(literal_arm, ref)),))


def _private_test_initializer(
    producer: Statement, gate: Statement, fallback: Statement, ref: Expr, folder: Folder
) -> bool:
    """The two arms initialize a slot before any closure can observe it."""
    if (
        not folder.register_windows
        or folder.jit
        or not 0 <= producer.pc <= producer.last == gate.start - 1
        or gate.last != gate.pc + 1
        or fallback.start != gate.last + 1
        or folder.observed(ref, fallback.last)
    ):
        return False
    ssa = folder.ssa
    cfg = ssa.cfg
    load, test, jump = (cfg.code[pc] for pc in (producer.pc, gate.pc, gate.last))
    join = fallback.last + 1
    reg = ref.reg
    phi = ssa.phis.get(join, {}).get(reg)
    previous = ssa.writes[producer.pc].get(reg)
    alternate = ssa.writes[fallback.pc].get(reg)
    # A field-chain fallback can load its receiver into the new binding's
    # own slot. A separate assignment to an established local evaluates
    # that lookup above the local before replacing it.
    private_field = (
        folder.paired_tests
        and load.name in ("GETGLOBAL", "GETUPVAL", "GETTABLE")
        and load.a == reg
        and phi is not None
        and fallback.start < fallback.last == fallback.pc
        and (receiver := cfg.code[fallback.start]).name in ("GETGLOBAL", "GETUPVAL")
        and receiver.a == reg
        and cfg.owner[receiver.pc] == cfg.owner[fallback.last]
        and all(
            key.name == "GETTABLE" and key.a == key.b == reg and key.c >= key.rk_base
            for key in cfg.code[receiver.pc + 1 : fallback.last + 1]
        )
        and folder.first_capture.get(reg, -1) >= join
        and bool(captures := ssa.uses.get(phi.value, []))
        and all(
            pc >= join and cfg.code[pc].name == "CLOSURE" and ssa.reads[pc].get(reg) == phi.value
            for pc in captures
        )
    )
    if (
        load.semantic == "GETTABLE"
        and load.a == reg
        and (test.name, test.a) == ("TEST", reg)
        and (jump.name, jump.target) == ("JMP", join)
        and close_level(jump) < 0
        and previous is not None
        and alternate is not None
        and ssa.reads[test.pc].get(reg) == previous
        and phi is not None
        and not any(pc in folder.targets for pc in range(producer.start + 1, join))
        and phi.incoming.get(cfg.owner[jump.pc]) == previous
        and phi.incoming.get(cfg.owner[fallback.last]) == alternate
        and join < len(cfg.code)
        and (first_capture := folder.first_capture.get(reg, -1)) > join
    ):
        users = ssa.uses.get(phi.value)
        if (
            len(phi.incoming) == 2
            and fallback.rhs[0].kind == "function"
            and users == [first_capture]
            and cfg.code[first_capture].name == "CLOSURE"
            and ssa.reads[first_capture].get(reg) == phi.value
            and ssa.private_join(phi, producer.start, join)
        ):
            # The conditional chooses a supplied callback or a fresh
            # closure. Its only consumer captures the completed choice.
            return True
        if (
            users == [join]
            and (call := cfg.code[join]).name in ("CALL", "TAILCALL")
            and call.a < reg < call.a + call.b
            and ssa.reads[join].get(reg) == phi.value
        ):
            if len(phi.incoming) == 2 and ssa.private_join(phi, producer.start, join):
                return True
            if len(phi.incoming) == 3 and producer.start >= 2:
                outer, skip = cfg.code[producer.start - 2 : producer.start]
                # An enclosing TESTSET supplies the remaining edge of
                # this argument. A later closure reuses the same slot.
                return (
                    outer.test_copy
                    and outer.a == reg
                    and outer.b < reg
                    and (skip.name, skip.target) == ("JMP", join)
                    and (copy := ssa.writes[skip.pc].get(reg)) is not None
                    and phi.incoming.get(cfg.owner[skip.pc]) == copy
                    and ssa.private_join(phi, outer.pc, join)
                )
    # The debug lifetime can start at the join, before the capture
    # but after both operands of the local initializer. In stripped
    # code, a first capture that alone reads this phi proves privacy.
    private_lookup = private_field or (
        folder.paired_tests
        and load.name == "GETUPVAL"
        and load.a == reg
        and fallback.rhs[0].kind in ("call", "method")
        and phi is not None
        and (
            (
                folder.names.scopes.get(ref.text, (-1, -1))[0] == join
                and ssa.entries.get((join, reg)) == phi.value
            )
            or (
                ref.text not in folder.names.scopes
                and (first := folder.first_capture.get(reg, -1)) >= join
                and ssa.uses.get(phi.value) == [first]
                and ssa.reads[first].get(reg) == phi.value
                and cfg.code[first].name == "CLOSURE"
                and cfg.owner[first] == cfg.owner[join]
            )
        )
    )
    if not private_lookup and (load.name, load.a, load.c) != ("CALL", reg, 2):
        # A read can occupy the scratch slot of a bare assignment.
        # Its sole consumer writes the name before LOADNIL reclaims
        # the same slot for a later local binding.
        if (
            load.name not in ("GETGLOBAL", "GETTABLE", "GETTABUP", "GETUPVAL", "GETFIELD", "GETI")
            or load.a != reg
            or phi is None
            or join + 1 >= len(cfg.code)
            or folder.observed(ref, join + 1)
            or join + 1 in folder.targets
        ):
            return False
        store, reset = cfg.code[join : join + 2]
        name_store = (store.name in ("SETGLOBAL", "SETUPVAL") and store.a == reg) or (
            store.name == "SETTABUP"
            and store.c == reg
            and (not store.k if store.modern else store.c < store.rk_base)
        )
        if (
            not name_store
            or reset.name != "LOADNIL"
            or set(ssa.writes[reset.pc]) != {reg}
            or ssa.uses.get(phi.value) != [join]
        ):
            return False
    elif not private_lookup and (
        not folder.paired_tests or producer.rhs[0].kind not in ("call", "method")
    ):
        return False
    elif (
        phi is None
        and join + 1 < len(cfg.code)
        and (test.name, test.a, test.c) == ("TEST", reg, 1)
        and jump.name == "JMP"
        and jump.target == join
        and fallback.start == fallback.pc == fallback.last
        and cfg.code[fallback.pc].name == "NEWTABLE"
        and previous is not None
        and alternate is not None
        and ssa.reads[gate.pc].get(reg) == previous
        and ssa.uses.get(previous) == [gate.pc]
        and not ssa.uses.get(alternate)
        and not any(pc in folder.targets for pc in range(producer.start + 1, join))
        and not folder.observed(ref, join + 1)
        and join + 1 not in folder.targets
    ):
        # A second constructor can immediately replace the unused
        # initializer. Its temporary sits above the existing binding
        # and the MOVE installs it before a later closure is created.
        fresh, move = cfg.code[join : join + 2]
        return (
            (fresh.name, fresh.a) == ("NEWTABLE", reg + 1)
            and (move.name, move.a, move.b) == ("MOVE", reg, reg + 1)
            and folder.first_capture.get(reg, -1) > move.pc
        )
    return (
        (test.name, test.a) == ("TEST", reg)
        and jump.name == "JMP"
        and jump.target == join
        and close_level(jump) < 0
        and not any(pc in folder.targets for pc in range(producer.start + 1, join))
        and previous is not None
        and alternate is not None
        and ssa.reads[gate.pc].get(reg) == previous
        and phi is not None
        and phi.incoming == {cfg.owner[gate.last]: previous, cfg.owner[fallback.last]: alternate}
        and ssa.private_join(phi, producer.start, join)
    )


def _prior_receiver(
    initial: Statement, gate: Statement, fallback: Statement, reg: int, folder: Folder
) -> bool:
    """A bypassed method receiver still supplies the result at the join."""
    if not folder.paired_tests or folder.jit or initial.start < 0:
        return False
    ssa = folder.ssa
    code = ssa.cfg.code
    join = fallback.last + 1
    if (
        initial.pc != initial.last
        or code[initial.pc].name != "GETTABLE"
        or gate.last != gate.pc + 1
        or code[gate.last].target != join
        or (phi := ssa.phis.get(join, {}).get(reg)) is None
    ):
        return False
    for incoming in phi.incoming.values():
        if (
            incoming[1]
            and ssa.lifetimes[incoming][0] < initial.start
            and any(
                pc < initial.start
                and code[pc].name == "SELF"
                and code[pc].b == reg < code[pc].a
                and ssa.reads[pc].get(reg) == incoming
                for pc in ssa.uses.get(incoming, ())
            )
        ):
            return True
    return False


def _tested_local_update(
    gate: Statement, write: Statement, reg: int, folder: Folder, *, fresh: bool
) -> bool:
    """Recognize a lazy update that evaluates its copied operand above the local."""
    ssa = folder.ssa
    code = ssa.cfg.code
    join = write.last + 1
    if (
        not folder.register_windows
        or code[gate.pc].a != reg
        or gate.start != gate.pc
        or gate.last != gate.pc + 1
        or write.start != gate.last + 1
        or (code[gate.last].name, code[gate.last].target) != ("JMP", join)
    ):
        return False
    move = code[write.last]
    if (
        fresh
        and move.name == "MOVE"
        and move.a == reg
        and move.b == reg + 1
        and write.pc == write.last
        and write.rhs[0].kind in ("call", "method")
        and write.rhs[0].pc == write.last - 1
        and write.start < write.last
        and (call := code[write.last - 1]).name == "CALL"
        and call.a == move.b
        and call.c == 2
        and (result := ssa.writes[call.pc].get(move.b)) is not None
        and ssa.reads[move.pc].get(move.b) == result
        and ssa.uses.get(result) == [move.pc]
    ):
        # The caller kept the tested value live throughout the second
        # call, then copied the result down into that same binding.
        return True
    if not code[gate.pc].modern:
        return False
    for op in code[write.start : write.last]:
        if (
            op.name == "TESTSET"
            and op.a == reg < op.b
            and (code[op.pc + 1].name, code[op.pc + 1].target) == ("JMP", join)
            and (value := ssa.reads[op.pc].get(op.b)) is not None
            and (lifetime := ssa.lifetimes.get(value)) is not None
            and write.start <= (start := lifetime[0]) < op.pc
            and ssa.writes[start].get(op.b) == value
        ):
            # An initializer would evaluate this operand in the result slot.
            # The higher temporary and the copy down require an active local.
            return True
    return False


def _tail_test(gate: Statement, write: Statement, folder: Folder) -> Instruction | None:
    """Identify the self-test immediately before an arm-ending jump."""
    if not folder.paired_tests or folder.jit:
        return None
    code = folder.ssa.cfg.code
    dst = write.lhs[0]
    end = write.last + 1
    if (
        dst.reg < 0
        or "[" in dst.text
        or write.local
        or not 0 < gate.last < end < len(code)
        or write.start != gate.last + 1
        or not write.start <= write.pc <= write.last
        or code[end].name != "JMP"
        or code[end].target in (None, end)
        or (code[gate.last - 1].name, code[gate.last - 1].a) != ("TEST", dst.reg)
        or code[gate.last].name != "JMP"
        or code[gate.last].target not in (end, code[end].target)
    ):
        return None
    return code[gate.last]


def _tail_update(
    gate: Statement, write: Statement, jump: Instruction, folder: Folder
) -> Statement | None:
    """Recover a value join that lands on the arm's transfer before it runs."""
    if jump.target != write.last + 1:
        return None
    test = folder.ssa.cfg.code[jump.pc - 1]
    keep = bool(test.c)
    value = _condition(invert(gate.rhs[0]) if keep else gate.rhs[0])
    tail = value
    while tail.kind == "bin" and tail.text == ("and" if keep else "or"):
        tail = tail.args[1]
    if not _same(tail, write.lhs[0]) or (tail.reg, tail.pc) != (test.a, test.pc):
        return None
    # The conditional edge leaves the tested value intact. Preserve
    # its exact value if that edge runs, including nil versus false.
    expr = Expr("bin", "or" if keep else "and", (value, _single_value(write)))
    return replace(write, rhs=(expr,), start=gate.start)


def _group(
    items: list[Statement],
    folder: Folder,
    named: set[str],
    historical: bool,
    retained: set[tuple[int, int]],
    initial: dict[str, int],
) -> None:
    volatile = folder.captured
    result: list[Statement] = []
    assigned_before: set[str] = set()
    for s in items:
        s = _explicit_fallback(s, folder)
        write = s.body[0] if s.kind == "if" and not s.other and len(s.body) == 1 else None
        if (
            write is not None
            and folder.jit
            and (choice := folder._literal_argument(write)) is not None
            and folder._choice_slot(write)
        ):
            # Consider the private choice while folding the surrounding test.
            write = choice
        if (
            write is None
            and folder.jit
            and s.kind == "if"
            and not s.other
            and result
            and _assignment(result[-1])
        ):
            ref, _ = _as_test(s.rhs[0])
            if _same(result[-1].lhs[0], ref):
                write = _jit_open_fallback(result[-1], s, ref, folder)
        if write is not None and _assignment(write):
            test, positive = _as_test(s.rhs[0])
            assigned = bool(result and _assignment(result[-1]) and _same(result[-1].lhs[0], test))
            # An established local can receive a value *before* a
            # separate test. Combining the two into x = t.k or value
            # would instead evaluate t.k above x and use TESTSET.
            # A comparison can also materialize a new Boolean before the
            # compiler emits a distinct TEST at its join.
            tested_write = (
                assigned
                and s.pc >= 0
                and folder.ssa.cfg.code[s.pc].name == "TEST"
                and result[-1].last + 1 == s.start
                and (
                    initial.get(test.text, s.start) <= result[-1].start
                    or _prior_receiver(result[-1], s, write, test.reg, folder)
                    or _tested_local_update(
                        s,
                        write,
                        test.reg,
                        folder,
                        fresh=test.text not in assigned_before
                        and result[-1].rhs[0].kind != "literal",
                    )
                    or (
                        result[-1].rhs[0].kind == "bin"
                        and result[-1].rhs[0].text in ("==", "~=", "<", "<=", ">", ">=")
                        and test.reg in folder.ssa.phis.get(s.start, {})
                    )
                )
            )
            # A freshly evaluated operand can share both its slot and
            # its exit with the next expression. Only an existing
            # binding distinguishes a separate update at a branch tail.
            copied_down = (
                assigned
                and result[-1].pc >= 0
                and (prior := folder.ssa.cfg.code[result[-1].pc]).name == "MOVE"
                and prior.a == test.reg < prior.b
            )
            tail_jump = (
                _tail_test(s, write, folder)
                if not assigned or tested_write or copied_down
                else None
            )
            if tail_jump is not None:
                # A statement-level test can bypass the arm's transfer.
                # Rewriting it as a value would add an edge to that jump.
                if joined := _tail_update(s, write, tail_jump, folder):
                    s = joined
            elif (
                test.kind == "reg"
                and not tested_write
                and (
                    test.text not in volatile
                    or (
                        test.reg in folder.immutable_slots and not folder.observed(test, write.last)
                    )
                    or (assigned and _private_test_initializer(result[-1], s, write, test, folder))
                )
                and _same(write.lhs[0], test)
                and not _reads(write.rhs[0], test)
            ):
                value = _single_value(write)
                left = test
                start = s.start
                # A TEST of the completed join reads a previously
                # assigned result. Flattening both expressions would
                # instead let the first test skip the second assignment.
                separate = (
                    folder.register_windows
                    and test.reg in folder.ssa.phis.get(s.start, {})
                    and assigned
                    and result[-1].rhs[0].kind == "bin"
                    and result[-1].rhs[0].text in ("and", "or")
                )
                if not separate and assigned and result[-1].rhs[0].kind != "literal":
                    start = result[-1].start
                    left = result.pop().rhs[0].single()
                expr = Expr("bin", "and" if positive else "or", (left, value))
                s = replace(write, rhs=(expr,), start=start)
                if separate:
                    retained.add((s.pc, s.last + 1))
        if (
            s.kind == "return"
            and len(s.rhs) == 1
            and result
            and _assignment(result[-1])
            and _same(result[-1].lhs[0], s.rhs[0])
            and not folder.returned_local(result[-1], s)
            and not (
                result[-1].pc >= 0
                and folder.ssa.cfg.code[result[-1].pc].test_copy
                and (
                    initial.get(s.rhs[0].text, s.start) <= result[-1].start
                    or (
                        # A copy down into an earlier binding stays below
                        # the result window of a direct return.
                        s.rhs[0].text in assigned_before
                        and folder.ssa.cfg.code[result[-1].pc].b > s.rhs[0].reg
                    )
                )
            )
            and not (historical and result[-1].rhs[0].kind in ("call", "method"))
            and (result[-1].pc, s.pc) not in retained
            and not (
                result[-1].last + 1 < s.start
                and close_level(folder.ssa.cfg.code[result[-1].last + 1]) >= 0
            )
            and s.rhs[0].text not in named
            and s.rhs[0].text not in volatile
        ):
            s.start = result[-1].start
            s.rhs = (result.pop().rhs[0].single(),)
        if s.kind in ("if", "while", "repeat"):
            s.rhs = (_condition(s.rhs[0]),)
        elif not historical and s.kind in ("assign", "return"):
            s.rhs = tuple(_logical_value(e) for e in s.rhs)
        if result and _assignment(result[-1]):
            assigned_before.add(result[-1].lhs[0].text)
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
        # A shared target can belong to an outer block. LuaJIT supports
        # goto, so keep the transfer and the original lexical bindings.
        if (
            at < len(items)
            and items[at].kind == "label"
            and items[at].dest == jump.dest
            and counts[jump.dest] == 1
        ):
            at += 1
        else:
            out.append(jump)
            # A lone Boolean load can be part of a compiler-generated
            # pair. Keep it grouped until the value join is resolved.
            if not all(
                s.kind == "raw"
                or (
                    _assignment(s)
                    and s.rhs[0].kind == "literal"
                    and s.rhs[0].text in ("true", "false")
                )
                for s in disabled
            ):
                out.extend(disabled)
                continue
        out.append(
            Statement(
                "if", jump.pc, rhs=(Expr("literal", "false"),), body=disabled, start=jump.start
            )
        )
    items[:] = out


def _resource_repeat(
    loop: Statement,
    after: Statement | None,
    counts: Counter[int],
    consumed: set[int],
    folder: Folder,
) -> None:
    """A repeat condition runs inside the scope of its to-be-closed locals."""
    if (
        loop.kind != "while"
        or loop.rhs != (Expr("literal", "true"),)
        or not loop.latch
        or not loop.body
    ):
        return
    code = folder.ssa.cfg.code
    back = loop.latch.pc
    if not 4 <= back < len(code) - 1 or code[back].name != "JMP" or code[back].target != loop.start:
        return
    # Lua 5.4 emits CLOSE/JMP twice. Lua 5.5 puts the exit close
    # after the backward jump and branches to it on success.
    early = code[back].version == "5.4"
    size = 3 if early else 1
    if len(loop.body) < size:
        return
    resource = loop.body[-size]
    first = back - size
    if (
        resource.kind != "do"
        or len(resource.body) < 2
        or resource.body[0].kind != "close"
        or not resource.latch
        or resource.latch.pc != first
        or code[first].name != "CLOSE"
        or code[first + 2].name != "CLOSE"
        or code[first].a != code[first + 2].a
    ):
        return
    test = resource.body[-1]
    if (
        test.kind != "if"
        or len(test.body) != 1
        or test.other
        or test.last != back - (4 if early else 3)
        or code[test.last].name != "JMP"
        or code[test.last].target != back - 1
    ):
        return
    transfer = test.body[0]
    if early:
        leave, label = loop.body[-2:]
        if (
            leave.kind != "break"
            or leave.pc != back - 2
            or code[leave.pc].target != back + 1
            or label.kind != "label"
            or label.dest is None
            or label.pc != back - 1
            or transfer.kind != "goto"
            or transfer.dest != label.dest
            or counts[label.dest] != 1
        ):
            return
        counts[label.dest] = 0
    elif (
        transfer.kind != "break" or transfer.pc != back - 2 or code[transfer.pc].target != back + 1
    ):
        return
    loop.kind = "repeat"
    loop.body[-size:] = resource.body[:-1]
    loop.rhs = (invert(test.rhs[0]),) if early else test.rhs
    loop.latch = replace(test, body=[], last=back if early else back + 1)
    if early or not after or after.kind != "label" or after.dest is None or after.pc != back + 2:
        return
    # In 5.5 a break has its own CLOSE and bypasses the shared one.
    # A jump from a nested loop would exit more than one loop.
    pending = list(loop.body)
    while pending:
        item = pending.pop()
        if item.kind in ("if", "do"):
            pending.extend(item.body)
            pending.extend(item.other)
        if (
            item.kind == "goto"
            and item.dest == after.dest
            and resource.pc < item.pc < back
            and code[item.pc].target == after.pc
            and code[item.pc - 1].name == "CLOSE"
            and code[item.pc - 1].a == code[first].a
        ):
            item.kind, item.dest, item.start = "break", None, item.pc - 1
            counts[after.dest] -= 1
            if not counts[after.dest]:
                consumed.add(after.dest)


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
    resources = any(op.name == "TBC" for op in folder.ssa.cfg.code)
    initial: dict[str, int] = {}
    if folder.register_windows:
        initial = {name: folder.names.scopes.get(name, (0, 0))[0] for name in named}
        for stmt in items:
            if (
                stmt.kind == "assign"
                and len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "literal"
                and stmt.rhs[0].text == "nil"
            ):
                for slot in stmt.lhs:
                    if (
                        slot.kind == "reg"
                        and stmt.pc >= 0
                        and folder.ssa.writes[stmt.pc].get(slot.reg) == (slot.reg, 1)
                    ):
                        initial.setdefault(slot.text, stmt.last + 1)

    def visit(body: list[Statement], follow: Statement | None = None) -> None:
        if folder.jit and counts:
            _boolean_exits(body, counts, follow, consumed)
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
        if folder.register_windows:
            joined: list[Statement] = []
            for source in body:
                stmt = _self_fallback(joined, source, folder)
                if stmt is not source:
                    # A direct return would allocate a different result slot.
                    retained.add((stmt.pc, stmt.last + 1))
                stmt = _logical_result(stmt, folder)
                joined.append(_jit_released_fallback(joined, stmt, folder))
            body[:] = joined
        elif folder.ssa.cfg.code and folder.ssa.cfg.code[0].modern:
            # A close in another block does not alter a private
            # LFALSESKIP/LOADTRUE pair at this join.
            for i, stmt in enumerate(body):
                if stmt.kind == "if":
                    body[i] = _logical_result(stmt, folder)
        # A fallback can itself end in a short circuit (e.g. a and b
        # or read() or default). Folding that inner assignment exposes
        # the enclosing diamond at the next label.
        before = len(body)
        _group(body, folder, named, historical, retained, initial)
        if len(body) < before:
            _diamonds(body, counts, folder, follow)
        if folder.jit:
            _private_joins(body, counts, folder)
        if folder.paired_tests and counts:
            _alternatives(body, counts)
            _skip_guard(body, counts, folder)
        if folder.jit:
            for stmt in body:
                if stmt.kind == "if":
                    stmt.rhs = (_jit_negations(stmt, folder),)
                elif stmt.kind in ("assign", "return") and len(stmt.rhs) == 1:
                    stmt.rhs = (_negated_call_value(stmt, folder),)
        if follow and follow.dest is not None:
            if body and body[-1] is follow:
                body.pop()
            elif not counts[follow.dest]:
                consumed.add(follow.dest)
        if resources:
            for i, stmt in enumerate(body):
                if stmt.kind == "while":
                    after = body[i + 1] if i + 1 < len(body) else follow
                    _resource_repeat(stmt, after, counts, consumed, folder)
        if consumed:
            body[:] = [s for s in body if s.kind != "label" or s.dest not in consumed]
        if not folder.register_windows and folder.ssa.cfg.code and folder.ssa.cfg.code[0].modern:
            upvalue_field_tables(folder, body)

    visit(items)
    return {
        s.dest for item in items for s in item.walk() if s.kind == "goto" and s.dest is not None
    }
