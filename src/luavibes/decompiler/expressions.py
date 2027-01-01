"""Recover register windows that were split by a value-producing branch."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from ..analysis import Value
from ..opcodes.tables import BINARY, COMPARE, MM, UNARY
from .assignments import assignments
from .ast import Expr, Statement, invert, truth
from .fold import (
    Folder,
    _before,
    _comparison_inputs,
    _key,
    _record_minimum,
    _single_value,
    _table_sizes,
)
from .jit_tables import place_constants, positional
from .simplify import jit_boolean_return


def _binding(stmt: Statement) -> bool:
    return (
        stmt.kind == "assign"
        and not stmt.local
        and len(stmt.lhs) == len(stmt.rhs) == 1
        and stmt.lhs[0].kind == "reg"
        and stmt.lhs[0].reg >= 0
    )


def _private_value(
    folder: Folder,
    part: Statement,
    ref: Expr,
    end: int,
    *,
    paired: bool = False,
    receiver: bool = False,
    closed_capture: bool = False,
) -> bool:
    """Require a unique definition, or a closed join whose only reader is ref."""
    slot = part.lhs[0]
    if (
        ref.kind != "reg"
        or ref.pc < 0
        or (slot.reg, slot.text) != (ref.reg, ref.text)
        or part.last + 1 != end
        or slot.text in folder.local_names
        or (not closed_capture and folder.observed(ref, ref.pc))
        or (part.pc, ref.pc) in folder.guidance.retain
        # A previous pass can establish that the source occupied
        # a separate lower slot. Keep that decision across joins.
        or (part.pc, ref.pc) in folder.retained_slots
    ):
        return False
    ssa = folder.ssa
    if paired:
        # TESTSET and the copy on its successful edge are one source
        # operand. The temporary cannot have another reader on either path.
        version = ssa.writes[part.pc].get(ref.reg)
        return (
            version is not None
            and end == ref.pc
            and end not in folder.targets
            and ssa.reads[end].get(ref.reg) == version
            and ssa.uses[version] == [end, end + 1]
        )
    phi = ssa.phis.get(end, {}).get(ref.reg)
    if phi is None:
        return end not in folder.targets and folder._single_use(part, ref.reg, ref)
    value = part.rhs[0]
    if (
        value.kind == "bin"
        and value.text in ("and", "or")
        and value.args[0].kind == "reg"
        and value.args[0].reg == slot.reg
        and value.args[0].text == slot.text
    ):
        # This join updates an existing local in place. Substitution
        # may both delete the write and change TEST into TESTSET.
        return False
    uses = ssa.uses.get(phi.value)
    # The method renderer already absorbed the saved receiver. Both
    # native reads denote the single receiver in the source expression.
    saved_receiver = (
        receiver
        and folder.jit is not None
        and ref.pc == end + 1
        and uses == [end, ref.pc]
        and (end, ref.reg) in folder.consumed
        and ssa.cfg.code[end].name == "MOVE"
        and ssa.cfg.code[ref.pc].name == "GETTABLE"
        and ssa.cfg.code[ref.pc].a == ref.reg
    )
    return (
        value.kind == "bin"
        and value.text in ("and", "or", "==", "~=", "<", "<=", ">", ">=")
        and ssa.reads[ref.pc].get(ref.reg) == phi.value
        and (uses == [ref.pc] or saved_receiver)
        and ssa.private_join(phi, part.start, end)
    )


def _return_test(
    folder: Folder, test: Statement, next_pc: int, *, copy: bool = False
) -> Expr | None:
    code = folder.ssa.cfg.code
    if (
        test.kind == "branch"
        and len(test.rhs) == 1
        and 0 <= test.start <= test.pc
        and test.last == test.pc + 1 == next_pc - 1
        and code[test.last].name == "JMP"
        and code[test.last].target == test.dest
        and (
            code[test.pc].name == "TESTSET"
            if copy
            else not test.body and code[test.pc].name in ("TEST", "EQ", "LT", "LE")
        )
    ):
        return replace(test.rhs[0], span=(test.start, test.last))
    return None


def _tested_value(
    folder: Folder, left: Statement, gate: Statement, right: Statement, use: int
) -> Statement | None:
    """Join a tested temporary with its fall-through value before one consumer."""
    ssa = folder.ssa
    code = ssa.cfg.code
    if not _binding(left) or not _binding(right):
        return None
    slot = right.lhs[0]
    reg = slot.reg
    join = right.last + 1
    if (
        (left.lhs[0].reg, left.lhs[0].text) != (reg, slot.text)
        or not 0 <= left.start <= left.last
        or not left.last + 1 == gate.start == gate.pc
        or code[gate.pc].name != "TEST"
        or code[gate.pc].a != reg
        or code[gate.pc].c not in (0, 1)
        or _return_test(folder, gate, right.start) is None
        or gate.dest != join
        or any(
            (part.pc, read) in folder.retained_slots or (part.pc, read) in folder.guidance.retain
            for part, read in ((left, gate.pc), (right, use))
        )
        or (initial := ssa.writes[left.pc].get(reg)) is None
        or ssa.reads[gate.pc].get(reg) != initial
        or (final := ssa.writes[right.pc].get(reg)) is None
        or not (phi := ssa.phis.get(join, {}).get(reg))
        or set(phi.incoming.values()) != {initial, final}
        or ssa.reads[use].get(reg) != phi.value
        or ssa.uses.get(phi.value) != [use]
        or not ssa.private_join(phi, left.start, join)
    ):
        return None
    value = Expr(
        "bin", "or" if code[gate.pc].c else "and", (_single_value(left), _single_value(right))
    )
    return replace(right, start=left.start, rhs=(value,))


def _tested_default(
    folder: Folder, flat: list[Statement], at: int, predicate: Expr, ref: Expr
) -> tuple[int, Expr] | None:
    """A defaulted value compared just before the result's Boolean loads."""
    if at < 3:
        return None
    test = flat[at]
    left, gate, right = flat[at - 3 : at]
    if (
        not 0 <= test.start == test.pc
        or folder.ssa.cfg.code[test.pc].semantic not in COMPARE
        or right.last + 1 != test.pc
        or not _binding(right)
        or (right.lhs[0].reg, right.lhs[0].text) != (ref.reg, ref.text)
        or right.rhs[0].kind != "literal"
        or (joined := _tested_value(folder, left, gate, right, test.pc)) is None
    ):
        return None
    reads = [e for e in predicate.walk() if e.kind == "reg" and e.reg == ref.reg]
    if len(reads) != 1 or (reads[0].pc, reads[0].text) != (test.pc, ref.text):
        return None
    value = replace(joined.rhs[0], span=(joined.start, joined.last))
    return at - 3, predicate.substitute(reads[0], value)


def _guarded_return_call(
    folder: Folder, flat: list[Statement], stop: int
) -> tuple[int, Statement] | None:
    """Rejoin a fallback call's arguments before structuring its outer short circuit."""
    ret = flat[stop]
    if stop < 6 or ret.kind != "return" or len(ret.rhs) != 1 or ret.rhs[0].kind != "reg":
        return None
    cfg = folder.ssa.cfg
    code = cfg.code
    ref = ret.rhs[0]
    reg = ref.reg
    call = flat[stop - 1]
    if (
        not _binding(call)
        or call.rhs[0].kind != "call"
        or not ret.start == ret.pc == call.last + 1 == call.pc + 1
        or (code[ret.pc].name, code[ret.pc].a, code[ret.pc].b) != ("RETURN", reg, 2)
        or (code[call.pc].name, code[call.pc].a, code[call.pc].c) != ("CALL", reg, 2)
        or (call.lhs[0].reg, call.lhs[0].text) != (reg, ref.text)
    ):
        return None

    # The truthy selected value jumps over the fallback's evaluation.
    first = max(2, stop - 64)
    at = stop - 2
    while at >= first and flat[at].kind in ("assign", "branch"):
        if flat[at].dest == ret.pc:
            break
        at -= 1
    else:
        return None
    guard, selected, test = flat[at - 2 : at + 1]
    begin = flat[at + 1].start
    if (
        not _binding(selected)
        or (selected.lhs[0].reg, selected.lhs[0].text) != (reg, ref.text)
        or (code[selected.pc].name, code[selected.pc].a, code[selected.pc].c) != ("CALL", reg, 2)
        or (code[test.pc].name, code[test.pc].a, code[test.pc].c) != ("TEST", reg, 1)
        or not selected.last + 1 == test.start == test.pc
        or _return_test(folder, test, begin) is None
        or guard.dest != begin
        or _return_test(folder, guard, selected.start) is None
        or (phi := folder.ssa.phis.get(ret.pc, {}).get(reg)) is None
        or not folder.ssa.private_join(phi, guard.start, ret.pc)
        # Keep every fallback argument on its own path and in its original frame.
        or any(
            code[pc].name == "CLOSE"
            or (folder.visible and folder.visible[pc] >> reg)
            or any(slot < reg for slot in cfg.effects[pc].writes)
            or (
                pc > begin
                and (block := cfg.blocks.get(pc)) is not None
                and any(
                    pred < 0 or not begin <= cfg.blocks[pred].stop - 1 < call.pc
                    for pred in block.predecessors
                )
            )
            for pc in range(begin, call.pc + 1)
        )
    ):
        return None

    parts: list[Statement] = []
    cursor = at + 1
    while cursor < stop - 1:
        part = flat[cursor]
        if cursor + 2 < stop - 1 and (
            joined := _tested_value(folder, part, flat[cursor + 1], flat[cursor + 2], call.pc)
        ):
            part = joined
            cursor += 2
        elif part.kind == "branch" and cursor + 1 < stop - 1 and _binding(flat[cursor + 1]):
            if joined := folder._tested_copy_argument(part, flat[cursor + 1], call.pc):
                part = joined
                cursor += 1
        if (
            not _binding(part)
            or any(
                node.reg >= reg or node.kind in ("function", "wrapped", "raw")
                for node in part.rhs[0].walk()
            )
            or (part.pc, call.pc) in folder.retained_slots
        ):
            return None
        parts.append(part)
        cursor += 1

    if not parts:
        return None
    joined = replace(call)
    folder._guarded_arguments(parts, joined)
    return (at + 1, joined) if not parts and joined.start == begin else None


def _return_window(
    folder: Folder, flat: list[Statement], stop: int
) -> tuple[int, Statement] | None:
    """Follow a PUC 5.1 result backward from its native Boolean materializer."""
    ret = flat[stop]
    if stop < 4 or ret.kind != "return" or len(ret.rhs) != 1 or ret.rhs[0].kind != "reg":
        return None
    ref = ret.rhs[0]
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    end = ret.pc
    reg = ref.reg
    if (
        not 3 <= ret.start == end
        or reg < 0
        or code[end].b != 2
        or code[end].a != reg
        or ref.text in folder.local_names
        or folder.observed(ref, end)
        or ssa.phis.get(end, {}).get(reg) is None
    ):
        return None
    jump, no, yes = code[end - 3 : end]
    if (
        jump.name != "JMP"
        or jump.target not in (end, yes.pc)
        or (no.name, no.a, no.b, no.c) != ("LOADBOOL", reg, 0, 1)
        or (yes.name, yes.a, yes.b, yes.c) != ("LOADBOOL", reg, 1, 0)
    ):
        return None

    def value(part: Statement, use: int) -> bool:
        return (
            _binding(part)
            and (part.lhs[0].reg, part.lhs[0].text) == (reg, ref.text)
            and (part.pc, use) not in folder.retained_slots
            and (part.pc, use) not in folder.guidance.retain
            and ssa.writes[part.pc].get(reg) is not None
        )

    at = stop - 1
    for op, kind, literal in ((yes, "assign", "true"), (no, "assignjump", "false")):
        loading = flat[at]
        if loading.pc == op.pc:
            if (
                loading.kind != kind
                or not loading.start == loading.last == op.pc
                or len(loading.lhs) != 1
                or (loading.lhs[0].reg, loading.lhs[0].text) != (reg, ref.text)
                or loading.rhs != (Expr("literal", literal),)
            ):
                return None
            at -= 1
        elif cfg.owner[op.pc] in cfg.idom:
            return None
    transfer = flat[at]
    tail = flat[at - 1]
    joined_guard = False
    operand = False
    boolean = False
    normalize = False

    def convert(value: Expr) -> Expr:
        return Expr("un", "not ", (Expr("un", "not ", (value,)),))

    if jump.target == yes.pc:
        condition = _return_test(folder, transfer, no.pc)
        if condition is None:
            return None
        boolean = True
        if merged := _tested_default(folder, flat, at, condition, ref):
            at, condition = merged
            joined_guard = True
        expr = truth(condition)
    elif (
        transfer.kind != "jump"
        or transfer.body
        or not transfer.start == transfer.pc == transfer.last == jump.pc
        or tail.last + 1 != jump.pc
        or not value(tail, end)
    ):
        return None

    else:
        expr = _single_value(tail)
        # PUC pushes a final double negation to the last value. Earlier
        # tests in the same expression jump straight to the Boolean
        # loads. Preserve the conversion on the group, once.
        if (
            expr.kind == "un"
            and expr.text == "not "
            and expr.args[0].kind == "un"
            and expr.args[0].text == "not "
            and jump.pc >= 2
            and all(
                (op.name, op.a, op.b) == ("NOT", reg, reg) for op in code[jump.pc - 2 : jump.pc]
            )
        ):
            normalize = True
            expr = expr.args[0].args[0]
        at -= 1
    while at and stop - at < 64:
        tail_start = flat[at].start
        test = flat[at - 1]
        # Comparisons may leave a Boolean even before an operand test
        # that preserves nil or another non-Boolean in the result slot.
        if test.dest in (no.pc, yes.pc):
            predicate = _return_test(folder, test, tail_start)
            if predicate is None:
                break
            positive = test.dest == yes.pc
            joined_guard |= code[test.pc].name == "TEST" and boolean
            boolean = True
            at -= 1
            if merged := _tested_default(folder, flat, at, predicate, ref):
                at, predicate = merged
                joined_guard = True
            condition = predicate if positive else invert(predicate)
            if code[test.pc].name == "TEST":
                prior_not = test.pc > test.start and code[test.pc - 1].name == "NOT"
                # A separate conversion can cover a larger subexpression
                # than the value immediately preceding this TEST. Leave
                # its boundary to the ordinary Boolean structurer.
                if normalize and prior_not:
                    return None
                if not normalize and not prior_not and truth(condition) is not condition:
                    return None
            expr = Expr(
                "bin",
                "or" if positive else "and",
                (condition if normalize else truth(condition), expr),
            )
            continue
        if (
            test.dest != end
            or not 0 <= test.pc < end
            or (native := code[test.pc]).a != reg
            or native.c not in (0, 1)
        ):
            break

        if native.name == "TESTSET":
            if (
                _return_test(folder, test, tail_start, copy=True) is None
                or len(test.body) != 1
                or not test.start == test.pc
                or not _binding(copy := test.body[0])
                or (copy.lhs[0].reg, copy.lhs[0].text) != (reg, ref.text)
                or copy.rhs[0].kind != "reg"
                or copy.rhs[0].reg != native.b
                or native.b >= reg
            ):
                break
            left = replace(copy.rhs[0], span=(test.start, test.last))
            at -= 1
        else:
            if at < 2 or native.name != "TEST":
                break
            part = flat[at - 2]
            if (
                _return_test(folder, test, tail_start) is None
                or not part.last + 1 == test.start == test.pc
                or not value(part, test.pc)
                or ssa.reads[test.pc].get(reg) != ssa.writes[part.pc][reg]
            ):
                break
            left = _single_value(part)
            at -= 2

        # A gate can skip an entire operand while its TEST returns the
        # operand itself on the short-circuit path.
        while at and stop - at < 64:
            gate = flat[at - 1]
            if gate.dest != tail_start:
                break
            predicate = _return_test(folder, gate, flat[at].start)
            if predicate is None:
                break
            left = Expr(
                "bin",
                "and" if native.c else "or",
                (invert(predicate) if native.c else predicate, left),
            )
            at -= 1
            joined_guard = True
        # A direct jump to RETURN can preserve a non-Boolean operand.
        # It lies outside any conversion on the fall-through value.
        if normalize:
            expr = convert(expr)
            normalize = False
        operand = True
        expr = Expr("bin", "or" if native.c else "and", (left, expr))

    if normalize:
        expr = convert(expr)
    start = flat[at].start
    if (
        not (joined_guard or (operand and boolean))
        or any(
            node.reg >= reg or node.kind in ("function", "wrapped", "raw") for node in expr.walk()
        )
        or any(
            (folder.visible and folder.visible[pc] >> reg)
            or any(slot < reg for slot in cfg.effects[pc].writes)
            or (
                pc > start
                and (block := cfg.blocks.get(pc)) is not None
                and any(
                    pred < 0 or not start <= cfg.blocks[pred].stop - 1 < end
                    for pred in block.predecessors
                )
            )
            for pc in range(start, end + 1)
        )
    ):
        return None
    return at, replace(ret, start=start, rhs=(expr,))


def recover_return_joins(folder: Folder, flat: list[Statement]) -> None:
    """Fold private value joins before their branches become statement guards."""
    stop = len(flat) - 1
    while stop >= 0:
        if (joined := _return_window(folder, flat, stop)) is not None:
            start, ret = joined
            flat[start : stop + 1] = [ret]
            stop = start
        elif (call := _guarded_return_call(folder, flat, stop)) is not None:
            start, fallback = call
            flat[start:stop] = [fallback]
            stop = start
        stop -= 1


def _result_window(folder: Folder, stmt: Statement) -> bool:
    """Can a name write or multi-result call retain an argument window?"""
    if _binding(stmt):
        return True
    if len(stmt.rhs) != 1 or not stmt.lhs or stmt.pc < 0:
        return False
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[stmt.pc]
    kind = stmt.rhs[0].kind
    if len(stmt.lhs) > 1:
        return kind in ("call", "method") and op.name == "CALL"
    if (
        stmt.lhs[0].kind in ("field", "index")
        and folder.paired_tests
        and not folder.jit
        and op.name == "SETTABLE"
        and 0 < stmt.pc
        and kind == "bin"
    ):
        arithmetic = code[stmt.pc - 1]
        return (
            op.a < op.c < op.rk_base
            and (op.b < op.c or op.b >= op.rk_base)
            and arithmetic.a == op.c
            and stmt.rhs[0].text == BINARY.get(arithmetic.semantic)
            and all(x.reg < op.c for x in stmt.lhs[0].walk())
        )
    if stmt.lhs[0].kind != "name":
        return False
    if kind == "concat":
        return op.name in ("SETGLOBAL", "SETTABUP")
    if stmt.pc > 0 and kind in ("bin", "un") and op.name == "SETGLOBAL" and op.version == "5.1":
        producer = code[stmt.pc - 1]
        # The store consumes the arithmetic result from the expression
        # window. A previously bound operand is below that window.
        return producer.a == op.a and (producer.semantic in BINARY or producer.name in UNARY)
    if folder.jit:
        return kind in ("call", "method") and op.name == "SETGLOBAL"
    if op.version != "5.1" or op.name != "SETGLOBAL" or kind != "call" or stmt.pc < 2:
        return False
    expr = stmt.rhs[0]
    concat, call = code[stmt.pc - 2 : stmt.pc]
    # The first pass can combine CONCAT, CALL and SETGLOBAL before the
    # structured pass has recovered the short-circuit arguments.
    if (
        expr.pc != call.pc
        or call.name != "CALL"
        or call.a != op.a
        or call.c != 2
        or call.b <= 2
        or concat.name != "CONCAT"
        or concat.a != concat.b
        or concat.a != call.a + call.b - 1
        or expr.args[-1].kind != "concat"
        or expr.args[-1].pc != concat.pc
    ):
        return False
    reads = ssa.reads[call.pc]
    method = reads.get(call.a)
    if method is None or not method[1]:
        return False
    at = ssa.lifetimes[method][0]
    return (
        0 <= at < concat.pc
        and code[at].name == "SELF"
        and code[at].a == call.a
        and ssa.writes[at].get(call.a) == method
        and (receiver := reads.get(call.a + 1)) is not None
        and ssa.writes[at].get(call.a + 1) == receiver
    )


def _saved_first_argument(
    folder: Folder,
    stmt: Statement,
    pc: int,
    part: Statement,
    ref: Expr,
    args: list[tuple[Expr, Statement]],
) -> bool:
    """Preserve the captured first argument's value before constructing the second."""
    jit, ssa = folder.jit, folder.ssa
    call = stmt.rhs[0]
    op = ssa.cfg.code[pc]
    if (
        not jit
        or op.name != "CALL"
        or call.kind != "call"
        or len(call.args) != 3
        or call.args[1] is not ref
        or ref.pc != pc
        or ref.reg != op.a + 1 + jit.call_gap
        or not 0 <= part.start == part.pc == part.last
        or len(args) != 1
    ):
        return False
    copy = ssa.cfg.code[part.pc]
    arg, init = args[0]
    if (
        (copy.name, copy.a, copy.b) != ("MOVE", ref.reg, part.rhs[0].reg)
        or arg is not call.args[2]
        or (arg.reg, arg.pc) != (ref.reg + 1, pc)
        or init.rhs[0].kind != "table"
    ):
        return False
    if init.pc in folder.private_arguments:
        return True
    # Some writers store nil placeholders in the template itself.
    # Only the fields already folded into it may precede the call.
    table = ssa.writes[init.pc].get(arg.reg)
    return (
        init.pc in jit.templates
        and table is not None
        and ssa.reads[pc].get(arg.reg) == table
        and all(k == pc or (k, arg.reg) in folder.consumed for k in ssa.uses[table])
    )


def _jit_open_return_copy(folder: Folder, stmt: Statement, part: Statement, ref: Expr) -> bool:
    """A fixed result or argument snapshots its register before the open call.

    LuaJIT emits an eager MOV for each such list item. The caller also
    checks the temporary's lifetime and its evaluation order.
    """
    jit = folder.jit
    if (
        jit is None
        or stmt.kind != "return"
        or len(stmt.rhs) < 2
        or not part.start == part.pc == part.last
    ):
        return False
    code = folder.ssa.cfg.code
    ret = code[stmt.pc]
    tail = stmt.rhs[-1]
    if (
        ret.name != "RETURN"
        or ret.b != 0
        or tail.kind not in ("call", "method")
        or not tail.expand
        or not 0 <= tail.pc == ret.pc - 1
    ):
        return False
    call = code[tail.pc]
    move = code[part.pc]
    source = part.rhs[0]
    if (
        call.name != "CALL"
        or call.c != 0
        or call.b < 2
        or call.b != len(tail.args) + int(tail.kind == "method")
        or call.a != ret.a + len(stmt.rhs) - 1
        or (move.name, move.a, move.b) != ("MOVE", ref.reg, source.reg)
        or source.pc != move.pc
        or not 0 <= source.reg < ret.a
        or "[" in source.text
    ):
        return False
    if ref.pc == ret.pc:
        index = ref.reg - ret.a
        return 0 <= index < len(stmt.rhs) - 1 and stmt.rhs[index] is ref
    if tail.kind != "call":
        return False
    index = ref.reg - call.a - jit.call_gap
    return ref.pc == call.pc and 0 < index < call.b and tail.args[index] is ref


def _operands(
    folder: Folder,
    out: list[Statement],
    stmt: Statement,
    *,
    minimum: int | None = None,
    return_prefix: bool = False,
) -> None:
    """Rejoin a contiguous prefix in the order the compiler evaluated it."""
    if (
        not out
        or (
            not _binding(out[-1])
            and not (folder.jit and stmt.kind == "return" and len(out[-1].lhs) > 1)
        )
        or stmt.kind not in ("assign", "call", "return", "forin")
        or (
            stmt.kind == "forin"
            and (
                len(stmt.rhs) != 1
                or stmt.rhs[0].kind not in ("call", "method")
                or stmt.rhs[0].pc < 0
            )
        )
        or not stmt.rhs
        or (stmt.kind == "assign" and not _result_window(folder, stmt))
        or (minimum is None and stmt.pc in folder.open_offsets)
    ):
        return
    root = Expr("list", args=stmt.rhs)
    if len(stmt.rhs) == 1 and stmt.rhs[0].kind not in (
        "call",
        "method",
        "index",
        "bin",
        "concat",
        "un",
    ):
        return
    # The first result or callable sets a lower bound for this expression's
    # temporary registers. Values below that window already had bindings.
    op = folder.ssa.cfg.code[stmt.pc]
    if stmt.kind == "forin":
        op = folder.ssa.cfg.code[stmt.rhs[0].pc]
        if op.name != "CALL" or op.c != (5 if op.modern else 4):
            return
    if minimum is not None:
        base = minimum
    elif op.name in ("SETTABUP", "SETTABLE"):
        base = op.c
    else:
        base = op.b if op.name == "MOVE" else op.a
    nodes = list(root.walk())
    volatile = folder.captured
    if folder.first_capture and stmt.rhs[0].kind == "call":
        # A nested call can use the slot of a future captured binding
        # before that local exists. No closure can observe this window.
        volatile = volatile.difference(
            e.text
            for e in nodes
            if e.kind == "reg" and stmt.last < folder.first_capture.get(e.reg, 0)
        )
    closed_callee = None
    if (
        folder.jit
        and folder.visible
        and stmt.rhs[0].kind == "call"
        and op.name == "CALL"
        and op.c == 2
    ):
        callee = stmt.rhs[0].args[0]
        if (
            callee.kind == "reg"
            and callee.reg == op.a
            and callee.pc == stmt.pc
            and folder.observed(callee, callee.pc)
            and not folder.visible[callee.pc] & (1 << callee.reg)
        ):
            # An earlier closure may have owned this slot. Its cell is
            # already closed before the new callee and the argument list.
            closed_callee = callee
            volatile = volatile - {callee.text}
    order = {id(e): i for i, e in enumerate(nodes)}
    refs = {e.reg: e for e in nodes if e.kind == "reg"}
    receivers = {id(e.args[0]) for e in nodes if e.kind == "method"}
    counts = Counter(e.reg for e in nodes if e.reg >= 0)
    end = stmt.start
    join = stmt.last + 1
    previous = len(order)
    args: list[tuple[Expr, Statement]] = []
    needed = return_prefix
    parts = 0
    for part in reversed(out):
        if (
            folder.jit
            and stmt.kind == "return"
            and part.start == part.pc == part.last == end - 1
            and end not in folder.targets
            and (slots := folder._nil_return_slots(part, stmt))
            and order[id(slots[-1])] < previous
        ):
            # KNIL can reserve several fixed slots before a later conditional
            # result. Keep scanning the same return window past that range.
            args.extend((ref, part) for ref in slots)
            previous, end = order[id(slots[0])], part.start
            parts += 1
            continue
        if not _binding(part):
            break
        reg = part.lhs[0].reg
        ref = refs.get(reg)
        value = part.rhs[0]
        if (
            args
            and folder.jit
            and value.kind in ("field", "index")
            and len(out) >= parts + 2
            and folder.ssa.cfg.code[part.pc].name == "GETTABLE"
        ):
            saved = out[-parts - 2]
            if (
                _binding(saved)
                and saved.lhs[0].reg == reg + folder.jit.call_gap + 1
                and folder.ssa.cfg.code[saved.pc].name == "MOVE"
            ):
                # Resolve this pair as a unit, after the arguments. The
                # saved receiver precedes the lookup in the native code.
                break
        paired = (
            op.name == "TESTSET"
            and op.b == reg
            and ref is not None
            and ref.pc == stmt.pc
            and reg > op.a
            and value.kind in ("name", "index", "field", "call", "method")
            and (
                (stmt.pc + 2 <= stmt.last and folder.reclaimed(reg, stmt.pc + 2))
                or (
                    # LuaJIT saves the joined receiver before it looks up
                    # the method in the reclaimed call slot.
                    value.kind in ("call", "method")
                    and folder.method_base(join) == reg
                    and (owner := folder.ssa.cfg.code[join].b) < reg
                    and (owner == op.a or value.kind == "call")
                    and (join, owner) in folder.consumed
                )
                or folder.reclaimed(
                    reg,
                    stmt.last + 1,
                    lower_tables=folder.jit is not None,
                    guard_transfers=op.version == "5.1",
                )
            )
        )
        if ref is not None and ref.pc >= 0:
            read = folder.ssa.cfg.code[ref.pc]
            if (
                folder.jit
                and read.name == "GETTABLE"
                and read.b == reg < read.a
                and read.c >= read.rk_base
                and value.kind == "bin"
                and value.text in ("and", "or")
                and read.pc == end
                and reg in folder.ssa.phis.get(end, {})
            ):
                # TGETS above its receiver keeps the joined value in
                # a binding. Folding it would read and write one slot.
                break
            if (
                folder.jit
                and read.semantic in BINARY
                and read.a == read.b == reg
                and reg < read.c < read.rk_base
                and read.pc == op.pc
                and value.kind == "bin"
                and value.text in ("and", "or")
                and reg in folder.ssa.phis.get(end, {})
                and any(
                    test.name == "TESTSET" and test.a == reg < test.b
                    for test in folder.ssa.cfg.code[part.start : part.last]
                )
            ):
                # The short circuit writes a lower local. Its update and the
                # later arithmetic use that same slot, leaving the right
                # operand a separate scratch window.
                break
            if read.semantic in ("EQ", "LT", "LE") and ref.pc + 3 <= stmt.last:
                load, test = folder.ssa.cfg.code[ref.pc + 2 : ref.pc + 4]
                if (
                    load.semantic == "LOADBOOL"
                    and test.test_copy
                    and test.a == reg < load.a == test.b
                ):
                    # The condition consumed an existing binding. Its
                    # true/false alternative was built in a higher slot.
                    break
            if (
                read.name in ("TEST", "TESTSET")
                and value.kind == "bin"
                and value.text in ("==", "~=", "<", "<=", ">", ">=")
            ):
                # A comparison was first materialized as a Boolean.
                # Inlining it as a predicate removes both LOADBOOLs.
                break
            if (
                (read.name in UNARY or read.semantic in BINARY)
                and read.a < reg
                and stmt.last + 1 < len(folder.ssa.writes)
                and reg + 1 in folder.ssa.writes[stmt.last + 1]
            ):
                # The result overwrites a lower binding, while the next
                # expression still allocates above this operand.
                break
        if (
            ref is None
            or reg < base
            or counts[reg] != 1
            or order[id(ref)] >= previous
            or not _private_value(
                folder,
                part,
                ref,
                end,
                paired=paired,
                receiver=id(ref) in receivers,
                closed_capture=ref is closed_callee
                and folder.ssa.cfg.code[part.pc].name == "GETGLOBAL",
            )
            or folder.ssa.cfg.code[ref.pc].name == "MOVE"
            or (
                value.kind == "reg"
                and value.text in folder.captured
                and not _saved_first_argument(folder, stmt, op.pc, part, ref, args)
                and not _jit_open_return_copy(folder, stmt, part, ref)
            )
            or not _before(root, ref, volatile, folder.delayed_method)
        ):
            break
        needed |= paired or reg in folder.ssa.phis.get(end, {}) or value.kind == "table"
        args.append((ref, part))
        parts += 1
        previous, end = order[id(ref)], part.start
    if not args or not needed:
        return
    # Check the entire window before making substitutions. A nested call
    # has its own PC and can share a slot with the result of the outer call.
    for ref, part in args:
        root = root.substitute(ref, _single_value(part))
    stmt.start, stmt.rhs = end, root.args
    del out[-parts:]
    puc51 = folder.paired_tests and not folder.jit
    jit_open_call = folder.jit is not None and op.name in ("CALL", "TAILCALL") and not op.b
    if _jit_literal_return_method(folder, out, stmt):
        # Recovering the lookup exposes the fixed return values. They
        # already occupy the RETM prefix, even without a branch join.
        _operands(folder, out, stmt, return_prefix=True)
    elif minimum is None and out and (root.args[0].kind == "call" or puc51):
        if _method_call(folder, out, stmt) and (puc51 or jit_open_call):
            # CALLM evaluates its callee before the open argument. Rejoin
            # that native slot after recovering the argument's method lookup.
            _enclosing_call_window(folder, out, stmt)


def _parallel_receivers(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Save consecutive upvalue or global receivers before a shared multivalue call."""
    if (
        not folder.jit
        or stmt.kind != "assign"
        or stmt.local
        or len(stmt.lhs) < 2
        or len(stmt.rhs) != 1
        or stmt.rhs[0].kind != "call"
        or not stmt.rhs[0].expand
        or stmt.last != stmt.pc + len(stmt.lhs)
    ):
        return
    # The last result can go to a local or global before the fields
    # are committed in reverse order.
    count = len(stmt.lhs) - int(stmt.lhs[-1].kind in ("reg", "name"))
    if len(out) < count or not all(item.kind == "field" for item in stmt.lhs[:count]):
        return
    parts = out[-count:]
    cfg = folder.ssa.cfg
    code = cfg.code
    fields = stmt.lhs[:count]
    call = code[stmt.pc]
    if (
        call.name != "CALL"
        or call.c != len(stmt.lhs) + 1
        or call.a < count
        or stmt.last + 1 >= len(code)
        or code[stmt.last + 1].name not in ("GETUPVAL", "GETGLOBAL")
        or code[stmt.last + 1].a != call.a - count
        or stmt.last + 1 in folder.targets
    ):
        return
    if count < len(stmt.lhs):
        copy = code[stmt.pc + 1]
        if stmt.lhs[-1].kind == "name":
            if copy.name != "SETGLOBAL" or copy.a != call.a + count:
                return
        elif not (
            copy.name == "MOVE"
            and 0 <= copy.a == stmt.lhs[-1].reg < call.a - count
            and copy.b == call.a + count
        ):
            return
    sites: list[int] = []
    for n, (part, left) in enumerate(zip(parts, fields, strict=True)):
        ref = left.args[0]
        write = code[stmt.last - n]
        if (
            not _binding(part)
            or part.rhs[0].kind != "name"
            or part.pc < 0
            or not part.start == part.pc == part.last == stmt.start - count + n
            or cfg.owner[part.pc] != cfg.owner[stmt.last]
            or code[part.pc].name not in ("GETUPVAL", "GETGLOBAL")
            or ref.kind != "reg"
            or ref.pc != write.pc
            or ref.reg != call.a - count + n
            or write.name != "SETTABLE"
            or write.a != ref.reg
            or write.b < write.rk_base
            or write.c != call.a + n
            or not _private_value(folder, part, ref, part.pc + 1)
        ):
            return
        sites.extend((part.pc, write.pc))
    if any(code[p.pc].name == "GETGLOBAL" for p in parts):
        # A global lookup followed by its key introduces the two names
        # together. Separate saved receivers introduce all globals first.
        jit = folder.jit
        slots = jit.jit_gc_slots
        if folder._constant_first_use is None:
            folder._constant_first_use = {slot: pc for pc, slot in reversed(slots.items())}
        sites.extend(range(stmt.start, stmt.pc))
        first = jit.native_pcs[parts[0].pc]
        keys = list(
            dict.fromkeys(
                key
                for pc in sites
                if (key := slots.get(jit.native_pcs[pc])) is not None
                and folder._constant_first_use[key] >= first
            )
        )
        if keys != sorted(keys):
            return
    stmt.lhs = (
        *(replace(dst, args=(_single_value(p),)) for dst, p in zip(fields, parts, strict=True)),
        *stmt.lhs[count:],
    )
    stmt.start = parts[0].start
    del out[-count:]


def _indexed_arithmetic_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Rejoin an in-place arithmetic window whose right lookup uses a lazy key."""
    if (
        not folder.paired_tests
        or folder.jit
        or store.kind != "assign"
        or store.local
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "field"
        or store.pc < 3
        or store.last != store.pc
    ):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    lookup, arithmetic, put = code[store.pc - 2 : store.pc + 1]
    base = store.lhs[0].args[0]
    if (
        put.name != "SETTABLE"
        or put.b < put.rk_base
        or base.kind != "reg"
        or base.pc != put.pc
        or not 0 <= base.reg == put.a < put.c
        or "[" in base.text
        or lookup.name != "GETTABLE"
        or not 0 <= lookup.b < put.c
        or lookup.a != lookup.c
        or (arithmetic.a, arithmetic.b, arithmetic.c) != (put.c, put.c, lookup.a)
        or lookup.a != put.c + 1
        or lookup.a not in ssa.phis.get(lookup.pc, {})
        or arithmetic.pc in folder.targets
        or put.pc in folder.targets
    ):
        return

    expr = store.rhs[0]
    pending = len(out)
    start = store.start
    if expr.kind == "reg":
        # A captured receiver can cause the first pass to keep the
        # arithmetic result separate from the final store.
        if (
            (expr.reg, expr.pc) != (put.c, put.pc)
            or not out
            or not _binding(out[-1])
            or not _private_value(folder, out[-1], expr, start)
        ):
            return
        result = out[-1]
        if result.pc != arithmetic.pc or result.last != arithmetic.pc:
            return
        expr, start = result.rhs[0], result.start
        pending -= 1
    if expr.kind != "bin" or expr.text != BINARY.get(arithmetic.semantic):
        return
    left, right = expr.args
    if right.kind != "index":
        return
    table, key = right.args
    if table.kind != "reg" or (table.reg, table.pc) != (lookup.b, lookup.pc) or "[" in table.text:
        return

    if start == lookup.pc:
        if pending < 2 or not (_binding(out[pending - 2]) and _binding(out[pending - 1])):
            return
        saved, choice = out[pending - 2 : pending]
        if (
            not 0 <= saved.start == saved.pc == saved.last == choice.start - 1
            or (left.reg, left.pc) != (arithmetic.b, arithmetic.pc)
            or (key.reg, key.pc) != (lookup.c, lookup.pc)
            or not _private_value(folder, saved, left, choice.start)
            or not _private_value(folder, choice, key, lookup.pc)
        ):
            return
        left, key = _single_value(saved), _single_value(choice)
        start, pending = saved.start, pending - 2
    elif key.span != (start + 1, lookup.pc - 1):
        return

    read = code[start]
    if (
        (read.name, read.a, read.b, read.c) != ("GETTABLE", put.c, put.a, put.b)
        or left.kind != "field"
        or (left.text, left.pc) != (store.lhs[0].text, start)
        or (receiver := left.args[0]).kind != "reg"
        or (receiver.text, receiver.reg, receiver.pc) != (base.text, base.reg, start)
        or key.kind != "bin"
        or key.text not in ("and", "or")
    ):
        return
    # PUC 5.1 reads a plain local index receiver at GETTABLE and a
    # plain local destination at SETTABLE, even when a closure can
    # change them. Only the first GETTABLE snapshots a value.
    store.rhs = (replace(expr, args=(left, replace(right, args=(table, key)))),)
    store.start = start
    del out[pending:]


def _logical_index_store(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Restore a dynamic read between two preloaded LuaJIT upvalue tables."""
    if (
        not folder.jit
        or len(out) < 3
        or stmt.kind != "assign"
        or stmt.local
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.lhs[0].kind != "index"
        or stmt.rhs[0].kind != "index"
        or stmt.start + 1 != stmt.pc
        or not all(_binding(x) for x in out[-3:])
    ):
        return
    dst, src, value = out[-3:]
    left, key = stmt.lhs[0].args
    right, index = stmt.rhs[0].args
    code = folder.ssa.cfg.code
    load = code[stmt.start]
    put = code[stmt.pc]
    if (
        not all(z.kind == "reg" for z in (left, key, right, index))
        or not 0 <= key.reg < left.reg
        or right.reg != left.reg + 1
        or index.reg != right.reg + 1
        or key.text in folder.captured
        or "[" in key.text
        or not (value.rhs[0].kind == "bin" and value.rhs[0].text in ("and", "or"))
        or index.reg not in folder.ssa.phis.get(stmt.start, {})
        or not _private_value(folder, value, index, stmt.start)
        or (load.name, load.a, load.b, load.c) != ("GETTABLE", right.reg, right.reg, index.reg)
        or (put.name, put.a, put.b, put.c) != ("SETTABLE", left.reg, key.reg, right.reg)
    ):
        return
    for part, ref, after in ((dst, left, src.start), (src, right, value.start)):
        if (
            not 0 <= part.pc == part.start == part.last
            or part.pc + 1 != after
            or part.rhs[0].kind != "name"
            or code[part.pc].name != "GETUPVAL"
            or not _private_value(folder, part, ref, after)
        ):
            return
    stmt.lhs = (replace(stmt.lhs[0], args=(_single_value(dst), key)),)
    stmt.rhs = (replace(stmt.rhs[0], args=(_single_value(src), _single_value(value))),)
    stmt.start = dst.start
    del out[-3:]


def _jit_field_fallback(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Recognize a lazy arithmetic or concatenation operand before a field write."""
    if (
        not folder.jit
        or len(out) < 2
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind not in ("field", "index")
        or store.rhs[0].kind != "reg"
        or store.pc != store.start
    ):
        return
    init, guard = out[-2:]
    if (
        not _binding(init)
        or init.rhs[0].kind not in ("field", "index")
        or not 0 <= init.start == init.pc == init.last
        or init.last + 1 != guard.pc
        or guard.start != guard.pc
        or guard.kind != "if"
        or guard.other
        or len(guard.body) != 1
        or guard.pc + 1 != guard.last
        or len(guard.rhs) != 1
        or guard.rhs[0].kind != "un"
        or guard.rhs[0].text != "not "
        or not _binding(fallback := guard.body[0])
        or fallback.start != guard.last + 1
        or fallback.pc != fallback.last
        or fallback.last + 1 != store.pc
        or fallback.rhs[0].kind not in ("bin", "concat")
    ):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    read, test, branch = code[init.pc : guard.last + 1]
    write = code[store.pc]
    reg = read.a
    if (
        read.name != "GETTABLE"
        or write.name != "SETTABLE"
        or not 0 <= write.a == read.b < reg == write.c < write.rk_base
        or read.c < read.rk_base
        or write.b < write.rk_base
        or (test.name, test.a, test.c) != ("TEST", reg, 1)
        or branch.name != "JMP"
        or branch.target != store.pc
        or not (
            (fallback.rhs[0].kind == "bin" and code[fallback.pc].semantic in BINARY)
            or (
                fallback.rhs[0].kind == "concat"
                and code[fallback.pc].name == "CONCAT"
                and code[fallback.pc].b == reg
                and all(x.reg < reg for x in fallback.rhs[0].walk())
            )
        )
        or any(
            x.kind != "reg" or x.reg != reg or x.text != init.lhs[0].text
            for x in (guard.rhs[0].args[0], fallback.lhs[0], store.rhs[0])
        )
        or (start := ssa.writes[init.pc].get(reg)) is None
        or (finish := ssa.writes[fallback.pc].get(reg)) is None
        or ssa.reads[guard.pc].get(reg) != start
        or (phi := ssa.phis.get(store.pc, {}).get(reg)) is None
        or phi.incoming != {ssa.cfg.owner[branch.pc]: start, ssa.cfg.owner[fallback.pc]: finish}
        or not (
            folder.reclaimed(reg, store.pc + 1)
            or (
                store.pc + 2 == len(code)
                and code[-1].name == "RETURN"
                and code[-1].b in (1, 2)
                and all(r < reg for r in ssa.reads[-1])
            )
        )
    ):
        return
    value = Expr("bin", "or", (_single_value(init), _single_value(fallback)))
    tmp = replace(fallback, rhs=(value,), start=init.start)
    if read.c != write.b and folder._field_order(tmp, store) != "key":
        return
    if folder._conditional_store(tmp, store):
        del out[-2:]


def _jit_lazy_index_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Rejoin a private lookup whose lazy key was evaluated after its table."""
    jit, ssa = folder.jit, folder.ssa
    code = ssa.cfg.code
    if (
        not jit
        or len(out) < 2
        or store.kind != "assign"
        or store.local
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "field"
        or store.rhs[0].kind != "index"
        or not 0 <= store.start == store.pc - 1
        or store.last != store.pc
        or store.pc + 1 >= len(code)
        or store.pc in folder.targets
        or not all(_binding(part) for part in out[-2:])
    ):
        return
    table, key = store.rhs[0].args
    receiver, choice = out[-2:]
    lookup, put, after = code[store.start : store.pc + 2]
    slot = lookup.a
    base = store.lhs[0].args[0]
    if (
        lookup.name != "GETTABLE"
        or (lookup.b, lookup.c) != (slot, slot + 1)
        or put.name != "SETTABLE"
        or not 0 <= put.a < slot == put.c
        or put.b < put.rk_base
        or (base.kind, base.reg, base.pc) != ("reg", put.a, put.pc)
        or (table.reg, table.pc) != (slot, lookup.pc)
        or (key.reg, key.pc) != (slot + 1, lookup.pc)
        or any("[" in ref.text for ref in (base, table, key))
        # A copied local snapshots its original value. A bare local
        # in a LuaJIT index is read after evaluating the key.
        or receiver.rhs[0].kind == "reg"
        or choice.rhs[0].kind != "bin"
        or choice.rhs[0].text not in ("and", "or")
        or key.reg not in ssa.phis.get(lookup.pc, {})
        or not _private_value(folder, choice, key, lookup.pc)
        or not _private_value(folder, receiver, table, choice.start)
        or (result := ssa.writes[lookup.pc].get(slot)) is None
        or ssa.reads[put.pc].get(slot) != result
        or ssa.uses.get(result) != [put.pc]
    ):
        return
    # An exit can release the lookup's slots. A jump with a higher frame
    # can carry explicit locals even when the store is their last reader.
    if after.name == "RETURN":
        released = after.b != 0 and all(reg < slot for reg in ssa.reads[after.pc])
    else:
        released = (
            after.name == "JMP"
            and after.target is not None
            and after.target > after.pc
            and jit.jit_jump_bases.get(jit.native_pcs[after.pc]) == slot
        )
    if (
        not released
        or folder._field_order(replace(store, start=receiver.start, last=lookup.pc), store)
        == "value"
    ):
        return
    store.start = receiver.start
    store.rhs = (replace(store.rhs[0], args=(_single_value(receiver), _single_value(choice))),)
    del out[-2:]


def _upvalue_key(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Restore the key computed before a 5.2+ upvalue table read."""
    if (
        folder.paired_tests
        or not out
        or not _binding(out[-1])
        or (stmt.kind != "return" and not _binding(stmt))
        or len(stmt.rhs) != 1
        or stmt.rhs[0].kind != "index"
    ):
        return
    table, key = stmt.rhs[0].args
    if table.kind != "name" or key.kind != "reg" or key.pc < 0:
        return
    code = folder.ssa.cfg.code
    read = code[key.pc]
    if read.c != key.reg:
        return
    if stmt.kind == "assign" and key.reg in folder.ssa.phis.get(stmt.last + 1, {}):
        # This assignment feeds a larger conditional. Its key may
        # already be using the result slot on only one incoming path.
        return
    if read.modern:
        # GETUPVAL can follow the entire key expression, even when a
        # call in that expression changes which table is captured.
        if (
            read.name != "GETTABLE"
            or key.pc != stmt.start + 1
            or abs(read.b - key.reg) != 1
            or read.a != min(read.b, key.reg)
            or code[stmt.start].name != "GETUPVAL"
            or code[stmt.start].a != read.b
        ):
            return
    elif read.name != "GETTABUP" or read.a != key.reg or key.pc != stmt.start:
        return
    part = out[-1]
    if part.rhs[0].kind in ("reg", "literal") or not _private_value(folder, part, key, stmt.start):
        return
    stmt.rhs = (replace(stmt.rhs[0], args=(table, _single_value(part))),)
    stmt.start = out.pop().start


def _ordered_comparison(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Restore the evaluation order of a comparison that reuses its first operand's slot."""
    if (
        folder.jit
        or not folder.infer_order
        or len(out) < 2
        or stmt.kind not in ("return", "assign")
        or len(stmt.rhs) != 1
    ):
        return
    predicate = stmt.rhs[0]
    comparison = (
        predicate.args[0] if predicate.kind == "un" and predicate.text == "not " else predicate
    )
    if comparison.kind != "bin" or comparison.text not in ("<", "<="):
        return
    high, low = comparison.args
    pc = stmt.start
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    if (
        high.kind != "reg"
        or low.kind != "reg"
        or high.pc != low.pc
        or low.pc != pc
        or high.reg != low.reg + 1
        or not 0 <= pc < len(code) - 3
        or pc in folder.guidance.reversed
        or pc in folder.order_conflicts
    ):
        return
    op, jump, no, yes = code[pc : pc + 4]
    reg = low.reg
    if (
        op.name != ("LT" if comparison.text == "<" else "LE")
        or _comparison_inputs(op) != (high.reg, reg)
        or high.reg >= op.rk_base
        or jump.name != "JMP"
        or jump.target != yes.pc
        or no.a != yes.a
        or no.a != reg
        or not (
            (no.name, yes.name) == ("LFALSESKIP", "LOADTRUE")
            or (
                (no.name, no.b, no.c) == ("LOADBOOL", 0, 1)
                and (yes.name, yes.b, yes.c) == ("LOADBOOL", 1, 0)
            )
        )
    ):
        return
    join = yes.pc + 1
    if stmt.kind == "return":
        # A direct return uses the free slot. An existing local can be
        # overwritten by the same Boolean loads, so heed the frame marker.
        ret = code[stmt.pc]
        if (
            not stmt.pc == stmt.last == join
            or ret.a != reg
            or not (ret.name == "RETURN1" or (ret.name == "RETURN" and ret.b == 2))
            or (
                join == len(code) - 2
                and folder.final_slots is not None
                and folder.final_slots != reg
            )
        ):
            return
    elif (
        not _binding(stmt)
        or stmt.pc != pc
        or stmt.last != yes.pc
        or stmt.lhs[0].reg != reg
        or folder.names.scopes.get(stmt.lhs[0].text, (-1, -1))[0] != join
    ):
        # Debug data can prove this is a new binding whose initializer
        # starts in the recycled slot.
        return

    first, second = out[-2:]
    if (
        not _binding(first)
        or not _binding(second)
        or not _private_value(folder, first, low, second.start)
        or not _private_value(folder, second, high, pc)
        or not any(item.lhs[0].reg in ssa.phis.get(item.last + 1, {}) for item in (first, second))
        or any(
            (folder.visible and folder.visible[k] >> reg)
            or any(slot < base for slot in cfg.effects[k].writes)
            for item, base in ((first, reg), (second, high.reg))
            for k in range(item.start, item.last + 1)
        )
        or any(
            pred < 0 or cfg.blocks[pred].stop - 1 not in range(first.start, join)
            for k in range(first.start + 1, min(join + 1, len(code)))
            if (block := cfg.blocks.get(k)) is not None
            for pred in block.predecessors
        )
    ):
        return
    value = replace(
        comparison,
        text=">" if comparison.text == "<" else ">=",
        args=(_single_value(first), _single_value(second)),
    )
    stmt.start = first.start
    stmt.rhs = (predicate.substitute(comparison, value),)
    del out[-2:]


def _tested_comparison(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin a private comparison or short circuit before an equality test."""
    if (
        stmt.kind != "if"
        or not 0 <= stmt.start <= stmt.pc
        or stmt.last != stmt.pc + 1
        or not out
        or not _binding(out[-1])
        or stmt.rhs[0].kind != "bin"
        or not (
            stmt.rhs[0].text in ("==", "~=")
            or (folder.jit and stmt.rhs[0].text in ("<", "<=", ">", ">="))
        )
    ):
        return
    comparison = stmt.rhs[0]
    ref, other = comparison.args
    part = out[-1]
    value = part.rhs[0]
    if stmt.pc != stmt.start and folder.jit:
        # The conditional value is complete before the higher operand
        # is read. A > or >= reverses the VM operands, but evaluating a
        # captured name first could observe it before the guard's call.
        ssa = folder.ssa
        cfg = ssa.cfg
        load, test = cfg.code[stmt.start], cfg.code[stmt.pc]
        if ref.kind != "reg":
            inverse = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}
            if comparison.text not in inverse:
                return
            ref, other = other, ref
            comparison = replace(comparison, text=inverse[comparison.text], args=(ref, other))
        if (
            stmt.pc != stmt.start + 1
            or ref.kind != "reg"
            or ref.pc != stmt.pc
            or (load.name, other.kind)
            not in (("GETUPVAL", "name"), ("GETGLOBAL", "name"), ("LOADK", "literal"))
            or load.a != ref.reg + 1
            or test.name not in ("EQ", "LT", "LE")
            or {test.b, test.c} != {ref.reg, load.a}
            or cfg.code[stmt.last].name != "JMP"
            or cfg.owner[stmt.start] != cfg.owner[stmt.pc]
            or (slot := ssa.writes[stmt.start].get(load.a)) is None
            or ssa.reads[stmt.pc].get(load.a) != slot
            or ssa.uses.get(slot) != [stmt.pc]
        ):
            return
    elif stmt.pc != stmt.start:
        code = folder.ssa.cfg.code
        # The right operand was a single upvalue read above the
        # short-circuit result. The guard then reclaims both slots.
        if (
            not folder.paired_tests
            or folder.jit
            or stmt.pc != stmt.start + 1
            or ref.kind != "reg"
            or other.kind != "name"
            or code[stmt.start].name != "GETUPVAL"
            or code[stmt.start].a != ref.reg + 1
            or code[stmt.pc].name != "EQ"
            or code[stmt.pc].b != ref.reg
            or code[stmt.pc].c != ref.reg + 1
            or code[stmt.last].name != "JMP"
            or folder.ssa.cfg.owner[stmt.start] != folder.ssa.cfg.owner[stmt.pc]
            or (version := folder.ssa.writes[stmt.start].get(ref.reg + 1)) is None
            or folder.ssa.uses.get(version) != [stmt.pc]
        ):
            return
    elif other.kind == "reg":
        # The second compare may use a lower, stable local instead
        # of a Boolean literal. Keep the native operand order.
        if ref.reg != part.lhs[0].reg:
            ref, other = other, ref
        if (
            other.kind != "reg"
            or other.pc != stmt.pc
            or not 0 <= other.reg < ref.reg
            or other.text in folder.captured
            or "[" in other.text
        ):
            return
    elif other.kind != "literal" or (not folder.jit and other.text not in ("true", "false")):
        return
    if (
        value.kind != "bin"
        or value.text not in ("==", "~=", "<", ">", "<=", ">=", "and", "or")
        or not _private_value(folder, part, ref, stmt.start)
    ):
        return
    after = stmt.last + 1
    if folder.jit:
        jump = folder.jit.native_pcs[stmt.last]
        if folder.jit.jit_jump_bases.get(jump) != ref.reg:
            return
    elif after >= len(folder.ssa.writes) or ref.reg not in folder.ssa.writes[after]:
        return
    stmt.rhs = (comparison.substitute(ref, _single_value(part)),)
    stmt.start = out.pop().start


def _jit_compared_call(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Retry fixed-call arguments completed after the guarded-call pass."""
    jit = folder.jit
    if jit is None or stmt.kind != "if" or not out or len(stmt.rhs) != 1:
        return
    predicate = test = stmt.rhs[0]
    while (test.kind == "un" and test.text == "not ") or (
        test.kind == "bin" and test.text in ("and", "or")
    ):
        test = test.args[0]
    call = folder._guarded_compare_operand(stmt, test)
    if call is test or stmt.pc >= stmt.last:
        return

    ssa = folder.ssa
    cfg = ssa.cfg
    invoke, jump = cfg.code[call.pc], cfg.code[stmt.pc + 1]
    if (
        invoke.b != len(call.args)
        or cfg.owner[call.pc] != cfg.owner[stmt.pc]
        or jump.name != "JMP"
        or jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) != invoke.a
        or (result := ssa.writes[call.pc].get(invoke.a)) is None
        or ssa.uses.get(result) != [stmt.pc]
    ):
        return
    width = 0
    for i, ref in enumerate(call.args):
        if ref.kind != "reg" or ref.pc != call.pc:
            break
        if ref.reg != invoke.a + i + (jit.call_gap if i else 0):
            return
        width += 1
    if not 2 <= width <= len(out):
        return

    parts = out[-width:]
    refs = call.args[:width]
    saved_method = (
        width >= 3
        and _binding(parts[0])
        and parts[0].pc >= 0
        and parts[0].lhs[0].reg == refs[1].reg
        and cfg.code[parts[0].pc].name == "MOVE"
    )
    if saved_method:
        refs = (refs[1], refs[0], *refs[2:])
    # A native frame slot is reusable only when every path builds the
    # same argument before the call, with no remaining local or phi use.
    for i, (part, ref) in enumerate(zip(parts, refs, strict=True)):
        end = parts[i + 1].start if i + 1 < width else stmt.start
        if not _binding(part) or not _private_value(folder, part, ref, end):
            return
    start = parts[0].start
    if (
        not 0 <= start < call.pc
        or not folder._private_fill(start, call.pc)
        or any(reg < invoke.a for pc in range(start, call.pc) for reg in cfg.effects[pc].writes)
    ):
        return

    use = Statement("call", call.pc, rhs=(call,), start=stmt.start)
    constructor = any(part.rhs[0].kind == "table" and part.start < part.last for part in parts[1:])
    if saved_method:
        folder._guarded_jit_method(out, use, nested=False, constructor=constructor)
    else:
        folder._guarded_arguments(out, use, constructor=constructor)
    if use.rhs[0] is not call:
        stmt.rhs = (predicate.substitute(call, _single_value(use)),)
        stmt.start = use.start


def _length_arm_reuses_slot(folder: Folder, stmt: Statement, reg: int) -> bool:
    """Find an arm whose first call opens at the retired length register."""
    ssa = folder.ssa
    code = ssa.cfg.code
    jump = code[stmt.pc + 1]
    tail = code[stmt.last]
    for arm in (stmt.body, stmt.other):
        if (
            not arm
            or len(arm[0].rhs) != 1
            or arm[0].start not in (tail.pc + 1, tail.target, jump.target)
        ):
            continue
        first = arm[0]
        call = first.rhs[0]
        if (
            call.kind in ("call", "method")
            and call.pc >= first.start
            and ssa.cfg.owner[call.pc] == ssa.cfg.owner[first.start]
            and code[call.pc].name in ("CALL", "TAILCALL")
            and code[call.pc].a == reg
            and reg in ssa.writes[first.start]
            and reg not in ssa.reads[first.start]
        ):
            return True
    return False


def _tested_length(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin a conditional value whose length is tested in its scratch slot."""
    if (
        stmt.kind != "if"
        or not out
        or not _binding(out[-1])
        or len(stmt.rhs) != 1
        or not 0 <= out[-1].start <= out[-1].last == stmt.start - 1 < stmt.pc < stmt.last
    ):
        return
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    part = out[-1]
    length, test, jump = code[stmt.start], code[stmt.pc], code[stmt.pc + 1]
    reg = length.a
    comparison = test.semantic in COMPARE
    value = part.rhs[0]
    if (
        length.name != "LEN"
        or reg != length.b
        or reg not in ssa.phis.get(length.pc, {})
        or value.kind != "bin"
        or value.text not in ("and", "or")
        or cfg.owner[length.pc] != cfg.owner[test.pc]
        or jump.name != "JMP"
        or (not comparison and test.name != "TEST")
        or (result := ssa.writes[length.pc].get(reg)) is None
        or ssa.reads[test.pc].get(reg) != result
        or ssa.uses.get(result) != [test.pc]
    ):
        return

    jit = folder.jit
    if jit and comparison:
        # The comparison jump records the first free slot, after
        # releasing the synthesized length and its other operand.
        if jit.jit_jump_bases.get(jit.native_pcs[jump.pc]) != reg:
            return
    elif not _length_arm_reuses_slot(folder, stmt, reg):
        # Truth tests can record the slot before releasing the operand.
        # PUC jumps do not encode a scratch boundary at all.
        return

    predicate = stmt.rhs[0]
    refs = [
        node.args[0]
        for node in predicate.walk()
        if node.kind == "un"
        and node.text == "#"
        and (node.args[0].reg, node.args[0].pc) == (reg, length.pc)
    ]
    if len(refs) != 1 or not _before(predicate, refs[0], folder.captured, False):
        return
    ref = refs[0]
    closed = bool(
        folder.observed(ref, ref.pc)
        and folder.visible
        and not any(folder.visible[pc] & (1 << reg) for pc in range(part.start, test.pc + 1))
    )
    if not _private_value(folder, part, ref, length.pc, closed_capture=closed):
        return
    stmt.rhs = (predicate.substitute(ref, _single_value(part)),)
    stmt.start = out.pop().start


def _tested_concat_call(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin a private CAT argument before a LuaJIT truth test."""
    jit = folder.jit
    if jit is None or stmt.kind != "if" or not out or len(stmt.rhs) != 1:
        return
    test = call = stmt.rhs[0]
    while (call.kind == "un" and call.text == "not ") or (
        call.kind == "bin" and call.text in ("and", "or")
    ):
        call = call.args[0]
    if call.kind != "call" or not 0 <= stmt.start <= call.pc < stmt.pc or call.expand:
        return

    ssa = folder.ssa
    code = ssa.cfg.code
    invoke, guard = code[call.pc], code[call.pc + 1]
    if (
        invoke.name != "CALL"
        or invoke.c != 2
        or invoke.b != len(call.args)
        or (guard.name, guard.a) != ("TEST", invoke.a)
        or (result := ssa.writes[call.pc].get(invoke.a)) is None
        or ssa.uses.get(result) != [guard.pc]
    ):
        return
    for index, concat in enumerate(call.args[1:], 1):
        if concat.kind != "concat" or not stmt.start <= concat.pc < call.pc:
            continue
        op = code[concat.pc]
        slot = invoke.a + index + jit.call_gap
        if (
            (op.name, op.a, op.b) == ("CONCAT", slot, slot)
            and (operand := ssa.writes[op.pc].get(slot)) is not None
            and ssa.reads[call.pc].get(slot) == operand
        ):
            break
    else:
        return

    # Treat the always evaluated prefix as a fixed call. The ordinary
    # operand pass can then retry the method lookup after folding the join.
    use = Statement("call", call.pc, rhs=(call,), start=stmt.start)
    _operands(folder, out, use)
    if use.start == stmt.start:
        return
    stmt.rhs = (test.substitute(call, use.rhs[0]),)
    stmt.start = use.start


def _tested_receiver(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin a LuaJIT short circuit used as the receiver of a predicate."""
    if (
        folder.jit is None
        or stmt.kind != "if"
        or stmt.last < stmt.pc + 1
        or not out
        or not _binding(out[-1])
    ):
        return
    test = stmt.rhs[0]
    method = test
    # In a compound predicate only the first term is evaluated on every path.
    while method.kind == "bin" and method.text in ("and", "or"):
        method = method.args[0]
    if method.kind == "un" and method.text == "not ":
        method = method.args[0]
    if (
        method.kind == "bin"
        and method.text in ("==", "~=", "<", "<=", ">", ">=")
        and method.args[1].kind == "literal"
    ):
        method = method.args[0]
    if method.kind == "field" and stmt.pc == stmt.start + 1:
        part = out[-1]
        base = method.args[0]
        ssa = folder.ssa
        operand = ssa.cfg.code[stmt.start]
        # TGETS can overwrite the private joined receiver when the
        # conditional was part of the tested expression.
        if (
            base.kind == "reg"
            and base.pc == stmt.start
            and part.rhs[0].kind == "bin"
            and part.rhs[0].text in ("and", "or")
            and base.reg in ssa.phis.get(stmt.start, {})
            and operand.name == "GETTABLE"
            and operand.a == operand.b == base.reg
            and operand.c >= operand.rk_base
            and (value0 := ssa.writes[stmt.start].get(base.reg)) is not None
            and ssa.uses.get(value0) == [stmt.pc]
            and _private_value(folder, part, base, stmt.start)
        ):
            stmt.rhs = (test.substitute(base, _single_value(part)),)
            stmt.start = out.pop().start
        return
    if method.kind != "method" or method.pc + 1 != stmt.pc:
        return
    part = out[-1]
    value = part.rhs[0]
    ref = method.args[0]
    if (
        value.kind != "bin"
        or value.text not in ("and", "or")
        or ref.pc != stmt.start + 1
        or ref.reg not in folder.ssa.phis.get(stmt.start, {})
    ):
        return
    code = folder.ssa.cfg.code
    call, guard = code[method.pc], code[stmt.pc]
    # An explicit receiver local sits below the method frame. The temporary
    # here is reused by the lookup, the call and the truth test in that frame.
    if (
        code[ref.pc].a != ref.reg
        or call.name != "CALL"
        or call.a != ref.reg
        or call.c != 2
        or guard.name != "TEST"
        or guard.a != ref.reg
        or not _private_value(folder, part, ref, stmt.start, receiver=True)
    ):
        return
    stmt.rhs = (test.substitute(ref, _single_value(part)),)
    stmt.start = out.pop().start


def _method_call(folder: Folder, out: list[Statement], stmt: Statement) -> bool:
    """Retry the receiver lookup after folding a branch inside its arguments."""
    prev = out[-1]
    if prev.last + 1 != stmt.start or stmt.start in folder.targets:
        return False
    if folder.jit:
        count = folder._saved_method(out, len(out), stmt)
        if not count:
            return False
    else:
        if (
            prev.kind != "assign"
            or len(prev.lhs) != 2
            or len(prev.rhs) != 2
            or folder.ssa.cfg.code[prev.pc].name != "SELF"
        ):
            return False
        # The lifter reversed the pair for the parallel assignment.
        lookup = replace(prev, lhs=prev.lhs[::-1], rhs=prev.rhs[::-1])
        if not folder._method(lookup, stmt):
            return False
        count = 1
    stmt.start = out[-count].start
    del out[-count:]
    if (
        out
        and _binding(out[-1])
        and out[-1].last + 1 == stmt.start
        and stmt.start not in folder.targets
        and folder._fold(out[-1], stmt)
    ):
        stmt.start = out.pop().start
    return True


def _jit_literal_return_method(folder: Folder, out: list[Statement], stmt: Statement) -> bool:
    """Recover a string receiver built in the open return's final call slot."""
    if folder.jit is None or stmt.kind != "return" or len(stmt.rhs) < 2 or len(out) < 3:
        return False
    tail = stmt.rhs[-1]
    if tail.kind != "call" or not tail.expand or tail.pc != stmt.pc - 1:
        return False
    code = folder.ssa.cfg.code
    ret, call = code[stmt.pc], code[tail.pc]
    if (
        ret.name != "RETURN"
        or ret.b != 0
        or call.name != "CALL"
        or call.c != 0
        or call.b != len(tail.args)
        or call.a != ret.a + len(stmt.rhs) - 1
    ):
        return False
    receiver, saved, lookup = out[-3:]
    if (
        not all(_binding(part) for part in (receiver, saved, lookup))
        or receiver.last + 1 != saved.start
        or receiver.rhs[0].kind != "literal"
        or not receiver.rhs[0].text.startswith('"')
        or code[receiver.pc].name != "LOADK"
        or receiver.lhs[0].reg != call.a
        or (code[lookup.pc].a, code[lookup.pc].b) != (call.a, call.a)
    ):
        return False
    return _method_call(folder, out, stmt)


def _enclosing_call_window(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin earlier call operands exposed by a recovered method."""
    code = folder.ssa.cfg.code
    gap = folder.jit.call_gap if folder.jit is not None else 0
    while out and out[-1].last + 1 == stmt.start and stmt.start not in folder.targets:
        part = out[-1]
        if not _binding(part):
            if _method_call(folder, out, stmt):
                continue
            break
        reg = part.lhs[0].reg
        # A separate source binding would need a MOVE into this call frame.
        # Rejoin only a definition already feeding the frame's native operand.
        ref = next(
            (
                arg
                for expr in stmt.rhs
                for call in expr.walk()
                if call.kind == "call"
                and call.pc >= 0
                and code[call.pc].name in ("CALL", "TAILCALL")
                and (base := code[call.pc].a) <= reg
                and 0 <= (offset := reg - base - (gap if reg > base else 0)) < len(call.args)
                and (arg := call.args[offset]).kind == "reg"
                and (arg.reg, arg.pc) == (reg, call.pc)
            ),
            None,
        )
        if (
            ref is None
            or not _private_value(folder, part, ref, stmt.start)
            or not folder._fold(part, stmt)
        ):
            break
        stmt.start = out.pop().start


def _delayed_list(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Restore a delayed allocation once every intervening value has joined."""
    returned = stmt.kind == "return" and len(stmt.rhs) == 1
    if not (returned or _binding(stmt)) or stmt.rhs[0].kind != "table":
        return
    table = stmt.rhs[0]
    start = table.pc
    cfg = folder.ssa.cfg
    if start < 0 or cfg.code[start].name != "NEWTABLE":
        return
    # The simplifier may already have put the delayed table in its return.
    # The first instruction of that statement still identifies the list fill.
    fill = cfg.code[stmt.start if returned else stmt.pc]
    reg = cfg.code[start].a if returned else stmt.lhs[0].reg
    if returned:
        ret = cfg.code[stmt.pc]
        if (
            ret.version != "5.1"
            or (ret.name, ret.a, ret.b) != ("RETURN", reg, 2)
            or stmt.pc != fill.pc + 1
            or (fill.a, fill.b, fill.c) != (reg, len(table.args), 1)
        ):
            return
    # Every modern NEWTABLE owns a following EXTRAARG, even when zero.
    first_value = start + (2 if cfg.code[start].modern else 1)
    if (
        folder.delayed_tables.get(start) != tuple(range(start, first_value))
        or fill.name != "SETLIST"
        or stmt.start <= first_value
        or not table.args
        or any(e.kind == "pair" for e in table.args)
    ):
        return
    owner = folder.ssa.writes[start].get(reg)
    if (
        owner is None
        or folder.ssa.reads[fill.pc].get(reg) != owner
        or any(pc < fill.pc for pc in folder.ssa.uses[owner])
        or (returned and folder.ssa.uses[owner] != [fill.pc, stmt.pc])
        or not folder._private_fill(start, fill.pc, reg)
    ):
        return
    first = len(out)
    while first and out[first - 1].start > start:
        first -= 1
    pending = out[first:]
    if not pending or len(pending) > len(table.args):
        return
    if returned and len(pending) != len(table.args):
        return
    joins = 0
    cursor = first_value
    values = []
    for i, part in enumerate(pending):
        ref = table.args[i]
        after = part.last + 1
        if (
            not _binding(part)
            or part.start != cursor
            or (returned and (ref.reg, ref.pc) != (reg + i + 1, fill.pc))
            or not _private_value(folder, part, ref, after)
        ):
            return
        values.append(_single_value(part))
        cursor = after
        if returned and ref.reg in folder.ssa.phis.get(after, {}):
            joins += 1
    # Retry returned lists only when adjacent choices split the original fill.
    if cursor != stmt.start or (returned and joins < 2):
        return
    values.extend(table.args[len(pending) :])
    if any(node.reg == reg for item in values for node in item.walk()):
        return
    folder.consumed.add((fill.pc, reg))
    del folder.delayed_tables[start]
    stmt.start = start
    if not returned:
        stmt.pc = start
    stmt.rhs = (replace(table, args=tuple(values)),)
    del out[first:]


def _delayed_open_list(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Recover an open constructor after expression recovery has joined its arguments."""
    if not _binding(stmt) or folder.jit or stmt.rhs[0].kind != "table":
        return
    table = stmt.rhs[0]
    start = table.pc
    if start < 0 or len(table.args) != 1 or folder.delayed_tables.get(start) != (start,):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    alloc, fill = code[start], code[stmt.pc]
    reg = stmt.lhs[0].reg
    tail = table.args[0]
    if (
        alloc.version != "5.1"
        or (alloc.name, alloc.a, alloc.b, alloc.c) != ("NEWTABLE", reg, 0, 0)
        or (fill.name, fill.a, fill.b, fill.c) != ("SETLIST", reg, 0, 1)
        or tail.kind != "call"
        or not tail.expand
        or tail.pc + 1 != fill.pc
        or (code[tail.pc].name, code[tail.pc].a, code[tail.pc].c) != ("CALL", reg + 1, 0)
        or not start < stmt.start <= tail.pc
        or not folder._private_fill(start, fill.pc, reg)
    ):
        return
    owner = ssa.writes[start].get(reg)
    if (
        owner is None
        or ssa.reads[fill.pc].get(reg) != owner
        or any(pc < fill.pc for pc in ssa.uses[owner])
    ):
        return

    first = len(out)
    while first and out[first - 1].start > start:
        first -= 1
    pending = out[first:]
    call = replace(stmt, kind="call", lhs=(), rhs=(tail,), pc=tail.pc, last=tail.pc)
    _operands(folder, pending, call, minimum=reg + 1)
    if pending or call.start != start + 1:
        return
    folder.consumed.add((fill.pc, reg))
    del folder.delayed_tables[start]
    stmt.start = stmt.pc = start
    stmt.rhs = (replace(table, args=(replace(call.rhs[0], span=(call.start, fill.pc)),)),)
    del out[first:]


def _open_list_upvalue(folder: Folder, init: Statement, store: Statement, ref: Expr) -> Expr | None:
    """Use Lua 5.1's capture order and register reuse to recognize a direct store."""
    if (
        folder.jit
        or init.rhs[0].kind != "table"
        or len(init.rhs[0].args) != 1
        or not init.rhs[0].args[0].expand
        or init.pc != init.rhs[0].pc
        or not _private_value(folder, init, ref, store.pc)
    ):
        return None
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[store.pc]
    fill = code[init.last]
    if (
        op.version != "5.1"
        or op.name != "SETUPVAL"
        or (fill.name, fill.a, fill.b, fill.c) != ("SETLIST", ref.reg, 0, 1)
    ):
        return None
    earlier = {uv for effect in ssa.cfg.effects[: init.start] for uv in effect.upvalues}
    if op.b not in earlier and any(
        uv < op.b and uv not in earlier
        for effect in ssa.cfg.effects[init.start : store.pc]
        for uv in effect.upvalues
    ):
        # A local constructor can introduce a capture before the parser
        # resolves the destination of a later assignment.
        return None
    if not folder._direct_name_write(init, store, ref):
        return None
    return folder.inline_temporary(init, store, ref)


def _allocation(folder: Folder, out: list[Statement], base: Expr, pc: int) -> int | None:
    """Locate a fresh table separated from this store only by private values."""
    if base.kind != "reg" or base.reg < 0 or folder.observed(base, pc):
        return None
    owner = folder.ssa.reads[pc].get(base.reg)
    if owner is None or not owner[1] or folder.local_starts.get(owner, pc + 1) <= pc:
        return None
    start = folder.ssa.lifetimes[owner][0]
    if start >= pc or folder.ssa.cfg.code[start].name != "NEWTABLE":
        return None
    at = len(out) - 1
    while at >= 0 and out[at].pc > start:
        if not _binding(out[at]):
            return None
        at -= 1
    if at < 0 or not _binding(out[at]):
        return None
    init = out[at]
    if (
        init.pc != start
        or init.rhs[0].kind != "table"
        or (init.lhs[0].reg, init.lhs[0].text) != (base.reg, base.text)
        or folder.ssa.writes[start].get(base.reg) != owner
        or not folder._private_prefix(init, owner, pc)
        or not folder._private_fill(start, pc, base.reg)
    ):
        return None
    return at


def _index_store_slot_reused(folder: Folder, reg: int, pc: int) -> bool:
    """Check for a fresh call frame or an in-place upvalue update after the write."""
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    if pc >= len(code) or pc in folder.targets:
        return False
    if pc + 3 < len(code):
        load, update, put = code[pc : pc + 3]
        if (
            (load.name, load.a) == ("GETUPVAL", reg)
            and (update.name, update.a, update.b) == ("LEN", reg, reg)
            and put.semantic in COMPARE
            and code[pc + 3].name == "JMP"
            and cfg.owner[pc] == cfg.owner[put.pc]
            and (tab := ssa.writes[pc].get(reg)) is not None
            and (length := ssa.writes[update.pc].get(reg)) is not None
            and ssa.uses.get(tab) == [update.pc]
            and ssa.uses.get(length) == [put.pc]
        ):
            # The guard both loads a table and computes its length in
            # the old receiver slot, with no surviving local or key.
            return True
        if (
            (load.name, load.a) == ("GETUPVAL", reg)
            and update.semantic in BINARY
            and update.a == update.b == reg
            and update.c >= update.rk_base
            and (put.name, put.a, put.b) == ("SETUPVAL", reg, load.b)
            and cfg.owner[pc] == cfg.owner[put.pc]
            and (old := ssa.writes[pc].get(reg)) is not None
            and (new := ssa.writes[update.pc].get(reg)) is not None
            and ssa.uses.get(old) == [update.pc]
            and ssa.uses.get(new) == [put.pc]
        ):
            pc += 3
            if code[pc].name == "RETURN":
                return code[pc].b != 0 and all(r < reg for r in ssa.reads[pc])
            if pc in folder.targets:
                return False
            if (
                pc + 2 < len(code)
                and code[pc].name in ("LOADBOOL", "LOADK")
                and code[pc].a == reg
                and (code[pc + 1].name, code[pc + 1].a) == ("SETUPVAL", reg)
                and code[pc + 2].name == "RETURN"
                and code[pc + 2].b == 1
                and cfg.owner[put.pc] == cfg.owner[pc + 1]
                and (slot := ssa.writes[pc].get(reg)) is not None
                and ssa.uses.get(slot) == [pc + 1]
            ):
                return True

    return folder.starts_call(pc, reg)


def _lazy_upvalue_index_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Rejoin a Lua 5.1 write whose saved upvalue receiver precedes a lazy key."""
    if (
        not folder.paired_tests
        or folder.jit
        or len(out) < 2
        or store.kind != "assign"
        or store.local
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or not store.start == store.pc == store.last
        or store.lhs[0].kind != "index"
        or not all(_binding(part) for part in out[-2:])
    ):
        return

    receiver, choice = out[-2:]
    left, value = store.lhs[0], store.rhs[0]
    table, key = left.args
    ssa = folder.ssa
    code = ssa.cfg.code
    put = code[store.pc]
    if (
        put.name != "SETTABLE"
        or not all(
            ref.kind == "reg" and ref.pc == put.pc and "[" not in ref.text
            for ref in (table, key, value)
        )
        or (put.a, put.b, put.c) != (table.reg, key.reg, value.reg)
        or not 0 <= value.reg < table.reg < key.reg < put.rk_base
        or key.reg != table.reg + 1
        or not 0 <= receiver.start == receiver.pc == receiver.last
        or code[receiver.pc].name != "GETUPVAL"
        or receiver.rhs[0].kind != "name"
        or "[" in receiver.rhs[0].text
        or choice.rhs[0].kind != "bin"
        or choice.rhs[0].text not in ("and", "or")
        or any(node.kind == "reg" and node.reg >= table.reg for node in choice.rhs[0].walk())
        or key.reg not in ssa.phis.get(put.pc, {})
        or not _private_value(folder, choice, key, put.pc)
        or not _private_value(folder, receiver, table, choice.start)
        or ssa.uses[ssa.reads[put.pc][table.reg]] != [put.pc]
        or (folder.visible and folder.visible[put.pc] & ((1 << table.reg) | (1 << key.reg)))
        or not _index_store_slot_reused(folder, table.reg, put.pc + 1)
    ):
        return

    # Lua 5.1 loads the upvalue before it evaluates either key arm. The
    # lower RHS register is still read by SETTABLE after the key completes.
    store.lhs = (replace(left, args=(_single_value(receiver), _single_value(choice))),)
    store.start = receiver.start
    folder.consumed.update(((put.pc, put.a), (put.pc, put.b)))
    del out[-2:]


def _upvalue_key_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Recover an indexed write whose key runs before the captured-table read."""
    if (
        len(out) < 2
        or store.kind != "assign"
        or len(store.lhs) != 1
        or store.lhs[0].kind != "index"
        or len(store.rhs) != 1
    ):
        return
    lookup, receiver = out[-2:]
    left = store.lhs[0]
    table, key = left.args
    cfg = folder.ssa.cfg
    code = cfg.code
    op = code[store.pc]
    if (
        not op.modern
        or op.name != "SETTABLE"
        or (table.reg, key.reg) != (op.a, op.b)
        or op.b != op.a + 1
        or not _binding(lookup)
        or not _binding(receiver)
        or receiver.start != receiver.last
        or code[receiver.pc].name != "GETUPVAL"
        or receiver.rhs[0].kind != "name"
        or "[" in receiver.rhs[0].text
        or not _private_value(folder, lookup, key, receiver.start)
        or not _private_value(folder, receiver, table, store.start)
    ):
        return
    producer = code[lookup.pc]
    key_value = lookup.rhs[0]
    if any(operand.reg >= op.a for operand in key_value.walk()):
        return
    if producer.name in ("GETFIELD", "GETI", "GETTABLE"):
        if lookup.start != lookup.last or key_value.kind not in ("field", "index"):
            return
    elif producer.name == "GETUPVAL":
        if (
            lookup.start != lookup.last
            or key_value.kind != "name"
            or "[" in key_value.text
            or not op.k
            or not store.start == store.pc == store.last
            or cfg.owner[lookup.pc] != cfg.owner[store.pc]
            or not (
                folder.starts_call(op.pc + 1, op.a)
                or folder.released_table_store_slot(op, op.a)
                or (op.pc + 1 == len(code) - 1 and folder.final_slots == op.a)
            )
        ):
            return
    else:
        value = store.rhs[0]
        # A binary key owns its metamethod fallback word. The RHS must
        # already be a lower slot or an encoded constant at SETTABLE.
        if (
            not (
                (producer.name in UNARY and key_value.kind == "un" and lookup.last == lookup.pc)
                or (
                    producer.semantic in BINARY
                    and key_value.kind == "bin"
                    and lookup.last == lookup.pc + 1
                    and code[lookup.last].name in MM
                )
            )
            or producer.a != op.b
            or cfg.owner[lookup.start] != cfg.owner[store.pc]
            or not store.start == store.pc == store.last
            or (
                not op.k
                and (value.kind != "reg" or (value.reg, value.pc) != (op.c, op.pc) or op.c >= op.a)
            )
        ):
            return
    # The compiler relocates the finished key above the late receiver.
    # Combining both expressions preserves that register and evaluation order.
    store.lhs = (replace(left, args=(receiver.rhs[0], _single_value(lookup))),)
    store.start = lookup.start
    folder.consumed.update(((store.pc, table.reg), (store.pc, key.reg)))
    del out[-2:]


def _upvalue_store_guard(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Release a tested scratch slot reused by a recovered upvalue store."""
    if (
        not out
        or stmt.kind != "if"
        or len(stmt.rhs) != 1
        or not 0 <= stmt.start <= stmt.pc
        or stmt.last != stmt.pc + 1
        or not stmt.body
        or stmt.body[0].start != stmt.last + 1
    ):
        return
    guard, body = out[-1], stmt.body[0]
    test = stmt.rhs[0]
    ref = test.args[0] if test.kind == "un" and test.text == "not " else test
    code = folder.ssa.cfg.code
    op = code[stmt.pc]
    if op.name in ("EQK", "EQI") and ref.kind == "bin" and ref.text in ("==", "~="):
        # An immediate or constant comparison consumes just one register.
        # The literal may have been parsed before the table lookup.
        left, right = ref.args
        if right.kind == "literal":
            ref = left
        elif left.kind == "literal":
            ref = right
    elif op.name == "EQ" and op.modern and ref.kind == "bin" and ref.text in ("==", "~="):
        left, right = ref.args
        load = code[stmt.start]
        ssa = folder.ssa
        if (
            stmt.start + 1 != stmt.pc
            or right.kind != "name"
            or (load.name, load.a) != ("GETUPVAL", op.b)
            or op.b != op.a + 1
            or not ssa.cfg.owner[guard.pc] == ssa.cfg.owner[load.pc] == ssa.cfg.owner[op.pc]
            or (operand := ssa.writes[load.pc].get(op.b)) is None
            or ssa.reads[op.pc].get(op.b) != operand
            or ssa.uses.get(operand) != [op.pc]
        ):
            return
        ref = left
    elif op.name != "TEST":
        return
    if op.name != "EQ" and stmt.start != stmt.pc:
        return
    if (
        ref.kind != "reg"
        or ref.pc != stmt.pc
        or op.a != ref.reg
        or body.pc < body.start + 2
        or not code[body.pc].modern
        or code[body.pc].name != "SETTABLE"
        or code[body.pc].a != ref.reg
        or (body.pc, ref.reg) not in folder.consumed
        or (body.pc, code[body.pc].b) not in folder.consumed
        or code[body.start + 1].name != "GETUPVAL"
        or code[body.start + 1].a != ref.reg
        or not _binding(guard)
        or (
            guard.start != guard.last
            and not (
                guard.last == guard.pc == guard.start + 2
                and code[guard.start].name in ("GETFIELD", "GETI", "GETTABLE", "GETUPVAL")
                and code[guard.start].a == ref.reg + 1
                and code[guard.start + 1].name == "GETUPVAL"
                and code[guard.start + 1].a == ref.reg
                and code[guard.pc].name == "GETTABLE"
                and code[guard.pc].a == code[guard.pc].b == ref.reg
                and code[guard.pc].c == ref.reg + 1
                and guard.rhs[0].kind == "index"
                and guard.rhs[0].args[0].kind == "name"
                and (
                    guard.rhs[0].args[1].kind == "name"
                    if code[guard.start].name == "GETUPVAL"
                    else guard.rhs[0].args[1].kind in ("field", "index")
                )
            )
        )
        or guard.last + 1 != stmt.start
        or guard.lhs[0].text in folder.local_names
        or guard.rhs[0].kind not in ("field", "index")
        or code[guard.pc].name not in ("GETFIELD", "GETI", "GETTABLE")
        or (guard.pc, ref.pc) in folder.guidance.retain
        or not folder._single_use(guard, ref.reg, ref)
    ):
        return
    # The first statement in the arm reclaims the condition's register
    # without reading it. A persistent guard local would shift that window.
    if op.name == "EQK":
        test = folder._ordered_test(guard, stmt, ref)
    stmt.rhs = (test.substitute(ref, _single_value(guard)),)
    stmt.start = out.pop().start


def _late_field_guard(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Retry a lazy field write after its key or value has been recovered."""
    if folder.jit:
        # The operand pass can finish the call inside the RHS after the
        # initial attempt to join it with its saved address.
        if saved := folder._saved_conditional_store(out, store):
            del out[-saved:]
        elif (
            out
            and _binding(out[-1])
            and store.kind == "assign"
            and len(store.lhs) == 1
            and store.lhs[0].kind in ("field", "index")
            and folder._field_order(out[-1], store) == "key"
            and folder._conditional_store(out[-1], store)
        ):
            # The key still precedes the RHS when the receiver is a local.
            out.pop()
        return
    if (
        not out
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "field"
    ):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[store.pc]
    ref = store.rhs[0]
    if (
        op.name != "SETFIELD"
        or op.k
        or store.start != store.pc
        or ref.kind != "reg"
        or ref.pc != op.pc
        or not op.a < op.c == ref.reg
        or (phi := ssa.phis.get(store.pc, {}).get(ref.reg)) is None
    ):
        return
    part = out[-1]
    count = 1
    if part.kind == "if":
        guard = part
        if (
            len(out) < 2
            or len(guard.body) != 1
            or guard.other
            or not _binding(first := out[-2])
            or not _binding(last := guard.body[0])
            or first.last + 1 != guard.start
            or guard.pc != guard.start
            or guard.last != guard.pc + 1
            or last.start != guard.last + 1
            or last.last + 1 != store.pc
            or first.rhs[0].kind != "index"
            or last.rhs[0].kind != "index"
            or len(guard.rhs) != 1
            or guard.rhs[0].kind != "un"
            or guard.rhs[0].text != "not "
            or any(
                q.kind != "reg" or q.reg != ref.reg or q.text != ref.text
                for q in (first.lhs[0], last.lhs[0], guard.rhs[0].args[0])
            )
            or code[guard.pc].name != "TEST"
            or code[guard.pc].a != ref.reg
            or not code[guard.pc].k
            or code[guard.last].name != "JMP"
            or code[guard.last].target != store.pc
            or ssa.writes[first.pc].get(ref.reg) != ssa.reads[guard.pc].get(ref.reg)
            or phi.incoming
            != {
                ssa.cfg.owner[guard.last]: ssa.writes[first.pc].get(ref.reg),
                ssa.cfg.owner[last.pc]: ssa.writes[last.pc].get(ref.reg),
            }
        ):
            return
        part = replace(
            last,
            start=first.start,
            rhs=(Expr("bin", "or", (_single_value(first), _single_value(last))),),
        )
        count = 2
    if not _binding(part) or folder._field_order(part, store) != "key":
        return
    if folder._conditional_store(part, store):
        del out[-count:]


def _indexed_record_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Rejoin a private Lua 5.1 record and the address saved before its fields."""
    if (
        folder.jit
        or not folder.paired_tests
        or not out
        or store.kind != "assign"
        or store.local
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "index"
        or store.pc < 1
        or store.last != store.pc
    ):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[store.pc]
    base, key = store.lhs[0].args
    if (
        op.name != "SETTABLE"
        or not op.a < op.b == op.c - 1
        or op.c >= op.rk_base
        or base.kind != "reg"
        or "[" in base.text
        or base.reg != op.a
        or base.pc != op.pc
        or (owner := ssa.reads[op.pc].get(op.c)) is None
        or not owner[1]
        or not 0 < (alloc := ssa.lifetimes[owner][0]) < op.pc
        or code[alloc].name != "NEWTABLE"
        or code[alloc].a != op.c
        or ssa.writes[alloc].get(op.c) != owner
    ):
        return
    value = store.rhs[0]
    if value.kind == "reg":
        if len(out) < 2 or not all(_binding(t) for t in out[-2:]):
            return
        index, record = out[-2:]
        if (
            store.pc != store.start
            or value.pc != op.pc
            or value.reg != op.c
            or key.pc != op.pc
            or key.reg != op.b
            or record.start != alloc
            or record.pc != alloc
            or record.rhs[0].kind != "table"
            or not _private_value(folder, record, value, store.start)
            or not _private_value(folder, index, key, alloc)
        ):
            return
        start = index.start
        key, value = _single_value(index), _single_value(record)
        # An append to a local builds its index above all live locals
        # and evaluates the record's fields before the indexed write.
        if (
            0 <= start == alloc - 2
            and (code[start].name, code[start].a, code[start].b) == ("LEN", op.b, op.a)
            and (code[start + 1].semantic, code[start + 1].a, code[start + 1].b)
            == ("ADD", op.b, op.b)
            and code[start + 1].c >= op.rk_base
            and key.kind == "bin"
            and key.text == "+"
            and key.args[0].kind == "un"
            and key.args[0].args[0].text == base.text
            and all(e.reg < op.b for expr in (key, value) for e in expr.walk())
            and op.pc + 1 < len(code)
            and op.pc + 1 not in folder.targets
            and (
                (op.b in ssa.writes[op.pc + 1] and op.b not in ssa.reads[op.pc + 1])
                or (
                    code[op.pc + 1].name == "RETURN"
                    and code[op.pc + 1].b != 0
                    and all(reg < op.b for reg in ssa.reads[op.pc + 1])
                )
            )
        ):
            store.start = start
            store.lhs = (replace(store.lhs[0], args=(base, key)),)
            store.rhs = (value,)
            folder.consumed.update(((op.pc, op.b), (op.pc, op.c)))
            del out[-2:]
            return
        if len(out) < 3:
            return
        address = out[-3]
        count = 3
    elif value.kind == "table" and value.pc == alloc:
        address = out[-1]
        start = store.start
        count = 1
    else:
        return
    if (
        op.b != op.a + 1
        or not _index_store_slot_reused(folder, op.a, op.pc + 1)
        or not _binding(address)
        or not 0 <= address.start == address.pc == address.last
        or code[address.pc].name != "GETUPVAL"
        or address.rhs[0].kind != "name"
        or key.kind not in ("bin", "concat", "call", "method", "name")
        or not _private_value(folder, address, base, start)
        or any(u.reg >= op.a for expr in (key, value) for u in expr.walk())
    ):
        return
    store.start = address.start
    store.lhs = (replace(store.lhs[0], args=(_single_value(address), key)),)
    store.rhs = (value,)
    folder.consumed.update(((op.pc, op.a), (op.pc, op.b), (op.pc, op.c)))
    del out[-count:]


def _indexed_assignment(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Recover t[key()] = value or fallback without merging repeated reads."""
    if (
        len(out) < 2
        or store.kind != "assign"
        or len(store.lhs) != 1
        or store.lhs[0].kind != "index"
        or len(store.rhs) != 1
        or store.rhs[0].kind != "reg"
    ):
        return
    lookup, result = out[-2:]
    base, key = store.lhs[0].args
    value = store.rhs[0]
    code = folder.ssa.cfg.code
    op = code[store.pc]
    if (
        op.name != "SETTABLE"
        or base.kind != "reg"
        or base.reg < 0
        or base.text in folder.captured
        or "[" in base.text
        or key.kind != "reg"
        or not base.reg < key.reg == value.reg - 1
        or not _binding(lookup)
        or not _binding(result)
        or not (
            lookup.rhs[0].kind in ("field", "index", "name", "concat", "call", "method")
            or (
                lookup.rhs[0].kind == "bin"
                and code[lookup.pc].semantic in BINARY
                and (op.a, op.b, op.c) == (base.reg, key.reg, value.reg)
            )
        )
        or result.rhs[0].kind != "bin"
        or value.reg not in folder.ssa.phis.get(store.start, {})
        or not _private_value(folder, lookup, key, result.start)
        or not _private_value(folder, result, value, store.start)
    ):
        return
    # An immediately reused address slot distinguishes a scratch key
    # from an explicit local. Both expressions must still be evaluated
    # once, from left to right, even if they contain identical lookups.
    after = store.pc + 1
    if (
        after >= len(code)
        or after in folder.targets
        or key.reg not in folder.ssa.writes[after]
        or key.reg in folder.ssa.reads[after]
        or any(base.reg in folder.ssa.writes[i] for i in range(lookup.start, store.pc))
    ):
        return
    store.lhs = (replace(store.lhs[0], args=(base, _single_value(lookup))),)
    store.start, store.rhs = lookup.start, (_single_value(result),)
    del out[-2:]


def _saved_index_receiver(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Rejoin a saved field address after a guarded argument becomes a method call."""
    if (
        not folder.register_windows
        or not out
        or store.kind != "assign"
        or len(store.lhs) != 1
        or store.lhs[0].kind not in ("field", "index")
        or len(store.rhs) != 1
        or store.rhs[0].kind not in ("call", "method")
        or not _binding(out[-1])
    ):
        return
    left = store.lhs[0]
    base = left.args[0]
    address = out[-1]
    method = store.rhs[0]
    ssa = folder.ssa
    code = ssa.cfg.code
    after = store.pc + 1
    op = code[store.pc]
    if left.kind == "index":
        key = left.args[1]
        if (
            not folder.jit
            or key.kind != "reg"
            or not 0 <= key.reg < base.reg
            or key.text in folder.captured
            or "[" in key.text
            or key.pc != store.pc
            or op.name != "SETTABLE"
            or op.b != key.reg
        ):
            return
    elif (
        not ((op.name == "SETTABLE" and op.b >= op.rk_base) or (op.name == "SETFIELD" and not op.k))
        or folder._field_order(replace(store, last=store.pc - 1), store) != "key"
    ):
        return
    if (
        address.rhs[0].kind not in ("field", "index")
        or not 0 <= address.start == address.pc == address.last
        or code[address.pc].semantic != "GETTABLE"
        or code[address.pc].a != base.reg
        or base.pc != store.pc
        or not address.last < store.start <= method.pc == store.pc - 1
        or (call := code[method.pc]).name != "CALL"
        or call.a != base.reg + 1
        or call.c != 2
        or (op.a, op.c) != (base.reg, call.a)
        or after >= len(code)
        or after in folder.targets
        or code[after].name not in ("GETGLOBAL", "GETTABUP")
        or code[after].a != base.reg
        or not _private_value(folder, address, base, store.start)
        or (version := ssa.reads[store.pc].get(call.a)) is None
        or ssa.uses.get(version) != [store.pc]
    ):
        return
    store.lhs = (replace(left, args=(_single_value(address), *left.args[1:])),)
    store.start = out.pop().start


def _method_field_store(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Recover a short-circuit method receiver in a field's RHS window."""
    if (
        not out
        or store.kind != "assign"
        or len(store.lhs) != 1
        or store.lhs[0].kind != "field"
        or len(store.rhs) != 1
        or store.rhs[0].kind != "method"
        or not _binding(out[-1])
    ):
        return
    ssa = folder.ssa
    code = ssa.cfg.code
    op = code[store.pc]
    method = store.rhs[0]
    receiver = method.args[0]
    slot = op.c
    part = out[-1]
    if (
        op.version != "5.1"
        or op.name != "SETTABLE"
        or not op.a < slot < op.rk_base <= op.b
        or not 0 <= store.start <= receiver.pc < method.pc == store.pc - 1
        or (lookup := code[receiver.pc]).a != slot
        or lookup.b != slot
        or (
            not (receiver.pc == store.start + 1 and folder.method_base(store.start) == slot)
            if folder.jit
            else not (receiver.pc == store.start and lookup.name == "SELF")
        )
        or (call := code[method.pc]).name != "CALL"
        or call.a != slot
        or call.c != 2
        or (result := ssa.writes[call.pc].get(slot)) is None
        or ssa.reads[store.pc].get(slot) != result
        or ssa.uses.get(result) != [store.pc]
        or receiver.reg != slot
        or part.rhs[0].kind != "bin"
        or part.rhs[0].text not in ("and", "or")
        or slot not in ssa.phis.get(store.start, {})
        or not _private_value(folder, part, receiver, store.start, receiver=folder.jit is not None)
        or folder._field_order(replace(store, start=part.start, last=call.pc), store) == "value"
    ):
        return
    # The method setup overwrites the joined receiver in the slot that
    # supplies the field result. A named receiver would be below it.
    store.rhs = (replace(method, args=(_single_value(part), *method.args[1:])),)
    store.start = out.pop().start
    if folder.jit or not out:
        return
    address = out[-1]
    left = store.lhs[0]
    base = left.args[0]
    after = store.pc + 1
    if (
        not _binding(address)
        or address.rhs[0].kind != "name"
        or not 0 <= address.start == address.pc == address.last
        or code[address.pc].name != "GETGLOBAL"
        or base.reg != op.a
        or slot != base.reg + 1
        or after >= len(code)
        or after in folder.targets
        or code[after].name != "GETGLOBAL"
        or code[after].a != base.reg
        or (address_value := ssa.reads[store.pc].get(base.reg)) is None
        or ssa.uses.get(address_value) != [store.pc]
        or not _private_value(folder, address, base, store.start)
    ):
        return
    # The next global load reuses the address slot. Lua 5.1 evaluates
    # the field's global address before its RHS and holds it across calls.
    store.lhs = (replace(left, args=(_single_value(address),)),)
    store.start = out.pop().start


def _field_expression(folder: Folder, out: list[Statement], store: Statement) -> bool:
    """Rejoin a computed key or a call in a private constructor field."""
    if (
        store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or folder.ssa.cfg.code[store.pc].name not in ("SETTABLE", "SETFIELD")
    ):
        return False
    left = store.lhs[0]
    op = folder.ssa.cfg.code[store.pc]
    key = left.kind == "index" and left.args[1].kind == "concat"
    named = left.kind == "field" or (
        folder.jit is not None
        and left.kind == "index"
        and op.b >= op.rk_base
        and isinstance(folder.jit.constants[op.b - op.rk_base], bytes)
        and store.rhs[0].kind in ("call", "method")
    )
    if key:
        if store.rhs[0].kind not in ("literal", "reg"):
            return False
    elif not named:
        return False
    elif store.rhs[0].kind not in ("call", "concat", "method"):
        if store.pc < 1:
            return False
        producer = folder.ssa.cfg.code[store.pc - 1]
        if (
            folder.jit
            or op.version != "5.1"
            or store.rhs[0].kind not in ("bin", "un")
            or producer.a != op.c
            or (producer.semantic not in BINARY and producer.name not in UNARY)
        ):
            return False
    base = left.args[0]
    if base.kind != "reg" or base.reg < 0 or folder.observed(base, store.pc):
        return False
    if key:
        # The key expression can be recovered even on an existing
        # table. Its write must still happen after all earlier stores.
        if not op.a < op.b < op.rk_base:
            return False
        part = replace(store, lhs=(base,), rhs=(left.args[1],))
        _operands(folder, out, part, minimum=op.b)
        if part.start == store.start:
            return False
        store.lhs = (replace(left, args=(base, part.rhs[0])),)
        store.start = part.start
        if not out:
            return False
    at = _allocation(folder, out, base, store.pc)
    if at is None:
        if (
            left.kind == "field"
            and store.rhs[0].kind == "concat"
            and store.pc > 0
            and base.reg == op.a < op.c
            and (not op.k if op.modern else op.c < op.rk_base)
        ):
            # The compiler concatenated in place in the RHS scratch range.
            # Keep the receiver bound before any conditional computations.
            code = folder.ssa.cfg.code
            producer = code[store.pc - 1]
            if (
                producer.name != "CONCAT"
                or producer.a != op.c
                or (not op.modern and producer.b != op.c)
                or op.c not in folder.ssa.writes[producer.pc]
                or folder.ssa.reads[store.pc].get(op.c) != folder.ssa.writes[producer.pc][op.c]
            ):
                return False
            part = replace(store, lhs=(base,))
            _operands(folder, out, part, minimum=op.c)
            store.start, store.rhs = part.start, part.rhs
            if (
                out
                and _binding(address := out[-1])
                and address.rhs[0].kind == "name"
                and 0 <= address.start == address.pc == address.last
                and code[address.pc].name in ("GETGLOBAL", "GETUPVAL", "GETTABUP")
                and op.c == op.a + 1
                and folder.return_reuses_slot(op.a, op.pc + 1)
                and folder._field_order(replace(store, last=producer.pc), store) == "key"
                and _private_value(folder, address, base, store.start)
                and not any(n.reg == op.a for n in store.rhs[0].walk())
            ):
                store.lhs = (replace(left, args=(_single_value(address),)),)
                store.start = out.pop().start
        return False
    init = out[at]
    start = init.pc
    alloc = folder.ssa.cfg.code[start]
    table = init.rhs[0]
    if key:
        # A nonconstant key can shadow any sibling, including a list
        # item. Only recover it for the sole entry of a fresh record.
        if table.args:
            return False
        if folder.jit:
            hint = folder.jit.jit_tables.get(start)
            if not hint or hint.hash_bits != 1:
                return False
        elif _table_sizes(alloc) != (0, 1):
            return False
        if (
            at != len(out) - 1
            or part.start != init.last + 1
            or any(n.reg == base.reg for n in part.rhs[0].walk())
        ):
            return False
        pair = Expr(
            "pair", args=(part.rhs[0], store.rhs[0]), pc=store.pc, span=(part.start, store.last)
        )
        store.rhs = (replace(table, args=(pair,)),)
        store.lhs = init.lhs
        store.start, store.pc = init.start, init.pc
        folder.consumed.add((part.pc, base.reg))
        out[at:] = [store]
        return True
    pending = out[at + 1 :]
    if not pending:
        return False
    part = replace(store, lhs=(base,))
    _operands(folder, pending, part, minimum=op.c)
    if pending or part.start != init.last + 1:
        return False
    if any(n.reg == base.reg for n in part.rhs[0].walk()):
        return False
    candidate = replace(store, start=part.start, rhs=part.rhs)
    if folder.jit:
        record = [init]
        if not folder._reserved_field(record, candidate):
            # Older writers omit nil reservations. Reuse the private record
            # check with the argument window already folded into this field.
            if (
                start not in folder.private_arguments
                or part.rhs[0].kind not in ("call", "method")
                or part.rhs[0].pc != store.pc - 1
            ):
                return False
            invoke = folder.ssa.cfg.code[part.rhs[0].pc]
            if (
                (invoke.name, invoke.a, invoke.c) != ("CALL", op.a + 1, 2)
                or invoke.b < 2
                or folder._field_order(replace(part, last=invoke.pc), store) == "key"
                or not _jit_record(folder, record, candidate)
            ):
                return False
        out[at:] = record
        return True
    if folder._field_order(replace(part, last=store.pc - 1), store) == "value":
        return False
    store.start, store.rhs = candidate.start, candidate.rhs
    del out[at + 1 :]
    return False


def _comparison_record(folder: Folder, out: list[Statement], publish: Statement) -> bool:
    """Rejoin a record whose enclosing field introduced a comparison operand."""
    ssa = folder.ssa
    cfg = ssa.cfg
    op = cfg.code[publish.pc]
    if (
        folder.jit
        or folder.delayed_method
        or op.version not in ("5.4", "5.5")
        or op.name != "SETFIELD"
        or op.k
        or not 0 <= op.a < op.c
        or publish.start != publish.pc
        or publish.pc in folder.targets
        or publish.kind != "assign"
        or len(publish.lhs) != 1
        or publish.lhs[0].kind not in ("field", "index")
        or _key(publish.lhs[0]) is None
        or len(publish.rhs) != 1
        or (ref := publish.rhs[0]).kind != "reg"
        or (ref.reg, ref.pc) != (op.c, op.pc)
        or (owner := ssa.reads[op.pc].get(op.c)) is None
        or not owner[1]
        or len(uses := ssa.uses[owner]) != 3
        or uses[-1] != op.pc
    ):
        return False
    start = ssa.lifetimes[owner][0]
    alloc = cfg.code[start]
    if (
        alloc.name != "NEWTABLE"
        or _table_sizes(alloc) != (0, 2)
        or folder.local_starts.get(owner, op.pc + 1) <= op.pc
        or not folder._private_fill(start, op.pc, op.c)
        or len(out) < 4
    ):
        return False
    init, comparison, first, last = out[-4:]
    if (
        not _binding(init)
        or init.start != init.pc
        or init.pc != start
        or init.lhs[0].reg != op.c
        or init.rhs[0].kind != "table"
        or init.rhs[0].args
        or not _binding(comparison)
        or comparison.start != init.last + 1
        or cfg.code[comparison.pc].semantic not in COMPARE
        or comparison.rhs[0].kind != "bin"
        or comparison.rhs[0].text not in ("==", "~=", "<", "<=", ">", ">=")
        or first.start != first.pc
        or last.start != first.last + 1
        or last.last + 1 != op.pc
        or [first.pc, last.pc] != uses[:2]
        or len(first.rhs) != 1
        or len(last.rhs) != 1
        or not (
            last.rhs[0].kind in ("call", "method")
            or (last.rhs[0].kind == "bin" and last.rhs[0].text in ("and", "or"))
        )
        or not _private_value(folder, comparison, first.rhs[0], first.pc)
    ):
        return False
    fields = []
    for field, producer in ((first, comparison), (last, last)):
        write = cfg.code[field.pc]
        value = _single_value(producer)
        if (
            field.kind != "assign"
            or len(field.lhs) != 1
            or write.name != "SETFIELD"
            or write.a != op.c
            or (left := field.lhs[0]).kind not in ("field", "index")
            or _key(left) is None
            or (left.args[0].reg, left.args[0].text) != (op.c, ref.text)
            or any(node.reg == op.c for node in value.walk())
        ):
            return False
        fields.append(Expr("pair", left.text, (*left.args[1:], value), pc=field.pc))

    # Of the constants that the comparison reads before the first store,
    # only the outer field name can have entered the pool before the inner
    # key. The outer assignment accounts for that earlier insertion.
    first_use = folder._first_puc_constant_uses()
    key = cfg.code[first.pc].b
    early = {
        slot
        for effect in cfg.effects[comparison.start : comparison.last + 1]
        for slot in effect.constants
        if slot < key and first_use[slot] >= comparison.start
    }
    if early != {op.b} or folder._field_order(comparison, first) != "value":
        return False
    # The outer assignment must still introduce its key before its RHS.
    # Commit the consumed field reads only if that assignment accepts the table.
    table = replace(init.rhs[0], args=tuple(fields))
    completed = replace(init, rhs=(table,), last=last.last)
    candidate = replace(publish, kind="store")
    reads = {(pc, op.c) for pc in uses[:-1]} - folder.consumed
    folder.consumed.update(reads)
    if not folder._fold(completed, candidate):
        folder.consumed.difference_update(reads)
        return False
    publish.start, publish.rhs = init.start, candidate.rhs
    del out[-4:]
    return True


def _record(folder: Folder, out: list[Statement], store: Statement) -> None:
    """A comparison or short circuit can finish a named constructor field."""
    if _comparison_record(folder, out, store):
        return
    if (
        not out
        or not _binding(out[-1])
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind not in ("field", "index")
    ):
        return
    init = out[-1]
    base = store.lhs[0].args[0]
    cfg = folder.ssa.cfg
    alloc = cfg.code[init.pc]
    value = init.rhs[0]
    if value.kind == "bin" and value.text in ("and", "or"):
        # A recovered branch may be anchored at its final fallback,
        # including NEWTABLE. The joined value is still a scratch operand.
        op = cfg.code[store.pc]
        ref = store.rhs[0]
        named_store = (op.modern and op.name == "SETFIELD" and not op.k) or (
            op.version == "5.1"
            and op.name == "SETTABLE"
            and op.b >= op.rk_base
            and op.c < op.rk_base
        )
        if (
            folder.jit
            or not named_store
            or op.c != op.a + 1
            or (ref.kind, ref.reg, ref.pc) != ("reg", op.c, op.pc)
            or store.start != op.pc
            or (init.pc, op.pc) in folder.retained_slots
            or len(out) < 2
            or _allocation(folder, out, base, op.pc) != len(out) - 2
        ):
            return
        parent = out[-2]
        allocation = cfg.code[parent.pc]
        if (
            parent.last + 1 != init.start
            or _table_sizes(allocation)[0] != 0
            or len(parent.rhs[0].args) >= _record_minimum(allocation)
        ):
            return
        candidate = replace(store)
        if not folder._conditional_store(init, candidate):
            return
        candidate.kind = "store"
        if folder._table(parent, candidate):
            store.start, store.pc = parent.start, candidate.pc
            store.lhs, store.rhs = candidate.lhs, candidate.rhs
            del out[-2:]
        return
    if alloc.name != "NEWTABLE":
        return
    if (
        not folder.jit
        and len(out) >= 2
        and init.rhs[0].kind == "table"
        and store.rhs[0].kind == "reg"
        and store.rhs[0].reg == init.lhs[0].reg == base.reg + 1
        and init.last + 1 == store.start
        and store.start not in folder.targets
        and out[-2].last + 1 == init.start
        and _key(store.lhs[0]) is not None
        and _allocation(folder, out, base, store.pc) == len(out) - 2
    ):
        # A recovered child can complete its parent, including a
        # numeric hash entry such as {[1]={x=f(a or b)}}.
        parent = out[-2]
        allocation = cfg.code[parent.pc]
        candidate = replace(store, kind="store")
        if (
            _table_sizes(allocation)[0] == 0
            and len(parent.rhs[0].args) < _record_minimum(allocation)
            and folder._fold(init, candidate)
        ):
            candidate.start = init.start
            if folder._table(parent, candidate):
                store.start, store.pc = parent.start, candidate.pc
                store.lhs, store.rhs = candidate.lhs, candidate.rhs
                del out[-2:]
                return
    # A quoted string with no identifier spelling is still a record key.
    # Follow the named-field path when the private allocation proves that
    # at least one more field belongs to this constructor.
    literal_field = (
        store.lhs[0].kind == "index"
        and not folder.jit
        and (_key(store.lhs[0]) or "").startswith('"')
        and init.rhs[0].kind == "table"
        and _table_sizes(alloc)[0] == 0
        and len(init.rhs[0].args) < _record_minimum(alloc)
        and store.start not in folder.targets
        and _allocation(folder, out, base, store.pc) == len(out) - 1
    )
    if store.lhs[0].kind == "index" and not literal_field:
        # A computed key can be read before the conditional value.
        # Keep the write in its original position, and only attach it
        # to an allocation that still needs a runtime hash field.
        op = cfg.code[store.pc]
        if (
            not folder.jit
            and op.name == "SETTABLE"
            and op.a == base.reg < op.b < op.c < op.rk_base
            and init.last + 1 == store.start
            and store.rhs[0].kind == "bin"
            and init.rhs[0].kind == "table"
            and _table_sizes(alloc)[0] == 0
            and len(init.rhs[0].args) < _record_minimum(alloc)
            and _allocation(folder, out, base, store.pc) == len(out) - 1
        ):
            candidate = replace(store, kind="store")
            if folder._table(init, candidate):
                store.start, store.pc = init.start, candidate.pc
                store.lhs, store.rhs = candidate.lhs, candidate.rhs
                out.pop()
        return
    if (
        init.rhs[0].kind == "table"
        and store.rhs[0].kind == "reg"
        and store.rhs[0].reg == init.lhs[0].reg
        and base.kind == "reg"
        and base.reg < init.lhs[0].reg
        and init.last + 1 == store.start
        and store.start not in folder.targets
        and folder._field_order(init, store) == "key"
    ):
        # A finished child table can be the value of another field.
        # Its key must have been interned before the child's constants.
        candidate = replace(store, kind="store")
        if folder._fold(init, candidate):
            store.start = out.pop().start
            store.rhs = candidate.rhs
        return
    if folder.jit:
        return
    _, capacity = _table_sizes(alloc)
    if (
        init.rhs[0].kind != "table"
        or init.last + 1 != store.start
        or capacity is None
        or len(init.rhs[0].args) >= capacity
        or cfg.code[store.pc].name not in ("SETTABLE", "SETFIELD")
        or _allocation(folder, out, base, store.pc) != len(out) - 1
        or (
            store.start < store.pc
            and folder._field_order(replace(store, last=store.pc - 1), store) == "value"
        )
    ):
        return
    store.kind = "store"
    if not folder._table(init, store):
        store.kind = "assign"
        return
    store.start = init.start
    out.pop()


def _list(folder: Folder, out: list[Statement], stmt: Statement) -> bool:
    """Reconstruct the first private SETLIST, including its fixed prefix."""
    op = folder.ssa.cfg.code[stmt.pc]
    if (
        folder.jit
        or op.name != "SETLIST"
        or (op.c or op.k if op.modern else op.c != 1)
        or not stmt.rhs
    ):
        return False
    if op.b:
        if (
            stmt.kind != "assign"
            or len(stmt.lhs) != op.b
            or len(stmt.rhs) != op.b
            or any(x.kind != "index" for x in stmt.lhs)
        ):
            return False
        base = stmt.lhs[0].args[0]
        fixed = stmt.rhs
    else:
        if stmt.kind != "call" or folder.open_offsets.get(stmt.pc) != 0:
            return False
        args = stmt.rhs[0].args
        base, fixed = args[1], args[3:-1]
    if base.reg != op.a or not 0 < len(fixed) <= 16:
        return False
    at = _allocation(folder, out, base, stmt.pc)
    if at is None:
        return False
    init = out[at]
    alloc = folder.ssa.cfg.code[init.pc]
    table = init.rhs[0]
    array, records = _table_sizes(alloc)
    if len(fixed) == 16:
        # The first floating-byte bucket above the literal range is also
        # exact. Seventeen is encoded as 17, leaving 16 as a singleton.
        if alloc.version != "5.1" or alloc.b != 16:
            return False
        array = 16
    if (array, records) != (len(fixed), len(table.args)) or not all(
        x.kind == "pair" and (_key(x) or "").startswith('"') for x in table.args
    ):
        return False
    pending = out[at + 1 :]
    tail: tuple[Expr, ...] = ()
    end = stmt.start
    if not op.b:
        # The final call has its own window above the fixed items. It
        # cannot absorb a prefix that originally ran before a fixed item.
        last = replace(stmt, rhs=(stmt.rhs[0].args[-1],))
        if all(e.kind == "reg" and e.pc == stmt.pc for e in fixed):
            folder._open_tail(pending, last)
            end = last.start
            tail = (replace(last.rhs[0], span=(end, stmt.last)),)
        else:
            # An earlier call may have folded into the fixed prefix
            # before its own constructor argument was reassembled.
            # Keep that call closed and never consume the open tail.
            prefix = replace(stmt, rhs=fixed)
            _operands(folder, pending, prefix, minimum=base.reg + 1)
            if prefix.start == stmt.start:
                return False
            fixed, end = prefix.rhs, prefix.start
            tail = last.rhs
    fields = list(table.args)
    cursor = init.last + 1
    for i, part in enumerate(pending):
        if (
            i >= len(fixed)
            or not _binding(part)
            or part.start != cursor
            or not _private_value(folder, part, fixed[i], part.last + 1)
        ):
            return False
        cursor = part.last + 1
        fields.append(_single_value(part))
    if cursor != end:
        return False
    fields.extend(fixed[len(pending) :])
    fields.extend(tail)
    if any(e.reg == base.reg for field in fields for e in field.walk()):
        return False
    folder.consumed.add((stmt.pc, base.reg))
    stmt.kind, stmt.lhs, stmt.rhs = "assign", init.lhs, (replace(table, args=tuple(fields)),)
    stmt.pc, stmt.start = init.pc, init.start
    del out[at:]
    return True


def _jit_published_record(folder: Folder, out: list[Statement], publish: Statement) -> bool:
    """Recover an empty v2.0 TDUP filled before an indexed publication."""
    jit, ssa = folder.jit, folder.ssa
    legacy = folder.legacy_order
    op = ssa.cfg.code[publish.pc]
    ref = publish.rhs[0]
    if (
        jit is None
        or legacy is None
        or legacy.live
        or publish.start != publish.pc
        or publish.last != publish.pc
        or publish.lhs[0].kind != "index"
        or not op.a < op.b < op.c < op.rk_base
        or ref.kind != "reg"
        or ref.reg != op.c
        or op.c != op.b + 1
        or ref.pc != publish.pc
        or folder.observed(ref, publish.pc)
    ):
        return False
    owner = ssa.reads[publish.pc].get(ref.reg)
    if (
        owner is None
        or not owner[1]
        or folder.local_starts.get(owner, publish.pc + 1) <= publish.pc
    ):
        return False
    start = ssa.lifetimes[owner][0]
    uses = ssa.uses[owner]
    if (
        jit.templates.get(start) != []
        or ssa.writes[start].get(ref.reg) != owner
        or not 2 <= len(uses) <= min(32, len(out))
        or uses[-1] != publish.pc
    ):
        return False
    at = len(out) - len(uses)
    init = out[at]
    hint = jit.jit_tables[start]
    if (
        not _binding(init)
        or init.start != start
        or init.pc != start
        or init.last != start
        or init.rhs[0].kind != "table"
        or (init.lhs[0].reg, init.lhs[0].text) != (ref.reg, ref.text)
        or init.rhs[0].args != (Expr("literal", "nil", pc=start),)
        or hint.capacity
        or not folder._private_fill(start, publish.pc, ref.reg)
    ):
        return False

    # The initial named field allocated TDUP after its lazy RHS introduced
    # an object. The old dump writer can erase every nil hash reservation.
    first = out[at + 1]
    if (
        len(first.rhs) != 1
        or first.rhs[0].kind != "bin"
        or first.rhs[0].text not in ("and", "or")
        or first.rhs[0].args[0].kind not in ("call", "method")
    ):
        return False
    native, slots = jit.native_pcs, jit.jit_gc_slots
    if folder._constant_first_use is None:
        folder._constant_first_use = {slot: pc for pc, slot in reversed(slots.items())}
    first_use = folder._constant_first_use
    template_slot = slots.get(native[start])
    key_slot = slots.get(native[first.pc])
    if (
        template_slot is None
        or key_slot is None
        or first_use[key_slot] >= native[first.start]
        or not native[first.start] <= hint.previous_object_pc < native[first.pc]
        or 0 <= hint.next_object_pc < native[first.pc]
    ):
        return False

    # Every use before publication must be a contiguous, unique field
    # write on this receiver. A fresh key following its producer in
    # the pool distinguishes a constructor field from a later assignment.
    fields: list[Expr] = []
    keys: set[int] = set()
    end = init.last
    code = ssa.cfg.code
    for pc, item in zip(uses[:-1], out[at + 1 :], strict=True):
        field_op = code[pc]
        key_slot = slots.get(native[pc])
        if (
            item.kind != "assign"
            or len(item.lhs) != 1
            or len(item.rhs) != 1
            or item.lhs[0].kind not in ("field", "index")
            or item.start != end + 1
            or item.pc != pc
            or item.last != pc
            or field_op.name != "SETTABLE"
            or field_op.a != ref.reg
            or field_op.c != ref.reg + 1
            or field_op.b < field_op.rk_base
            or item.lhs[0].args[0].reg != ref.reg
            or any(node.reg == ref.reg for node in item.rhs[0].walk())
            or key_slot is None
            or key_slot in keys
        ):
            return False
        if fields:
            read = code[item.start]
            value_slot = slots.get(native[item.start])
            if (
                item.start + 1 != pc
                or read.name != "GETTABLE"
                or read.a != field_op.c
                or read.b >= ref.reg
                or read.c < read.rk_base
                or value_slot is None
                or not template_slot < value_slot <= key_slot
                or first_use[value_slot] != native[item.start]
                or (value_slot < key_slot and first_use[key_slot] != native[pc])
                or item.rhs[0].kind not in ("field", "index")
            ):
                return False
        left = item.lhs[0]
        fields.append(Expr("pair", left.text, (*left.args[1:], item.rhs[0]), pc=pc))
        keys.add(key_slot)
        end = item.last
    if end + 1 != publish.start:
        return False

    table = replace(init.rhs[0], args=tuple(fields))
    folder.consumed.update((pc, ref.reg) for pc in uses[:-1])
    out[at:] = [replace(init, rhs=(table,), last=end), publish]
    return True


def _jit_record(folder: Folder, out: list[Statement], store: Statement) -> bool:
    """Retry an omitted reservation after reconstructing a short-circuit RHS."""
    jit = folder.jit
    if (
        not jit
        or not out
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind not in ("field", "index")
        or (op := folder.ssa.cfg.code[store.pc]).name != "SETTABLE"
    ):
        return False
    if op.b < op.rk_base:
        return _jit_published_record(folder, out, store)
    if (
        not (
            op.c == op.a + 1
            or (op.c < op.a and store.rhs[0].kind == "reg" and store.rhs[0].reg == op.c)
        )
        or store.rhs[0].kind == "literal"
    ):
        return False
    base = store.lhs[0].args[0]
    at = _allocation(folder, out, base, store.pc)
    if at is None or at < len(out) - 2:
        return False
    init = out[at]
    argument = init.pc in folder.private_arguments or store.pc in folder.record_fields
    if (
        init.pc not in folder.string_templates
        or (op.c < op.a and not argument)
        or (jit.jit_tables[init.pc].dump_nil_keys and not argument)
        or jit.jit_tables[init.pc].capacity
    ):
        return False
    if (
        not argument
        and jit.templates[init.pc]
        and jit.jit_tables[init.pc].previous_object_pc <= jit.native_pcs[init.pc]
        and not any(x.kind == "pair" and x.pc > init.pc for x in init.rhs[0].args)
    ):
        # An ordinary completed template can later receive a saved
        # value. Require an existing runtime field or an embedded
        # value that preceded this allocation in the object pool.
        return False
    candidate = replace(store, kind="store")
    if at + 1 < len(out):
        tmp = out[-1]
        if (
            not _binding(tmp)
            or (
                tmp.rhs[0].kind != "bin"
                and not (
                    store.pc in folder.record_fields
                    and tmp.rhs[0].kind == "table"
                    and tmp.start == tmp.pc
                    and store.rhs[0].reg == op.a + 1
                )
            )
            or store.rhs[0].kind != "reg"
        ):
            return False
        value = folder.inline_temporary(tmp, store, store.rhs[0])
        if value is None:
            return False
        candidate.start = tmp.start
        candidate.rhs = (value,)
    # The private allocation can only be filled and passed onward. Its
    # contiguous stores establish field order even without pool evidence.
    if init.last + 1 != candidate.start or (
        not argument
        and folder._field_order(replace(candidate, last=store.pc - 1), store) != "value"
    ):
        return False
    table = init.rhs[0]
    if (
        not jit.templates[init.pc]
        and len(table.args) == 1
        and table.args[0] == Expr("literal", "nil", pc=init.pc)
    ):
        # The recovered named field itself accounts for the empty
        # TDUP. It no longer needs a synthetic array hole.
        init = replace(init, rhs=(replace(table, args=()),))
    if not folder._table(init, candidate):
        return False
    # A branch can postpone recovery of the first dynamic field
    # until after the pass that orders the template constants.
    if jit.jit_tables[init.pc].previous_object_pc > jit.native_pcs[init.pc]:
        candidate.rhs = (place_constants(jit, init.pc, candidate.rhs[0]),)
    candidate.start = init.start
    out[at:] = [candidate]
    return True


def _jit_template_array(
    folder: Folder, init: Statement, owner: Value, additions: list[Expr], *, call_argument: bool
) -> Expr | None:
    """Complete a dense, private TDUP array with folded runtime elements."""
    jit = folder.jit
    assert jit is not None
    start, reg = init.pc, init.lhs[0].reg
    hint = jit.jit_tables[start]
    table = init.rhs[0]
    width = hint.capacity - 1
    constants = jit.templates[start]
    if (
        not constants
        or not 1 <= width <= 255
        or len(table.args) != width
        or any(f.kind == "pair" or f.expand for f in table.args)
        or not any(f.args[-1].kind == "bin" and f.args[-1].text in ("and", "or") for f in additions)
    ):
        return None

    static: set[int] = set()
    for key, literal in constants:
        if type(key) is not int or not 1 <= key <= width or literal is None:
            return None
        static.add(key)
    fields = list(table.args)
    hole = Expr("literal", "nil", pc=start)
    remaining = {field.pc: field for field in additions}
    native = jit.native_pcs
    ssa = folder.ssa
    prior = 0
    boundary = native[start]
    first_constant = min(static)
    first = init.last + 1
    for pc in ssa.uses[owner][:-1]:
        op = ssa.cfg.code[pc]
        if (
            op.name != "SETTABLE"
            or op.a != reg
            or not (op.c == reg + 1 or (call_argument and op.c < reg))
            or op.b < op.rk_base
            or native[pc] in jit.jit_gc_slots
            or type(slot := jit.constants[op.b - op.rk_base]) is not int
            or not prior < slot <= 255
            or slot in static
        ):
            return None
        prior = slot
        if slot < first_constant:
            boundary = native[pc]
        if pc <= init.last:
            if (pc, reg) not in folder.consumed or slot > width:
                return None
            continue
        field = remaining.pop(pc, None)
        if field is None or slot > len(fields) + 1:
            return None
        value = field.args[-1]
        # The compiler can store a local directly from below the table
        # without introducing a producer in the scratch slot.
        if op.c < reg and (value.kind, value.reg, value.pc) != ("reg", op.c, pc):
            return None
        if any(node.reg >= reg for node in value.walk()):
            return None
        value = replace(value, span=(first, pc))
        first = pc + 1
        if slot <= len(fields):
            if fields[slot - 1] != hole:
                return None
            fields[slot - 1] = value
        else:
            # TDUP retains array space only through its last serialized
            # constant. Positional arguments beyond it reserve extra array
            # slots at parse time and can change #t if a value is nil.
            # Keep the same TSETB stores without enlarging the template.
            fields.append(replace(field, args=(*field.args[:-1], value), span=value.span))
    # The first non-nil constant must introduce the template at this
    # point in the pool. A leading erased nil or a literal keyed field
    # may otherwise account for an earlier template allocation.
    if (
        remaining
        or hole in fields
        or hint.previous_object_pc > boundary
        or 0 <= hint.next_object_pc <= boundary
    ):
        return None
    return replace(table, args=tuple(fields))


def _jit_array(
    folder: Folder, out: list[Statement], store: Statement, base: Expr, slot: int
) -> bool:
    """Rejoin a dense LuaJIT array after resolving its field expressions."""
    jit, ssa = folder.jit, folder.ssa
    owner = ssa.reads[store.pc].get(base.reg)
    if (
        not jit
        or not owner
        or not owner[1]
        or folder.local_starts.get(owner, store.pc + 1) <= store.pc
    ):
        return False
    start = ssa.lifetimes[owner][0]
    hint = jit.jit_tables.get(start)
    template = start in jit.templates
    uses = ssa.uses[owner]
    # TNEW has an explicit capacity. TDUP only records the array
    # through its last non-nil constant. Require the first escape of a
    # TDUP to consume the table directly as a return value or argument.
    if (
        not hint
        or hint.hash_bits
        or ssa.writes[start].get(base.reg) != owner
        or (template and uses[-2:] != [store.pc, store.pc + 1])
        or (not template and hint.capacity != max(3, slot + 1))
    ):
        return False
    call_argument = False
    if template:
        consumer = ssa.cfg.code[store.pc + 1]
        call_argument = (
            consumer.name in ("CALL", "TAILCALL")
            and consumer.b >= 2
            and consumer.a + jit.call_gap + consumer.b - 1 == base.reg
            and consumer.pc not in folder.targets
            and ssa.reads[consumer.pc].get(base.reg) == owner
        )
        if not call_argument and (consumer.name, consumer.a, consumer.b) != ("RETURN", base.reg, 2):
            return False
    # A slot can hold a child record and then an unrelated captured
    # local. Keeping the record as a separate local shifts every later
    # capture. Require the original consecutive array writes, all with
    # the same private receiver and no outside entries.
    at = len(out) - 1
    while at >= 0 and out[at].pc > start and len(out) - at <= 2 * slot:
        at -= 1
    if at < 0:
        return False
    init = out[at]
    if (
        not _binding(init)
        or init.pc != start
        or init.rhs[0].kind != "table"
        or (init.lhs[0].reg, init.lhs[0].text) != (base.reg, base.text)
        or not folder._private_fill(start, store.pc, base.reg)
    ):
        return False
    pending = [*out[at + 1 :], store]
    end = init.last
    for item in pending:
        if item.start != end + 1:
            return False
        end = item.last
    additions = folder._list_fields(pending, base, owner)
    if not additions:
        return False
    stores = {f.pc for f in additions}
    if template:
        result = _jit_template_array(folder, init, owner, additions, call_argument=call_argument)
    else:
        table = init.rhs[0]
        fields = (*table.args, *additions)
        if (
            len(fields) != slot
            or any(f.kind == "pair" and _key(f) != str(index) for index, f in enumerate(fields, 1))
            or any(v.reg == base.reg for field in fields for v in field.walk())
            or any(
                pc <= store.pc
                and pc not in stores
                and not (pc <= init.last and (pc, base.reg) in folder.consumed)
                for pc in uses
            )
        ):
            return False
        result = positional(replace(table, args=fields), capacity=hint.capacity)
    if result is None:
        return False
    folder.consumed.update((pc, base.reg) for pc in stores)
    store.lhs, store.rhs = init.lhs, (result,)
    store.pc, store.start = init.pc, init.start
    del out[at:]
    return True


def _jit_argument(folder: Folder, out: list[Statement], store: Statement) -> None:
    """Finish a dense, fixed prefix in the argument window of a call."""
    pc = store.pc
    code = folder.ssa.cfg.code
    if (
        not folder.jit
        or pc + 1 >= len(code)
        or code[pc].name != "SETTABLE"
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "index"
    ):
        return
    key = _key(store.lhs[0])
    if not key or len(key) > 3 or not key.isdecimal() or int(key) == 0:
        return
    slot = int(key)
    base = store.lhs[0].args[0]
    reg = base.reg
    call = code[pc + 1]
    if base.kind != "reg" or reg < 0 or folder.observed(base, pc):
        return
    if _jit_array(folder, out, store, base, slot):
        return
    if (
        call.name not in ("CALL", "TAILCALL")
        or call.b < 2
        or call.a + folder.jit.call_gap + call.b - 1 != reg
        or pc + 1 in folder.targets
    ):
        return
    owner = folder.ssa.reads[pc].get(reg)
    if owner is None or folder.ssa.reads[pc + 1].get(reg) != owner:
        return
    index = _allocation(folder, out, base, pc)
    if index is None or index < len(out) - 2:
        return
    init = out[index]
    start = init.pc
    table = init.rhs[0]
    hint = folder.jit.jit_tables.get(start)
    template = start in folder.jit.templates
    if not template and (not hint or hint.hash_bits or hint.capacity != max(3, slot + 1)):
        return
    if any(u > pc + 1 for u in folder.ssa.uses[owner]):
        return
    # A numeric key must be new. Explicit and implicit indices may not
    # be mixed unless all earlier array positions are accounted for.
    prefix: list[Expr] = []
    position = implicit = 0
    for item in table.args:
        if item.expand:
            return
        if item.kind == "pair":
            prior = _key(item)
            if prior and prior.startswith('"'):
                prefix.append(item)
                continue
            if prior != str(position + 1):
                return
            if not template:
                item = item.args[1].single()
        if item.kind != "pair":
            if position != implicit:
                return
            implicit += 1
        prefix.append(item)
        position += 1
    if position + 1 != slot:
        return
    value = store.rhs[0]
    next_stmt = out[index + 1] if index + 1 < len(out) else store
    if init.last + 1 != next_stmt.start:
        return
    if index + 1 < len(out):
        if not _binding(out[-1]) or not _private_value(folder, out[-1], value, store.start):
            return
        value = _single_value(out[-1])
    if any(node.reg == reg for node in value.walk()):
        return
    # A dumped TDUP may have lost its trailing nil slots. Keep the
    # explicit key unless the preserved template proves array storage.
    field = replace(value, expand=False, span=(init.last + 1, pc))
    if not hint or hint.capacity <= slot or implicit != position:
        field = Expr("pair", args=(store.lhs[0].args[1], field), pc=pc)
    folder.consumed.add((pc, reg))
    store.lhs = init.lhs
    store.rhs = (replace(table, args=(*prefix, field)),)
    store.pc, store.start = init.pc, init.start
    del out[index:]


def _jit_global_value(folder: Folder, init: Statement, store: Statement) -> Expr | None:
    """Join a completed RHS when the next expression reclaims its slot."""
    jit, ssa = folder.jit, folder.ssa
    code = ssa.cfg.code
    ref = store.rhs[0]
    pc = store.pc
    if (
        jit is None
        or code[pc].name != "SETGLOBAL"
        or code[pc].a != ref.reg
        or store.start != pc
        or ref.pc != pc
        or pc + 1 >= len(code)
    ):
        return None
    value = init.rhs[0]
    table = value.kind == "table" and code[init.pc].name == "NEWTABLE"
    comparison = (
        value.kind == "bin"
        and value.text in ("==", "~=", "<", "<=", ">", ">=")
        and ref.reg in ssa.phis.get(pc, {})
    )
    if not (table or comparison) or not _private_value(folder, init, ref, store.start):
        return None

    following = code[pc + 1]
    if following.a != ref.reg:
        return None
    if following.name == "GETGLOBAL" and following.pc not in folder.targets:
        # GGET allocates at the first free slot. Leave the lookup in
        # place, including a reload of the global just written.
        return _single_value(init)
    if (
        table
        and following.name == "NEWTABLE"
        and following.pc not in folder.targets
        and following.pc in jit.templates
        and (owner := ssa.writes[following.pc].get(ref.reg)) is not None
        and (uses := ssa.uses.get(owner))
        and code[uses[-1]].name == "RETURN"
        and code[uses[-1]].a == ref.reg
        and code[uses[-1]].b == 2
        and all(code[k].name == "SETTABLE" and code[k].a == ref.reg for k in uses[:-1])
    ):
        # A second template returned from this slot cannot overlap a
        # named local still holding the first table.
        return _single_value(init)
    if not table or following.name != "CLOSURE":
        return None

    # The next global function may use the same scratch slot after
    # publication. Capture bookkeeping words belong to the closure.
    after = pc + 2 + len(jit.children[following.bx].upvalues)
    if (
        after < len(code)
        and ssa.cfg.owner[pc] == ssa.cfg.owner[after]
        and code[after].name == "SETGLOBAL"
        and code[after].a == ref.reg
    ):
        return _single_value(init)
    return None


def recover_values(folder: Folder, items: list[Statement], helper: str | None) -> bool:
    """Retry statement joins after recovering short-circuit values and child tables."""
    keep = False
    out: list[Statement] = []
    joined: Expr | None = None
    for stmt in items:
        for child in (stmt.body, stmt.other):
            if child:
                keep |= recover_values(folder, child, helper)
        if (
            folder.jit
            and stmt.kind == "if"
            and stmt.body
            and stmt.other
            and (choice := folder._literal_argument(stmt.body[-1], else_start=stmt.other[0].start))
        ):
            # A nested fallback can finish after the first branch pass.
            stmt.body[-1] = choice
        if (
            helper
            and stmt.kind == "call"
            and stmt.rhs[0].kind == "call"
            and stmt.rhs[0].args[0] == Expr("name", helper)
        ):
            success = (
                _list(folder, out, stmt)
                or folder.mixed_batch(out, stmt)
                or (folder.paired_tests and folder._open_table(out, stmt))
            )
            joined = stmt.lhs[0] if success else None
            keep |= not success
        else:
            if (
                joined is not None
                and stmt.kind in ("assign", "call", "return")
                and len(stmt.rhs) == 1
                and stmt.rhs[0].kind == "call"
                and any(arg.reg == joined.reg for arg in stmt.rhs[0].args[1:])
            ):
                folder._guarded_arguments(out, stmt, constructor=True)
            joined = None
            if out and stmt.pc >= 0:
                if (
                    stmt.kind == "assign"
                    and len(stmt.lhs) == len(stmt.rhs) == 1
                    and stmt.lhs[0].kind == "name"
                    and stmt.rhs[0].kind == "reg"
                    and _binding(out[-1])
                ):
                    # Resolving a conditional operand may have just
                    # completed an expression feeding a name write.
                    prev, ref = out[-1], stmt.rhs[0]
                    joined_value = _jit_global_value(folder, prev, stmt)
                    if joined_value is None:
                        joined_value = _open_list_upvalue(folder, prev, stmt, ref)
                    if (
                        joined_value is None
                        and prev.rhs[0].kind in ("bin", "call", "method", "concat")
                        and folder._direct_name_write(prev, stmt, ref)
                    ):
                        joined_value = folder.inline_temporary(prev, stmt, ref)
                    if joined_value is not None:
                        stmt.start = out.pop().start
                        stmt.rhs = (joined_value,)
                _parallel_receivers(folder, out, stmt)
                _indexed_arithmetic_store(folder, out, stmt)
                _logical_index_store(folder, out, stmt)
                _jit_field_fallback(folder, out, stmt)
                _jit_lazy_index_store(folder, out, stmt)
                _upvalue_key(folder, out, stmt)
                _ordered_comparison(folder, out, stmt)
                _tested_comparison(folder, out, stmt)
                _jit_compared_call(folder, out, stmt)
                _tested_length(folder, out, stmt)
                _tested_receiver(folder, out, stmt)
                _tested_concat_call(folder, out, stmt)
                prior = stmt.start
                _operands(folder, out, stmt)
                if (
                    stmt.kind == "return"
                    and stmt.start < prior
                    and out
                    and len(out[-1].lhs) > 1
                    and not out[-1].local
                    and 0 <= out[-1].pc == out[-1].last == stmt.start - 1
                    and stmt.start not in folder.targets
                    and (out[-1].pc, stmt.pc) not in folder.retained_slots
                    and (out[-1].pc, stmt.pc) not in folder.guidance.retain
                    and folder.ssa.cfg.code[out[-1].pc].name == "LOADNIL"
                    and out[-1].lhs[0].reg == folder.ssa.cfg.code[stmt.pc].a
                    and folder._fold(out[-1], stmt)
                ):
                    # The last conditional operand can expose an earlier
                    # run of nil results only after the return has folded.
                    stmt.start = out.pop().start
                if (
                    _binding(stmt)
                    and out
                    and _binding(out[-1])
                    and out[-1].rhs[0].kind == "table"
                    and stmt.rhs[0].kind == "reg"
                    and stmt.lhs[0].reg < stmt.rhs[0].reg
                    and folder.ssa.cfg.code[stmt.pc].name == "MOVE"
                    and folder.ssa.cfg.code[out[-1].pc].name == "NEWTABLE"
                    and _private_value(folder, out[-1], stmt.rhs[0], stmt.start)
                    and stmt.start not in folder.targets
                    and folder._fold(out[-1], stmt)
                ):
                    # The constructor was completed after recovering
                    # one of its fields. The copy publishes the result.
                    stmt.start = out.pop().start
                if (
                    folder.final_slots is not None
                    and stmt.kind == "return"
                    and stmt.pc == len(folder.ssa.cfg.code) - 2
                    and len(stmt.rhs) == 1
                    and stmt.rhs[0].kind == "reg"
                    and stmt.rhs[0].reg == folder.final_slots
                    and out
                    and _binding(out[-1])
                    and out[-1].last + 1 == stmt.start
                    and stmt.start not in folder.targets
                    and folder._fold(out[-1], stmt)
                ):
                    # Joining a table or expression may have made its
                    # final temporary private only after the first pass.
                    stmt.start = out.pop().start
                _lazy_upvalue_index_store(folder, out, stmt)
                _upvalue_key_store(folder, out, stmt)
                _upvalue_store_guard(folder, out, stmt)
                _late_field_guard(folder, out, stmt)
                _indexed_record_store(folder, out, stmt)
                _indexed_assignment(folder, out, stmt)
                _saved_index_receiver(folder, out, stmt)
                _method_field_store(folder, out, stmt)
                if _field_expression(folder, out, stmt):
                    continue
                _record(folder, out, stmt)
                if folder.jit:
                    # Finishing an array can expose the reservation
                    # for it in a still-private parent TDUP.
                    if folder.reserved_keys and folder._reserved_field(out, stmt):
                        continue
                    if _jit_record(folder, out, stmt):
                        continue
                    _jit_argument(folder, out, stmt)
                    jit_boolean_return(folder, out, stmt)
                else:
                    _delayed_list(folder, out, stmt)
                    _delayed_open_list(folder, out, stmt)
                    if not _list(folder, out, stmt) and stmt.pc in folder.fixed_offsets:
                        folder.mixed_batch(out, stmt)
        out.append(stmt)
    assignments(folder, out)
    items[:] = out
    return keep
