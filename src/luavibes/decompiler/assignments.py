"""Reconstruct parallel assignments from a private run of saved operands."""

from __future__ import annotations

from dataclasses import replace

from .ast import Expr, Statement
from .fold import Folder, _single_value


def _copy(folder: Folder, stmt: Statement, base: int, source: int) -> bool:
    if (
        stmt.kind != "assign"
        or stmt.local
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.start != stmt.pc
        or stmt.last != stmt.pc
        or stmt.pc < 0
        or stmt.pc in folder.targets
    ):
        return False
    left, right = stmt.lhs[0], stmt.rhs[0]
    op = folder.ssa.cfg.code[stmt.pc]
    return (
        op.name == "MOVE"
        and left.kind == right.kind == "reg"
        and 0 <= left.reg == op.a < base
        and op.b == right.reg == source
        and "[" not in left.text
        and "[" not in right.text
    )


def _private(folder: Folder, source: Statement, slot: Expr, read: Expr) -> bool:
    return (
        slot.reg == read.reg
        and slot.text == read.text
        and slot.text not in folder.local_names
        and slot.text not in folder.captured
        and (source.pc, read.pc) not in folder.guidance.retain
        and folder._single_use(source, slot.reg, read)
    )


def _parallel(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Rejoin saved values, the final expression and descending MOVE stores.

    For x,y,z = a,b,c the compiler can put c straight into z, then
    copy b and a down from two consecutive temporaries. The last MOVE
    identifies the first temporary and the first destination.
    """
    if not out or stmt.pc < 0 or stmt.kind != "assign":
        return
    code = folder.ssa.cfg.code
    base = code[stmt.pc].b
    if not _copy(folder, stmt, base, base):
        return
    if stmt.pc + 1 < len(code):
        following = code[stmt.pc + 1]
        if following.name == "MOVE" and following.a < following.b == base - 1:
            # Wait for the last copy so the prefix is never split.
            return
        if folder.starts_above(base, following.pc):
            # The next expression still reserves the saved slots. A
            # stripped local can have just one read and remain in scope.
            return
    copies = [stmt]
    at = len(out)
    while at and _copy(folder, out[at - 1], base, base + len(copies)):
        if out[at - 1].pc + 1 != copies[-1].pc:
            return
        at -= 1
        copies.append(out[at])
    if not at:
        return
    end = out[at - 1]
    if (
        end.pc < 0
        or end.kind != "assign"
        or end.local
        or not end.lhs
        or len(end.rhs) != 1
        or end.last + 1 != copies[-1].pc
    ):
        return
    n = len(copies)
    targets = [s.lhs[0] for s in copies]
    tail: tuple[Expr, ...] = ()
    op = code[end.pc]
    if op.name == "LOADNIL" and end.lhs[0].reg >= base:
        # Several missing results are initialized together above the
        # destinations. The last written expression stays single-valued.
        n -= len(end.lhs)
        if n < 1 or not all(
            _private(folder, end, v, copy.rhs[0])
            for v, copy in zip(end.lhs, copies[n:], strict=True)
        ):
            return
    else:
        targets.extend(end.lhs)
        if len(end.lhs) > 1:
            # The lifter already verified the reverse copies for this
            # final call. Its open result count must be preserved.
            if (
                op.name not in ("CALL", "VARARG")
                or op.a != base + n
                or end.last != op.pc + len(end.lhs)
                or not end.rhs[0].expand
            ):
                return
            tail = end.rhs
        elif (
            op.name == "MOVE"
            and op.b == base + n
            and end.start + 1 == end.pc
            and (
                code[end.start].name == "LOADNIL"
                or (folder.jit and code[end.start].name == "LOADK")
            )
            and code[end.start].a == op.b
            and end.rhs[0].kind == "literal"
            and end.rhs[0].text == "nil"
        ):
            # One omitted result has already folded into its destination.
            pass
        else:
            tail = (_single_value(end),)
    if at <= n or any(v.kind != "reg" or not 0 <= v.reg < base or "[" in v.text for v in targets):
        return
    first = at - n - 1
    if first_write.get(base) != first:
        # A previously bound name in this block occupies the slot
        # even if that older SSA value has no remaining readers.
        return
    prefix = out[first : at - 1]
    start = prefix[0].start
    if start < 0 or folder.ssa.cfg.owner[start] != folder.ssa.cfg.owner[stmt.pc]:
        return
    # Intermediate values must have no other readers and no outside
    # edges. Reject a recurrence through an earlier saved operand.
    cursor = start
    values = []
    for part, copy in zip(prefix, copies[:n], strict=True):
        if (
            part.start != cursor
            or part.kind != "assign"
            or part.local
            or len(part.lhs) != 1
            or len(part.rhs) != 1
            or part.lhs[0].kind != "reg"
            or not _private(folder, part, part.lhs[0], copy.rhs[0])
        ):
            return
        values.append(_single_value(part))
        cursor = part.last + 1
    if cursor != end.start or any(e.reg >= base for v in (*values, *tail) for e in v.walk()):
        return
    if any(
        v.text in folder.names.scopes and folder.names.scopes[v.text][0] > start for v in targets
    ):
        return
    stmt.lhs, stmt.rhs = tuple(targets), (*values, *tail)
    stmt.start = start
    for previous in out[first:]:
        for slot in previous.lhs:
            if first_write.get(slot.reg, -1) >= first:
                del first_write[slot.reg]
    del out[first:]


def _field_stores(
    folder: Folder, out: list[Statement], stmt: Statement, first_write: dict[int, int]
) -> None:
    """Recover two stores committed right to left after saving their addresses."""
    if (
        not folder.infer_order
        or len(out) < 3
        or stmt.pc < 0
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.lhs[0].kind != "field"
        or stmt.start != stmt.pc
        or stmt.rhs[0].kind != "reg"
    ):
        return
    left, ref = stmt.lhs[0], stmt.rhs[0]
    base = left.args[0]
    other = out[-1]
    cfg = folder.ssa.cfg
    if (
        base.kind != "reg"
        or not 0 <= base.reg < ref.reg
        or cfg.code[stmt.pc].name not in ("SETFIELD", "SETTABLE")
        or other.kind not in ("assign", "definition")
        or other.local
        or len(other.lhs) != 1
        or len(other.rhs) != 1
        or other.pc != stmt.pc - 1
        or other.last != other.pc
    ):
        return
    right = other.lhs[0]
    if (
        right.kind == "field"
        and right.args[0].kind == "reg"
        and right.args[0].text == base.text
        and right.args[0].reg == base.reg
        and base.text not in folder.captured
        and cfg.code[other.pc].name in ("SETTABLE", "SETFIELD")
        and ref.reg in folder.first_capture
        and not folder.observed(ref, stmt.pc)
        and stmt.pc + 1 < len(cfg.code)
        and ref.reg in folder.ssa.writes[stmt.pc + 1]
        and ref.reg not in folder.ssa.reads[stmt.pc + 1]
    ):
        # Both stores use a stable local. The saved first value must
        # be released before the next binding captures the same slot.
        source = out[-2]
        if (
            source.kind == "assign"
            and not source.local
            and source.start >= 0
            and len(source.lhs) == len(source.rhs) == 1
            and source.last + 1 == other.start
            and source.lhs[0].text not in folder.local_names
            and source.lhs[0].text == ref.text
            and source.lhs[0].reg == ref.reg
            and first_write.get(ref.reg) == len(out) - 2
            and cfg.owner[source.start] == cfg.owner[stmt.pc]
            and (source.pc, stmt.pc) not in folder.guidance.retain
            and folder._single_use(source, ref.reg, ref)
            and all(n.reg < ref.reg for e in (*source.rhs, *other.rhs) for n in e.walk())
        ):
            stmt.lhs = (left, right)
            stmt.rhs = (_single_value(source), _single_value(other))
            stmt.start = source.start
            del first_write[ref.reg]
            del out[-2:]
        return
    addresses = [base]
    if right.kind == "field" and cfg.code[other.pc].name in ("SETTABLE", "SETFIELD"):
        addresses.append(right.args[0])
    elif right.kind != "name" or cfg.code[other.pc].name not in ("SETGLOBAL", "SETTABUP"):
        return
    if base.reg + len(addresses) != ref.reg:
        return
    refs = [*addresses, ref]
    last = other.rhs[0]
    if last.kind == "reg":
        if last.reg != ref.reg + 1:
            return
        refs.append(last)
    first = len(out) - len(refs) - 1
    if first < 0 or first_write.get(base.reg) != first:
        return
    parts = out[first:-1]
    start = cursor = parts[0].start
    if start < 0 or cfg.owner[start] != cfg.owner[stmt.pc]:
        return
    for i, (part, use) in enumerate(zip(parts, refs, strict=True)):
        if (
            part.kind != "assign"
            or part.local
            or len(part.lhs) != 1
            or len(part.rhs) != 1
            or part.start != cursor
            or part.lhs[0].kind != "reg"
            or use.kind != "reg"
            or use.reg != base.reg + i
            or not _private(folder, part, part.lhs[0], use)
            or (
                i < len(addresses)
                and part.rhs[0].kind not in ("name", "field", "index", "call", "method")
            )
        ):
            return
        cursor = part.last + 1
    if cursor != other.start:
        return
    # The first key must have been interned before the next address
    # or one of the RHS constants, despite its store being the last.
    rhs = parts[len(addresses)]
    segment = replace(parts[1], last=other.pc)
    if (
        folder._field_order(segment, stmt) != "key"
        and folder._field_order(replace(segment, last=segment.start), stmt) != "key"
    ):
        return
    tail = _single_value(parts[-1]) if last.kind == "reg" else _single_value(other)
    if any(node.reg >= base.reg for x in [*(p.rhs[0] for p in parts), tail] for node in x.walk()):
        return
    left = replace(left, args=(_single_value(parts[0]),))
    if len(addresses) == 2:
        right = replace(right, args=(_single_value(parts[1]),))
    stmt.lhs = (left, right)
    stmt.rhs = (_single_value(rhs), tail)
    stmt.start = start
    for part in parts:
        reg = part.lhs[0].reg
        if first_write.get(reg, -1) >= first:
            del first_write[reg]
    del out[first:]


def assignments(folder: Folder, items: list[Statement]) -> None:
    """Track bindings in this lexical block while consuming private copies."""
    first_write: dict[int, int] = {}
    out: list[Statement] = []
    for stmt in items:
        if stmt.kind == "assign":
            _field_stores(folder, out, stmt, first_write)
            _parallel(folder, out, stmt, first_write)
            for slot in stmt.lhs:
                if slot.kind == "reg":
                    first_write.setdefault(slot.reg, len(out))
        out.append(stmt)
    items[:] = out
