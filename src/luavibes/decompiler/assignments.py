"""Reconstruct parallel assignments from a private run of saved operands."""

from __future__ import annotations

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


def assignments(folder: Folder, items: list[Statement]) -> None:
    """Track bindings in this lexical block while consuming private copies."""
    first_write: dict[int, int] = {}
    out: list[Statement] = []
    for stmt in items:
        if stmt.kind == "assign":
            _parallel(folder, out, stmt, first_write)
            for slot in stmt.lhs:
                if slot.kind == "reg":
                    first_write.setdefault(slot.reg, len(out))
        out.append(stmt)
    items[:] = out
