"""Recover register windows that were split by a value-producing branch."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from .ast import Expr, Statement
from .fold import Folder, _before, _key, _single_value


def _binding(stmt: Statement) -> bool:
    return (
        stmt.kind == "assign"
        and not stmt.local
        and len(stmt.lhs) == len(stmt.rhs) == 1
        and stmt.lhs[0].kind == "reg"
        and stmt.lhs[0].reg >= 0
    )


def _private_value(
    folder: Folder, part: Statement, ref: Expr, end: int, *, paired: bool = False
) -> bool:
    """Require a unique definition, or a closed join whose only reader is ref."""
    slot = part.lhs[0]
    if (
        ref.kind != "reg"
        or ref.pc < 0
        or (slot.reg, slot.text) != (ref.reg, ref.text)
        or part.last + 1 != end
        or slot.text in folder.local_names
        or folder.observed(ref, ref.pc)
        or (part.pc, ref.pc) in folder.guidance.retain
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
    return (
        value.kind == "bin"
        and value.text in ("and", "or", "==", "~=", "<", "<=", ">", ">=")
        and ssa.reads[ref.pc].get(ref.reg) == phi.value
        and ssa.uses.get(phi.value) == [ref.pc]
        and all(part.start < ssa.cfg.blocks[b].stop <= end for b in phi.incoming)
    )


def _operands(folder: Folder, out: list[Statement], stmt: Statement) -> None:
    """Rejoin a contiguous prefix in the order the compiler evaluated it."""
    if (
        not out
        or not _binding(out[-1])
        or stmt.kind not in ("assign", "call", "return")
        or not stmt.rhs
        or (stmt.kind == "assign" and not _binding(stmt))
        or stmt.pc in folder.open_offsets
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
    base = op.b if op.name == "MOVE" else op.a
    order = {id(e): i for i, e in enumerate(root.walk())}
    refs = {e.reg: e for e in root.walk() if e.kind == "reg"}
    counts = Counter(e.reg for e in root.walk() if e.reg >= 0)
    end = stmt.start
    previous = len(order)
    args: list[tuple[Expr, Statement]] = []
    needed = False
    for part in reversed(out):
        if not _binding(part):
            break
        reg = part.lhs[0].reg
        ref = refs.get(reg)
        value = part.rhs[0]
        paired = (
            op.name == "TESTSET"
            and op.b == reg
            and ref is not None
            and ref.pc == stmt.pc
            and reg > op.a
            and value.kind in ("name", "index", "field", "call", "method")
            and stmt.last + 1 < len(folder.ssa.writes)
            and reg in folder.ssa.writes[stmt.last + 1]
        )
        if (
            ref is None
            or reg < base
            or counts[reg] != 1
            or order[id(ref)] >= previous
            or not _private_value(folder, part, ref, end, paired=paired)
            or folder.ssa.cfg.code[ref.pc].name == "MOVE"
            or (value.kind == "reg" and value.text in folder.captured)
            or not _before(root, ref, folder.captured, folder.delayed_method)
        ):
            break
        needed |= paired or reg in folder.ssa.phis.get(end, {}) or value.kind == "table"
        args.append((ref, part))
        previous, end = order[id(ref)], part.start
    if not needed:
        return
    # Check the entire window before making substitutions. A nested call
    # has its own PC and can share a slot with the result of the outer call.
    for ref, part in args:
        root = root.substitute(ref, _single_value(part))
    stmt.start, stmt.rhs = end, root.args
    del out[-len(args) :]


def _record(folder: Folder, out: list[Statement], store: Statement) -> None:
    """A comparison or short circuit can finish a named constructor field."""
    if (
        folder.jit
        or not out
        or not _binding(out[-1])
        or store.kind != "assign"
        or len(store.lhs) != 1
        or len(store.rhs) != 1
        or store.lhs[0].kind != "field"
    ):
        return
    init = out[-1]
    reg = init.lhs[0].reg
    base = store.lhs[0].args[0]
    cfg = folder.ssa.cfg
    alloc = cfg.code[init.pc]
    owner = folder.ssa.writes[init.pc].get(reg)
    if (
        init.rhs[0].kind != "table"
        or init.last + 1 != store.start
        or alloc.name != "NEWTABLE"
        or not 0 < alloc.c < 16
        or len(init.rhs[0].args) >= alloc.c
        or cfg.code[store.pc].name != "SETTABLE"
        or (base.reg, base.text) != (reg, init.lhs[0].text)
        or not owner
        or folder.ssa.reads[store.pc].get(reg) != owner
        or not folder._private_prefix(init, owner, store.pc)
        or not folder._private_fill(init.pc, store.pc, reg)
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
    if folder.jit or op.name != "SETLIST" or op.c != 1 or not stmt.rhs:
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
    if base.kind != "reg" or base.reg != op.a or folder.observed(base, stmt.pc):
        return False
    owner = folder.ssa.reads[stmt.pc].get(base.reg)
    if not owner:
        return False
    start = folder.ssa.lifetimes[owner][0]
    alloc = folder.ssa.cfg.code[start]
    if alloc.name != "NEWTABLE" or alloc.b != len(fixed) or not 0 < len(fixed) < 16:
        return False
    at = len(out) - 1
    while at >= 0 and out[at].pc > start:
        at -= 1
    if at < 0 or not _binding(out[at]):
        return False
    init = out[at]
    table = init.rhs[0]
    if (
        init.pc != start
        or table.kind != "table"
        or (init.lhs[0].reg, init.lhs[0].text) != (base.reg, base.text)
        or folder.ssa.writes[start].get(base.reg) != owner
        or not folder._private_prefix(init, owner, stmt.pc)
        or not folder._private_fill(start, stmt.pc, base.reg)
        or len(table.args) != alloc.c
        or not all(x.kind == "pair" and (_key(x) or "").startswith('"') for x in table.args)
    ):
        return False
    pending = out[at + 1 :]
    tail: tuple[Expr, ...] = ()
    end = stmt.start
    if not op.b:
        # The final call has its own window above the fixed items. It
        # cannot absorb a prefix that originally ran before a fixed item.
        if not all(e.kind == "reg" and e.pc == stmt.pc for e in fixed):
            return False
        last = replace(stmt, rhs=(stmt.rhs[0].args[-1],))
        folder._open_tail(pending, last)
        end = last.start
        tail = (replace(last.rhs[0], span=(end, stmt.last)),)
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


def _jit_argument(folder: Folder, out: list[Statement], store: Statement) -> None:
    """A TDUP followed by a fixed list store in the argument window of a call."""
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
        or _key(store.lhs[0]) != "1"
    ):
        return
    base = store.lhs[0].args[0]
    reg = base.reg
    call = code[pc + 1]
    if (
        base.kind != "reg"
        or reg < 0
        or folder.observed(base, pc)
        or call.name not in ("CALL", "TAILCALL")
        or call.b < 2
        or call.a + folder.jit.call_gap + call.b - 1 != reg
        or pc + 1 in folder.targets
    ):
        return
    owner = folder.ssa.reads[pc].get(reg)
    if owner is None or folder.ssa.reads[pc + 1].get(reg) != owner:
        return
    start = folder.ssa.lifetimes[owner][0]
    index = len(out) - 1
    if out[index].pc != start:
        index -= 1
    if index < 0 or not _binding(out[index]):
        return
    init = out[index]
    table = init.rhs[0]
    if (
        init.pc != start
        or table.kind != "table"
        or start not in folder.jit.templates
        or (init.lhs[0].reg, init.lhs[0].text) != (reg, base.text)
        or folder.ssa.writes[start].get(reg) != owner
        or not folder._private_prefix(init, owner, pc)
        or not folder._private_fill(start, pc, reg)
        or any(u > pc + 1 for u in folder.ssa.uses[owner])
        or not all(x.kind == "pair" and (_key(x) or "").startswith('"') for x in table.args)
    ):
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
    hint = folder.jit.jit_tables.get(start)
    if not hint or hint.capacity < 2:
        field = Expr("pair", args=(store.lhs[0].args[1], field), pc=pc)
    folder.consumed.add((pc, reg))
    store.lhs = init.lhs
    store.rhs = (replace(table, args=(*table.args, field)),)
    store.pc, store.start = init.pc, init.start
    del out[index:]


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
            helper
            and stmt.kind == "call"
            and stmt.rhs[0].kind == "call"
            and stmt.rhs[0].args[0] == Expr("name", helper)
        ):
            success = _list(folder, out, stmt) or folder._open_table(out, stmt)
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
                    and out[-1].rhs[0].kind == "bin"
                    and folder._direct_name_write(out[-1], stmt, stmt.rhs[0])
                ):
                    joined_value = folder.inline_temporary(out[-1], stmt, stmt.rhs[0])
                    if joined_value is not None:
                        stmt.start = out.pop().start
                        stmt.rhs = (joined_value,)
                _operands(folder, out, stmt)
                _record(folder, out, stmt)
                if folder.jit:
                    _jit_argument(folder, out, stmt)
                else:
                    _list(folder, out, stmt)
        out.append(stmt)
    items[:] = out
    return keep
