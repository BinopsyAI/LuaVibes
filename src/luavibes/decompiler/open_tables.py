"""Preserve evaluations separated by statements in open list constructors."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ..analysis import Value
from .ast import Expr, Statement
from .jit_tables import open_constructor

if TYPE_CHECKING:
    from .fold import Folder


def _key(field: Expr) -> str | None:
    if field.text:
        return f'"{field.text}"'
    key = field.args[0]
    return key.text if key.kind == "literal" else None


def _stores(
    folder: Folder, pending: list[Statement], init: Statement, owner: Value, stop: int
) -> dict[int, Expr] | None:
    """Identify every use of the fresh allocation before the expanding store."""
    base = init.lhs[0]
    reg = base.reg
    ssa = folder.ssa
    cfg = ssa.cfg
    uses = {pc for pc in ssa.uses[owner] if pc < stop}
    for pc in uses:
        op = cfg.code[pc]
        if (
            op.name != "SETTABLE"
            or op.a != reg
            or reg in (op.b, op.c)
            or not cfg.dominates(cfg.owner[pc], cfg.owner[stop])
        ):
            return None
    remaining = {pc for pc in uses if pc > init.last or (pc, reg) not in folder.consumed}
    stores: dict[int, Expr] = {}
    for i, stmt in enumerate(pending):
        if stmt.pc not in remaining:
            if any(reg in part.regs() for part in stmt.walk()):
                return None
            continue
        if stmt.kind != "assign" or len(stmt.lhs) != 1 or len(stmt.rhs) != 1:
            return None
        left = stmt.lhs[0]
        if (
            left.kind not in ("field", "index")
            or left.args[0].kind != "reg"
            or (left.args[0].reg, left.args[0].text) != (reg, base.text)
            or (left.kind == "index" and left.args[1].kind != "literal")
            or ssa.reads[stmt.pc].get(reg) != owner
        ):
            return None
        value = replace(stmt.rhs[0], expand=False, span=(stmt.start, stmt.last))
        pair = Expr(
            "pair",
            left.text if left.kind == "field" else "",
            (*left.args[1:], value),
            pc=stmt.pc,
        )
        key = _key(pair)
        if folder.jit and key and key.startswith('"'):
            if key not in folder.reserved_keys.get(init.pc, {}):
                return None
        stores[i] = pair
        remaining.remove(stmt.pc)
    return None if remaining else stores


def _prefix(
    folder: Folder, init: Statement, stores: dict[int, Expr], flush: Statement, offset: int
) -> list[Expr] | None:
    """Recover the ordered fields preceding the final list fill."""
    table = init.rhs[0]
    args = flush.rhs[0].args
    # TDUP can reserve a nil slot for a later named store. Replace only
    # those placeholders, retaining all the other template fields.
    reservations = folder.reserved_keys.get(init.pc, {})
    replaced = {_key(field) for field in stores.values()} & reservations.keys()
    fields = [
        field
        for field in table.args
        if not (
            field.kind == "pair"
            and field.pc < 0
            and field.args[-1] == Expr("literal", "nil")
            and _key(field) in replaced
        )
    ]
    fields.extend(stores.values())
    if any(node.reg == args[1].reg for item in (*fields, *args[3:]) for node in item.walk()):
        return None

    # SETLIST carries its fixed values in registers, so no indexed
    # writes may precede it. TSETM supplies the exact prefix width,
    # including nils that the template writer omitted.
    width = 0
    for field in fields:
        if field.kind == "pair":
            key = _key(field)
            if key is None:
                return None
            if key.startswith('"'):
                continue
            if not key.isdecimal() or len(key) > 10 or not width < int(key) <= offset:
                return None
            width = int(key)
        else:
            width += 1
    if width > offset:
        return None
    result = open_constructor(table, fields, args[-1], offset)
    return list(result.args[:-1]) if result else None


def stage_fields(
    folder: Folder,
    output: list[Statement],
    at: int,
    flush: Statement,
    owner: Value,
    offset: int,
) -> bool:
    """Save earlier field values, leaving intervening calls and branches in place.

    A final call can return zero results or a list containing nils. The
    constructor syntax preserves that list without a global helper.
    """
    init, pending = output[at], output[at + 1 :]
    if not pending:
        return False
    stores = _stores(folder, pending, init, owner, flush.pc)
    if stores is None:
        return False
    fields = _prefix(folder, init, stores, flush, offset)
    if fields is None:
        return False

    # A contiguous suffix of stores still belongs in the literal. Earlier
    # values must be evaluated before the next unrelated statement.
    positions = {_key(field): i for i, field in stores.items()}
    split = len(pending)
    while split - 1 in stores:
        split -= 1
    save = []
    index = 0
    for i, field in enumerate(fields):
        if field.kind == "pair":
            key, value = _key(field), field.args[-1]
        else:
            index += 1
            key, value = str(index), field
        pos = positions.get(key, -1)
        if split and pos < split and value.kind != "literal":
            save.append((i, pos, value))
    slots = folder.names.save_fields(len(save), init.pc, flush.pc)
    if slots is None:
        return False
    before: list[Statement] = []
    saved: dict[int, Statement] = {}
    for name, (i, pos, value) in zip(slots, save, strict=True):
        field = fields[i]
        if pos < 0:
            pcs = [n for x in field.walk() for n in (x.span or (x.pc,)) if n >= 0]
            pc = max(pcs, default=init.pc)
            ref = Expr("reg", name, pc=pc)
            before.append(Statement("assign", pc, (ref,), (value,), start=min(pcs, default=pc)))
        else:
            ref = Expr("reg", name, pc=pending[pos].pc)
            saved[pos] = replace(pending[pos], lhs=(ref,), rhs=(value,))
        # The snapshot now owns the producer range. Retain the store
        # itself on the corresponding line of a wrapped constructor.
        fields[i] = (
            replace(field, args=(*field.args[:-1], ref), span=None) if field.kind == "pair" else ref
        )

    related = list(range(init.pc, init.last + 1))
    for i, stmt in enumerate(pending[:split]):
        if i in saved:
            before.append(saved[i])
        elif i in stores:
            related.extend(range(stmt.start, stmt.last + 1))
        else:
            before.append(stmt)
    if split < len(pending):
        flush.start = pending[split].start
    folder.delayed_tables[init.pc] = tuple(related)
    # Keep the native list fill on a wrapped final field as well as
    # the assignment. The producer may be either a call or a vararg.
    args = flush.rhs[0].args
    tail = args[-1]
    first = tail.span[0] if tail.span else tail.pc
    if 0 <= first <= flush.pc:
        tail = replace(tail, span=(first, flush.last))
    flush.kind, flush.lhs = "assign", init.lhs
    flush.rhs = (replace(init.rhs[0], args=(*fields, *args[3:-1], tail)),)
    output[at:] = before
    return True
