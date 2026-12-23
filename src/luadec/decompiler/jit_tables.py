"""Reconcile LuaJIT template fields, individual stores and an open TSETM tail."""

from __future__ import annotations

from dataclasses import replace

from ..analysis import SSA
from ..chunk.prototype import Prototype
from .ast import Expr


def initialized_keys(p: Prototype, ssa: SSA, pc: int) -> set[bytes]:
    """Find reserved hash slots filled before the fresh table is observed."""
    cfg = ssa.cfg
    reg = cfg.code[pc].a
    value = ssa.writes[pc].get(reg)
    keys: set[bytes] = set()
    if value is None:
        return keys
    for use in sorted(ssa.uses.get(value, ())):
        store = cfg.code[use]
        if (
            cfg.owner[use] != cfg.owner[pc]
            or use <= pc
            or store.name != "SETTABLE"
            or store.a != reg
            or store.b == reg
            or store.c == reg
        ):
            break
        if store.b >= store.rk_base:
            key = p.constants[store.b - store.rk_base]
            if isinstance(key, bytes):
                keys.add(key)
    return keys


def place_constants(p: Prototype, pc: int, table: Expr) -> Expr:
    """Place named template literals after an earlier object in the GC pool."""
    hint = p.jit_tables.get(pc)
    if hint is None or hint.previous_object_pc <= p.native_pcs[pc]:
        return table
    fields = table.args
    for i, item in enumerate(fields):
        if (
            item.kind == "pair"
            and item.pc >= 0
            and p.native_pcs[item.pc] >= hint.previous_object_pc
        ):
            # Move only literal fields of the unobserved template. Every
            # computed field keeps its position relative to every other one.
            before, constants = [], []
            for field in fields[:i]:
                if field.kind == "pair" and field.pc < 0 and field.text:
                    constants.append(field)
                else:
                    before.append(field)
            if constants:
                return replace(table, args=(*before, item, *constants, *fields[i + 1 :]))
            break
    return table


def positional(table: Expr, *, offset: int | None = None, capacity: int = 0) -> Expr | None:
    """Return a constructor with exactly 'offset' list fields before an open tail.

    The compiler puts constants in TDUP independently of source order. Keep
    dynamic stores in bytecode order and move only template literals. Without
    TSETM, require a dense sequence and evidence of array storage.
    """
    fields = table.args
    if fields and fields[-1].expand:
        return None
    if offset is not None and offset == sum(f.kind != "pair" for f in fields):
        return table
    if offset is not None and not 0 <= offset <= len(fields) + 32:
        # A sparse bias in a TSETM operand is not a request to print billions
        # of nils. Leave the isolated flush to the ordinary helper.
        return None
    numbered: dict[int, Expr] = {}
    ordered: list[tuple[int, Expr]] = []
    implicit = 0
    for field in fields:
        if field.kind != "pair":
            implicit += 1
            index, item = implicit, field
            if offset is not None and index > offset:
                pair = Expr("pair", args=(Expr("literal", str(index)), item))
                ordered.append((0, pair))
                continue
        elif field.text or (field.args[0].kind == "literal" and field.args[0].text.startswith('"')):
            ordered.append((0, field))
            continue
        else:
            key, item = field.args
            if key.kind != "literal" or not key.text.isdecimal() or len(key.text) > 10:
                return None
            index = int(key.text)
            if index == 0 or (offset is not None and index > offset):
                ordered.append((0, field))
                continue
        if index in numbered or item.expand:
            return None
        numbered[index] = item
        if field.kind != "pair" or field.pc >= 0:
            ordered.append((index, field))
    if offset is None:
        if not numbered or len(numbered) == implicit or (not capacity and not implicit):
            return None
        offset = len(numbered)
        if max(numbered) != offset or (
            capacity and capacity not in (offset + 1, min(2047, max(3, offset + 1)))
        ):
            return None
    result: list[Expr] = []
    next_index = 1
    nil = Expr("literal", "nil")
    for index, field in ordered:
        if not index:
            result.append(field)
            continue
        if index < next_index:
            # Two dynamic keys arrive out of order. Never exchange evaluations.
            return None
        while next_index <= index:
            result.append(numbered.get(next_index, nil))
            next_index += 1
    result.extend(numbered.get(i, nil) for i in range(next_index, offset + 1))
    return replace(table, args=tuple(result))
