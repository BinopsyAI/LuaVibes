"""Reconcile LuaJIT template fields, individual stores and an open TSETM tail."""

from __future__ import annotations

from dataclasses import replace

from ..analysis import SSA
from ..chunk.prototype import Prototype
from .ast import Expr


def empty_arguments(p: Prototype, ssa: SSA) -> set[int]:
    """Find empty TDUPs used solely for straight-line named argument fields.

    A dump can omit the placeholder hash slots of dynamic fields. A single
    fixed call must consume the fresh table after those writes. Do not
    assume the same for a local table, a computed key or a later mutation.
    """
    result = set()
    code = ssa.cfg.code
    for pc, template in p.templates.items():
        if template:
            continue
        reg = code[pc].a
        value = ssa.writes[pc].get(reg)
        if value is None:
            continue
        uses = ssa.uses.get(value, [])
        if len(uses) < 2 or any(ssa.cfg.owner[k] != ssa.cfg.owner[pc] or k <= pc for k in uses):
            continue
        call = code[uses[-1]]
        start = call.a + 1 + p.call_gap
        if (
            call.name not in ("CALL", "TAILCALL")
            or not start <= reg < start + call.b - 1
            or any(t >= uses[-1] for t in uses[:-1])
        ):
            continue
        if all(
            op.name == "SETTABLE"
            and op.a == reg
            and op.c != reg
            and op.b >= op.rk_base
            and isinstance(p.constants[op.b - op.rk_base], bytes)
            for op in (code[k] for k in uses[:-1])
        ):
            result.add(pc)
    return result


def place_constants(p: Prototype, pc: int, table: Expr, offset: int | None = None) -> Expr:
    """Use pool order to place template constants around runtime stores."""
    hint = p.jit_tables.get(pc)
    if hint is None:
        return table
    fields = table.args
    if hint.previous_object_pc <= p.native_pcs[pc]:
        # A leading nil created the template before the first dynamically
        # computed field. Keep the array in front of that field. A write
        # to the hole must stay keyed, even when it is a write to slot 1.
        size = hint.capacity - 1
        if (
            1 < size <= len(fields) + 32
            and offset in (None, size)
            and hint.next_object_pc > p.native_pcs[pc]
            and all(field.kind == "pair" for field in fields)
        ):
            at = next((i for i, field in enumerate(fields) if field.pc >= 0), len(fields))
            if 0 < at < len(fields) and p.native_pcs[fields[at].pc] > hint.next_object_pc:
                template = positional(replace(table, args=fields[:at]), offset=size)
                if template and template.args[0].text == "nil":
                    return replace(table, args=(*template.args, *fields[at:]))
        return table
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
                if (
                    field.kind == "pair"
                    and field.pc < 0
                    and (
                        field.text
                        or (field.args[0].kind == "literal" and field.args[0].text == "0")
                    )
                ):
                    constants.append(field)
                else:
                    before.append(field)
            if constants:
                return replace(table, args=(*before, item, *constants, *fields[i + 1 :]))
            break
    return table


def positional(
    table: Expr, *, offset: int | None = None, capacity: int = 0, template: bool = False
) -> Expr | None:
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
    # An actual TDUP array bounds the padding independently of any TSETM
    # bias. Keep the expansion bounded even for a very large sparse dump.
    limit = max(len(fields) + 32, min(capacity - 1, 2047))
    if offset is not None and not 0 <= offset <= limit:
        # A sparse bias in a TSETM operand is not a request to print billions
        # of nils. Leave the isolated flush to the ordinary helper.
        return None
    numbered: dict[int, Expr] = {}
    ordered: list[tuple[int, Expr]] = []
    extra: list[Expr] = []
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
                if index > 0 and field.pc < 0 and (index < capacity or extra):
                    # Delay outlying array keys and any following numeric
                    # hash keys together, preserving their insertion order.
                    extra.append(field)
                else:
                    ordered.append((0, field))
                continue
            if (
                offset is not None
                and field.pc >= 0
                and index <= implicit
                and index in numbered
                and numbered[index].kind == "literal"
                and item.kind != "literal"
            ):
                # Keep a runtime overwrite of an earlier template slot
                # explicitly keyed and in its original evaluation order.
                ordered.append((0, field))
                continue
        if index in numbered or item.expand:
            return None
        if field.kind == "pair" and field.pc >= 0:
            # Positional syntax drops the key node, so retain its store
            # alongside the instructions that computed the item.
            first = item.span[0] if item.span else item.pc
            if 0 <= first <= field.pc:
                item = replace(item, span=(first, field.pc))
        numbered[index] = item
        if field.kind != "pair" or field.pc >= 0:
            ordered.append((index, field))
    if offset is None:
        if not numbered or len(numbered) == implicit or (not capacity and not implicit):
            return None
        offset = len(numbered)
        if max(numbered) != offset:
            return None
        if template:
            # The writer trims trailing nils from TDUP. A contiguous
            # sequence of dynamic stores can complete that shortened list.
            if not 1 < capacity <= offset + 1:
                return None
        elif capacity and capacity not in (offset + 1, min(2047, max(3, offset + 1))):
            return None
    result: list[Expr] = []
    next_index = 1
    nil = Expr("literal", "nil", pc=table.pc)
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
    return replace(table, args=(*result, *extra))


def open_constructor(table: Expr, fields: list[Expr], tail: Expr, offset: int) -> Expr | None:
    """Recognize a fixed prefix with a known width before an open tail."""
    count = 0
    keys: set[str] = set()
    slots: set[int] = set()
    for field in fields:
        if field.kind != "pair":
            if field.expand:
                return None
            count += 1
            if field.kind == "literal" and field.pc == table.pc:
                slots.add(count)
            elif count > offset:
                return None
            continue
        if field.text:
            key = f'"{field.text}"'
        elif field.args[0].kind == "literal":
            key = field.args[0].text
        else:
            return None
        if key in keys:
            return None
        keys.add(key)
        if key.isdecimal() and len(key) <= 10:
            index = int(key)
            # Static zero and outlying keys do not advance the list.
            if field.pc < 0 and not 1 <= index <= offset:
                continue
            if index in slots and field.pc >= 0 and field.args[-1].kind != "literal":
                continue
            if not count < index <= offset:
                return None
            count = index
        elif not key.startswith('"'):
            return None
    # The TSETM offset fixes the list width. Gaps between dynamic
    # stores and before the tail can therefore be restored as nils.
    fixed = positional(replace(table, args=tuple(fields)), offset=offset)
    if fixed is None:
        return None
    return replace(fixed, args=(*fixed.args, tail))
