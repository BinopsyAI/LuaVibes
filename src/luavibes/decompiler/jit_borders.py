"""Preserve observed table layout when LuaJIT omits capacity from a dump."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ..analysis.ssa import Value
from .ast import Expr, Statement
from .fold import Folder


def _serialized_array_border(folder: Folder, table: Expr) -> Expr:
    """Recreate a sparse TDUP array without unrecorded spare hash slots."""
    p = folder.jit
    pc, width = table.pc, len(table.args)
    if p is None or not 4 <= width <= 32 or width & (width - 1):
        return table
    hint = p.jit_tables.get(pc)
    template = p.templates.get(pc)
    # The stored array stops at one live literal and has no other entries.
    # Start at list slot 2 to avoid moving any evaluated expression.
    if (
        not hint
        or not hint.dump_nil_keys
        or hint.capacity != width + 1
        or not template
        or len(template) != 1
        or type(template[0][0]) is not int
        or template[0][0] != width
        or table.args[0].kind != "reg"
        or table.args[-1].kind != "literal"
    ):
        return table
    nil = Expr("literal", "nil", pc=pc)
    if any(arg != nil for arg in table.args[1:-1]):
        return table
    # A direct write beyond the template may rehash differently when the
    # source compiler leaves spare hash storage. Require both next slots
    # to be written through this allocation before considering a rewrite.
    ssa = folder.ssa
    code = ssa.cfg.code
    reg = code[pc].a
    value = ssa.writes[pc].get(reg)
    if value is None:
        return table
    grows = set()
    for use in ssa.uses.get(value, ()):
        op = code[use]
        if op.name == "SETTABLE" and op.a == reg and op.b >= op.rk_base:
            key = p.constants[op.b - op.rk_base]
            if type(key) is int and key in (width + 1, width + 2):
                grows.add(key)
    if len(grows) != 2:
        return table
    # Dense numeric insertion grows LuaJIT's array to a power of two,
    # plus slot zero. The keyed clears happen inside that allocation at
    # compile time, creating neither stores nor spare hash entries.
    fills = (Expr("literal", "false", pc=pc),) * (width - 2)
    clears = tuple(Expr("pair", args=(Expr("literal", str(i)), nil)) for i in range(2, width))
    return replace(table, args=(table.args[0], *fills, table.args[-1], *clears))


def _sparse_template(folder: Folder, table: Expr) -> bool:
    jit = folder.jit
    if jit is None:
        return False
    hint = jit.jit_tables.get(table.pc)
    template = jit.templates.get(table.pc)
    # The two literal array entries fix the serialized capacity at four,
    # including slot zero. Later fields can reserve extra space in source.
    return bool(
        hint
        and hint.capacity == 4
        and template
        and len(template) == 2
        and all(
            type(key) is int and key == slot and value is not None
            for (key, value), slot in zip(template, (1, 3), strict=True)
        )
        and len(table.args) >= 4
        and table.args[0].kind == table.args[2].kind == "literal"
    )


def _ordered_slot_stores(folder: Folder, table: Expr, slots: tuple[int, ...], limit: int) -> bool:
    jit = folder.jit
    code = folder.ssa.cfg.code
    if jit is None or not 0 <= table.pc < limit <= len(code):
        return False
    reg = code[table.pc].a
    previous = table.pc
    for slot in slots:
        span = table.args[slot - 1].span
        if span is None or not previous < span[1] < limit:
            return False
        store = code[span[1]]
        if (
            (store.name, store.a) != ("SETTABLE", reg)
            or store.b < store.rk_base
            or jit.constants[store.b - store.rk_base] != slot
        ):
            return False
        previous = span[1]
    return True


def _trimmed_gap(folder: Folder, table: Expr) -> int:
    """Count erased nils between one dynamic first slot and an open tail."""
    jit = folder.jit
    fields = table.args
    if (
        not jit
        or jit.templates.get(table.pc) != []
        or jit.jit_tables[table.pc].capacity
        or not 3 <= len(fields) <= 2048
        or fields[0].kind in ("pair", "literal")
        or fields[0].expand
        or any(f.kind != "literal" or f.text != "nil" or f.pc != table.pc for f in fields[1:-1])
    ):
        return 0
    last = fields[-1]
    if not last.expand or last.kind not in ("call", "method", "vararg") or not last.span:
        return 0
    pc = last.span[1]
    code = folder.ssa.cfg.code
    if (
        not table.pc < pc < len(code)
        or jit.list_offsets.get(pc) != len(fields) - 1
        or (code[pc].name, code[pc].a, code[pc].b) != ("SETLIST", code[table.pc].a, 0)
        or not _ordered_slot_stores(folder, table, (1,), pc)
    ):
        return 0
    return len(fields) - 2


def trimmed_open_lists(
    folder: Folder, items: list[Statement], helper: Callable[[], str] | None
) -> dict[int, int]:
    """Locate TSETM gaps and optionally defer their padding until the call returns."""
    jit = folder.jit
    gaps: dict[int, int] = {}
    if not jit or not jit.list_offsets or not jit.templates:
        return gaps
    for top in items:
        for stmt in top.walk():
            rhs = []
            for expr in stmt.rhs:
                for node in expr.walk():
                    if node.kind != "table" or not (width := _trimmed_gap(folder, node)):
                        continue
                    gaps[node.pc] = width
                    if helper is not None:
                        first, tail = node.args[0], node.args[-1]
                        padded = Expr(
                            "call",
                            args=(Expr("name", helper()), Expr("literal", str(width)), tail),
                            pc=tail.pc,
                            span=tail.span,
                            expand=True,
                        )
                        expr = expr.substitute(node, replace(node, args=(first, padded)))
                rhs.append(expr)
            stmt.rhs = tuple(rhs)
    return gaps


def _open_template_border(folder: Folder, table: Expr) -> Expr:
    """Preserve the border of a sparse dumped template with an open list tail."""
    jit = folder.jit
    fields = table.args
    if (
        jit is None
        or len(fields) not in (6, 7)
        or any(field.kind == "pair" or field.expand for field in fields[:-1])
        or not fields[-1].expand
        or fields[-1].kind not in ("call", "method", "vararg")
        or fields[-1].span is None
    ):
        return table
    code = folder.ssa.cfg.code
    tail = fields[-1].span[1]
    if not 0 <= table.pc < tail < len(code):
        return table
    flush = code[tail]
    fixed = len(fields) - 1
    if (
        (flush.name, flush.a, flush.b) != ("SETLIST", code[table.pc].a, 0)
        or jit.list_offsets.get(tail) != fixed
        or not _ordered_slot_stores(folder, table, (2, *range(4, fixed + 1)), tail)
    ):
        return table
    # With five or six fixed fields, reserving slot five grows the resident
    # array like the dumped template. Put the reservation *before* the value
    # it prepares. It emits no store and keeps the final expression open.
    reserve = Expr("pair", args=(Expr("literal", "5"), Expr("literal", "nil")))
    return replace(table, args=(*fields[:4], reserve, *fields[4:]))


def _closed_template_border(folder: Folder, table: Expr) -> Expr:
    """Keep closed dynamic fields outside the template's array reservation."""
    fields = table.args
    if (
        table.span is None
        or any(field.kind == "pair" or field.expand for field in fields)
        or any(field.kind == "literal" for field in fields[3:])
        or not _ordered_slot_stores(
            folder, table, (2, *range(4, len(fields) + 1)), table.span[1] + 1
        )
    ):
        return table
    # The first three list fields reserve the serialized capacity. Numeric
    # keys with dynamic values emit the same stores without reserving space
    # in the template, and keyed fields keep calls and varargs single-valued.
    indexed = tuple(
        Expr("pair", args=(Expr("literal", str(slot)), field), span=field.span)
        for slot, field in enumerate(fields[3:], 4)
    )
    return replace(table, args=(*fields[:3], *indexed))


def preserve_sparse_tables(
    folder: Folder, items: list[Statement]
) -> tuple[set[int], set[int], set[int]]:
    """Restore witnessed table allocation details after constructor folding."""
    changed: set[int] = set()
    open_tail: set[int] = set()
    closed_tail: set[int] = set()
    if folder.jit is None:
        return changed, open_tail, closed_tail
    for item in items:
        for stmt in item.walk():
            if stmt.kind == "assign" and len(stmt.rhs) == 1 and stmt.rhs[0].kind == "table":
                table = stmt.rhs[0]
                fixed = _serialized_array_border(folder, table)
                if fixed is not table:
                    stmt.rhs = (fixed,)
                    changed.add(table.pc)
            rhs = []
            for expr in stmt.rhs:
                for node in expr.walk():
                    if node.kind != "table" or not _sparse_template(folder, node):
                        continue
                    if node.args[-1].expand:
                        fixed = _open_template_border(folder, node)
                        tags = open_tail
                    else:
                        fixed = _closed_template_border(folder, node)
                        tags = closed_tail
                    if fixed is not node:
                        expr = expr.substitute(node, fixed)
                        tags.add(node.pc)
                rhs.append(expr)
            stmt.rhs = tuple(rhs)
    return changed, open_tail, closed_tail


def _ordered_writes(folder: Folder, stmt: Statement, observed: set[Value]) -> list[Statement]:
    """Keep unreserved string keys out of a constructor when pairs can see them."""
    p = folder.jit
    ssa = folder.ssa
    if (
        p is None
        or stmt.kind != "assign"
        or not stmt.local
        or stmt.readonly
        or not 0 <= stmt.start == stmt.pc
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or (dst := stmt.lhs[0]).kind != "reg"
        or (table := stmt.rhs[0]).kind != "table"
        or table.pc != stmt.pc
        or len(table.args) < 2
        or (hint := p.jit_tables.get(stmt.pc)) is None
        or not hint.dump_nil_keys
        or hint.capacity
        or hint.hash_bits
        or p.templates.get(stmt.pc) != []
        or (owner := ssa.writes[stmt.pc].get(dst.reg)) not in observed
    ):
        return []
    # The source parser reserves every named key before the first store.
    # An early revision-1 writer omitted all of these nil reservations.
    # Split a contiguous run only if its values cannot see the new local.
    last = stmt.pc
    stores = []
    for field in table.args:
        if field.kind != "pair" or not field.text or len(field.args) != 1:
            return []
        value = field.args[0]
        if (
            value.span != (last + 1, field.pc - 1)
            or not last + 1 < field.pc <= stmt.last
            or (op := ssa.cfg.code[field.pc]).name != "SETTABLE"
            or op.a != dst.reg
            or op.b < op.rk_base
            or p.constants[op.b - op.rk_base] != field.text.encode()
            or ssa.reads[field.pc].get(dst.reg) != owner
            or any(
                part.kind in ("function", "wrapped", "capture") or part.text == dst.text
                for part in value.walk()
            )
        ):
            return []
        target = Expr("field", field.text, (dst,))
        stores.append(Statement("assign", field.pc, (target,), (value,), start=last + 1))
        last = field.pc
    if last != stmt.last:
        return []
    # {nil} retains TDUP. An empty constructor would emit TNEW instead.
    empty = replace(table, args=(Expr("literal", "nil", pc=stmt.pc),))
    return [replace(stmt, rhs=(empty,), last=stmt.pc), *stores]


def preserve_iterated_hashes(folder: Folder, items: list[Statement]) -> set[int]:
    """Require an actual iterator over this definition, not later register reuse."""
    p = folder.jit
    if p is None or not any(not fields for fields in p.templates.values()):
        return set()
    blocks = [items]
    observed: set[Value] = set()
    for block in blocks:
        for stmt in block:
            blocks.extend(arm for arm in (stmt.body, stmt.other) if arm)
            if stmt.kind != "forin" or len(stmt.rhs) != 1:
                continue
            call = stmt.rhs[0]
            if call.kind != "call" or len(call.args) != 2:
                continue
            gen, ref = call.args
            if (
                gen.kind == "name"
                and gen.text == "pairs"
                and ref.kind == "reg"
                and ref.pc >= 0
                and (owner := folder.ssa.reads[ref.pc].get(ref.reg)) is not None
            ):
                observed.add(owner)
    changed: set[int] = set()
    if observed:
        for block in blocks:
            out = []
            for stmt in block:
                if writes := _ordered_writes(folder, stmt, observed):
                    out.extend(writes)
                    changed.add(stmt.pc)
                else:
                    out.append(stmt)
            block[:] = out
    return changed
