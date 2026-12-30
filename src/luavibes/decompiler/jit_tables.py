"""Reconcile LuaJIT template fields, individual stores and an open TSETM tail."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from ..analysis import SSA
from ..chunk.prototype import Prototype
from ..literals import literal
from .ast import Expr
from .jit_layout import Key, restore_layout, retain_nil_keys


def _numeric_key(field: Expr) -> int | None:
    if field.kind != "pair" or field.text:
        return None
    key = field.args[0]
    if key.kind != "literal" or len(key.text) > 10 or not key.text.isdecimal():
        return None
    return int(key.text)


def _trimmed_template(p: Prototype, pc: int, table: Expr) -> Expr:
    """Restore the shortest list consistent with an empty dumped TDUP."""
    # The dump writer trims trailing nils. TNEW and TDUP still create
    # different storage, even when the dump has no non-nil constants.
    # In particular a table first written at index 2 can have a different
    # length if the compiler creates a hash instead of duplicating TDUP.
    nil = Expr("literal", "nil", pc=pc)
    if not table.args:
        return replace(table, args=(nil,))
    hint = p.jit_tables[pc]
    if table.args[-1].expand:
        if not any(
            f.kind == "literal"
            or (
                f.kind == "pair"
                and (
                    f.text
                    or (
                        f.args[0].kind == "literal"
                        and (f.args[0].text.startswith('"') or f.args[1].kind == "literal")
                    )
                )
            )
            for f in table.args[:-1]
        ):
            # All surviving stores are dynamic. The empty TDUP still
            # needs a constant. A keyed hole leaves the open offset intact.
            width = sum(f.kind != "pair" for f in table.args)
            pair = Expr("pair", args=(Expr("literal", str(width)), nil))
            at = 0
            if hint.previous_object_pc > p.native_pcs[pc]:
                for i, item in enumerate(table.args[:-1], 1):
                    at = i
                    end = item.span[1] if item.span else item.pc
                    if end >= 0 and p.native_pcs[end] >= hint.previous_object_pc:
                        break
            return replace(table, args=(*table.args[:at], pair, *table.args[at:]))
        # A TSETM fixed prefix may start with a hole followed by a
        # computed key. Only move the nil across explicit record fields.
        i = next((i for i, f in enumerate(table.args) if f.kind != "pair"), 0)
        if (
            i
            and table.args[i] == nil
            and table.args[0].pc >= 0
            and hint.previous_object_pc <= p.native_pcs[pc]
            and p.native_pcs[pc] < hint.next_object_pc < p.native_pcs[table.args[0].pc]
        ):
            return replace(table, args=(nil, *table.args[:i], *table.args[i + 1 :]))
        return table
    if hint.previous_object_pc <= p.native_pcs[pc] and all(
        (index := _numeric_key(field)) is not None
        and 0 < index <= 255
        and field.pc >= 0
        and field.args[-1].kind != "literal"
        for field in table.args
    ):
        # A slot-zero nil creates TDUP before the dynamic values without
        # reserving positive array slots. Positional syntax would reserve
        # them in live source, although the dump trims the same slots.
        seed = Expr("pair", args=(Expr("literal", "0"), nil))
        return replace(table, args=(seed, *table.args))
    indices: list[int] = []
    for field in table.args:
        index = _numeric_key(field)
        if (
            index is None
            or index <= (indices[-1] if indices else 0)
            or field.pc < 0
            or index > len(table.args) + 32
        ):
            if all(
                f.kind == "pair"
                and f.pc >= 0
                and not f.text
                and not (f.args[0].kind == "literal" and f.args[0].text.startswith('"'))
                for f in table.args
            ):
                # A constructor made only of runtime index writes would
                # use TNEW. Place a missing nil at the point where the
                # parser first needed a template, preserving every key.
                at = 0
                if hint.previous_object_pc > p.native_pcs[pc]:
                    at = next(
                        (
                            i
                            for i, item in enumerate(table.args, 1)
                            if p.native_pcs[item.pc] >= hint.previous_object_pc
                        ),
                        len(table.args),
                    )
                return replace(table, args=(*table.args[:at], nil, *table.args[at:]))
            return table
        indices.append(index)
    result = positional(table, offset=indices[-1])
    if result is None:
        return table
    if len(indices) < indices[-1]:
        return result
    if p.native_pcs[pc] < hint.next_object_pc < p.native_pcs[table.args[0].pc] and (
        hint.previous_object_pc <= p.native_pcs[pc]
    ):
        # The template already existed when the first key was written.
        return replace(table, args=(nil, *table.args))
    # A final nil closes the last call or vararg at one result. The
    # original number of erased trailing holes is unrecoverable.
    return replace(result, args=(*result.args, nil))


def template_layout(p: Prototype, pc: int, table: Expr, *, complete: bool) -> Expr:
    """Use the serialized array boundary to place constant numeric keys."""
    if pc not in p.templates:
        return table
    if not p.templates[pc]:
        if complete:
            return _trimmed_template(p, pc, table)
        return table
    hint = p.jit_tables[pc]
    result = restore_layout(table, hint.capacity, dump_nil_keys=hint.dump_nil_keys)
    if hint.dump_nil_keys:
        nil_keys: set[Key] = set()
        known: set[Key] = set()
        for key, value in p.templates[pc]:
            text = literal(key, "5.1")
            slot = int(text) if text.isdecimal() and len(text) <= 10 else text
            known.add(slot)
            if value is None:
                nil_keys.add(slot)
        if nil_keys or (result.args and result.args[-1].expand):
            result = retain_nil_keys(result, hint.capacity, nil_keys, known)
    return result


def private_arguments(
    p: Prototype, ssa: SSA, private_fill: Callable[[int, int, int], bool]
) -> set[int]:
    """Find unreserved TDUPs in private argument and result slots.

    A dump can omit the placeholder hash slots of dynamic fields. A
    repeated read, computed key or later mutation ends this evidence.
    """
    result = set()
    code = ssa.cfg.code
    for pc, template in p.templates.items():
        if any(not isinstance(k, bytes) or v is None for k, v in template):
            continue
        reg = code[pc].a
        value = ssa.writes[pc].get(reg)
        if value is None:
            continue
        uses = ssa.uses.get(value, [])
        if len(uses) < 2 or any(k <= pc for k in uses):
            continue
        last = code[uses[-1]]
        split = ssa.cfg.owner[last.pc] != ssa.cfg.owner[pc]
        if split and last.name not in ("CALL", "TAILCALL"):
            continue
        first = last.a + 1 + p.call_gap
        if any(t >= uses[-1] for t in uses[:-1]):
            continue
        if last.name == "SETTABLE" and last.a + 1 == reg == last.c:
            # A child may also be consumed by a previously established
            # argument, or as the next entry in a fresh positional list.
            parent = ssa.reads[last.pc].get(last.a)
            if not parent or not parent[1] or last.b < last.rk_base:
                continue
            at = ssa.lifetimes[parent][0]
            hint = p.jit_tables.get(at)
            key = p.constants[last.b - last.rk_base]
            if (
                not hint
                or not at < pc
                or ssa.cfg.owner[at] != ssa.cfg.owner[pc]
                or not (
                    (at in result and isinstance(key, bytes))
                    or (
                        at not in p.templates
                        and not hint.hash_bits
                        and type(key) is int
                        and 0 < key < hint.capacity
                    )
                )
            ):
                continue
        elif last.name == "RETURN":
            # A single RET1 can return a local in place. A fixed
            # multi-result RET copies named locals to fresh slots.
            if last.b <= 2 or not last.a <= reg < last.a + last.b - 1:
                continue
        elif last.name not in ("CALL", "TAILCALL") or not first <= reg < first + last.b - 1:
            continue
        # A saved local would be copied into the argument window.
        # A direct argument can also have a nonempty constant prefix
        # in writers that omit the other named fields from TDUP.
        if not all(
            op.name == "SETTABLE"
            and op.a == reg
            and op.c != reg
            and op.b >= op.rk_base
            and isinstance(p.constants[op.b - op.rk_base], bytes)
            for op in (code[k] for k in uses[:-1])
        ):
            continue
        # A guarded field or later argument can split the window. Each
        # path must still reach the call without exposing the allocation.
        if not split or private_fill(pc, last.pc, reg):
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
            # A named runtime field does not advance the list position.
            # If its producer precedes TDUP in the pool, leading list
            # constants can follow it without crossing another list read.
            move_list = bool(item.text) and all(
                f.kind == "pair" or (f.kind == "literal" and f.pc == pc) for f in fields[:i]
            )
            for field in fields[:i]:
                if (move_list and field.kind == "literal" and field.pc == pc) or (
                    field.kind == "pair"
                    and field.pc < 0
                    and (
                        field.text
                        or move_list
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


def mixed_tnew(table: Expr, capacity: int, hash_bits: int) -> Expr:
    """Retain both parts of a closed TNEW with dynamic numeric stores."""
    if not hash_bits or not 3 <= capacity <= 256:
        return table
    keys = set()
    for field in table.args:
        key = _numeric_key(field)
        if key is None or not 0 < key <= 255 or field.args[-1].kind == "literal":
            return table
        keys.add(key)
    if len(keys) != len(table.args):
        return table
    # The two smallest list widths share the minimum array allocation.
    widths = (2, 1) if capacity == 3 else (capacity - 1,)
    for width in widths:
        records = len(keys) - width
        if (
            records > 0
            and max(1, (records - 1).bit_length()) == hash_bits
            and all(slot in keys for slot in range(1, width + 1))
        ):
            fixed = positional(table, offset=width)
            if fixed is not None:
                return fixed
    return table


def positional(
    table: Expr,
    *,
    offset: int | None = None,
    capacity: int = 0,
    template: bool = False,
    computed: bool = False,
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
    if (
        offset is not None
        and limit < offset <= 2047
        and any(f.pc >= 0 and _numeric_key(f) == offset for f in fields)
    ):
        # At 256 the compiler switches from TSETB to TSETV with a
        # separate key load. The last store confirms the TSETM bias
        # even if the template writer trimmed every preceding nil.
        limit = offset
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
        elif computed and field.pc >= 0 and field.args[0].kind != "literal":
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


def ordered_tail(
    table: Expr,
    fields: list[Expr],
    tail: Expr,
    offset: int,
    *,
    template: bool,
    trimmed: bool = False,
) -> Expr | None:
    """Keep repeated stores in execution order before a native TSETM.

    Repeated numeric writes need not consume another list slot. TSETM
    fixes the number of positional values, and a prior TDUP can account
    for erased nils. Never add holes to a TNEW constructor.
    """
    # An earlier fold can have printed the whole sparse array.
    # Outliers beyond the TSETM prefix must remain explicitly keyed.
    implicit = sum(f.kind != "pair" for f in fields)
    if template and implicit > offset:
        expanded = []
        index = 0
        for item in fields:
            if item.kind != "pair":
                index += 1
                if index > offset:
                    key_expr = Expr("literal", str(index))
                    if item.kind == "literal" and item.pc == table.pc:
                        if item.text == "nil":
                            continue
                        item = Expr("pair", args=(key_expr, item))
                    elif item.span and item.span[1] > table.pc and not item.expand:
                        # Positional printing retained the native store
                        # in the span. Restore its index for this prefix.
                        item = Expr("pair", args=(key_expr, item), pc=item.span[1])
                    else:
                        return None
            expanded.append(item)
        fields = expanded
        implicit = offset
    limit = len(fields) + 32
    if (
        trimmed
        and template
        and len(fields) == 1
        and fields[0].pc >= 0
        and _numeric_key(fields[0]) == 1
    ):
        # An empty TDUP, one dynamic write to slot one, and TSETM prove
        # the width of this otherwise erased prefix. Bound the expansion
        # like positional() even for a very large encoded bias.
        limit = 2047
    if not implicit <= offset <= limit or any(f.expand for f in fields):
        return None

    def name(f: Expr) -> str:
        if f.kind != "pair":
            return ""
        if f.text:
            return f'"{f.text}"'
        key = f.args[0]
        return key.text if key.kind == "literal" and key.text.startswith('"') else ""

    runtime_names = {name(f) for f in fields if f.pc >= 0 and name(f)}
    fixed = {
        i: f.args[-1]
        for f in fields
        if f.pc < 0 and (i := _numeric_key(f)) is not None and implicit < i <= offset
    }
    if fixed and not template:
        return None
    result = []
    constants = []
    width = 0
    nil = Expr("literal", "nil", pc=table.pc)
    for f in fields:
        if f.kind != "pair":
            width += 1
            result.append(f)
            continue
        if f.pc < 0:
            if _numeric_key(f) in fixed:
                continue
            if name(f) in runtime_names:
                # Dynamic string fields already reserve their keys.
                # A final constant remains in TDUP before the stores.
                if f.args[-1].text != "nil":
                    constants.append(f)
            else:
                result.append(f)
            continue
        key = _numeric_key(f)
        value = f.args[-1]
        if value.kind == "literal" and (f.text or f.args[0].kind == "literal"):
            # Recompiling as a keyed literal could hoist this store
            # before a previous runtime write.
            return None
        if key is not None and key not in fixed and implicit <= width < key <= offset:
            if not template and key > width + 1:
                return None
            result.extend(fixed.get(i, nil) for i in range(width + 1, key))
            start = value.span[0] if value.span else value.pc
            if 0 <= start <= f.pc:
                value = replace(value, span=(start, f.pc))
            result.append(value.single())
            width = key
        else:
            result.append(f)
    if width < offset and not template:
        return None
    result.extend(fixed.get(i, nil) for i in range(width + 1, offset + 1))
    result.extend(constants)
    return replace(table, args=(*result, tail))


def open_constructor(
    table: Expr, fields: list[Expr], tail: Expr, offset: int, *, computed: bool = False
) -> Expr | None:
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
        elif computed and field.pc >= 0:
            # A dynamic TSETV is a record write, not a list value. Its
            # position among runtime stores is preserved by positional().
            continue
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
    fixed = positional(replace(table, args=tuple(fields)), offset=offset, computed=computed)
    if fixed is None:
        return None
    return replace(fixed, args=(*fixed.args, tail))
