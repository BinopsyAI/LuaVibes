"""Recover private LuaJIT record fields and preserve observable table layouts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import NamedTuple

from ..literals import literal
from .ast import Expr, Statement
from .fold import Folder
from .jit_layout import _array_capacity
from .jit_order import LegacyOrder, _bucket
from .names import ChunkNames


def mark_record_prefixes(folder: Folder) -> None:
    """Recognize private TSETS sequences even across short-circuit field values.

    Work from parent allocations to their children. A proved parent
    store can identify where an otherwise ambiguous child ends. The
    normal folder still checks each expression and its users.
    """
    jit = folder.jit
    assert jit is not None
    retained = any(folder.reserved_keys.values())
    if not retained and not jit.lines:
        for start in jit.jit_tables:
            _published_children(folder, start)
    for start in sorted(jit.templates):
        # A retained nil name demonstrates that this writer records
        # reservations. Do not infer additional ones on a neighboring
        # literal just because it receives a delayed child.
        if retained and not folder.reserved_keys.get(start):
            continue
        _record_prefix(folder, start)


def _published_children(folder: Folder, start: int) -> None:
    """Recognize adjacent private child records of an indexed publication."""
    jit = folder.jit
    assert jit is not None
    ssa = folder.ssa
    cfg = ssa.cfg
    code = cfg.code
    base = code[start].a
    hint = jit.jit_tables[start]
    template = start in jit.templates
    if hint.capacity or (template and jit.templates[start]) or not start or not base:
        return
    address = code[start - 1]
    owner = ssa.writes[start].get(base)
    uses = ssa.uses.get(owner, []) if owner is not None else []
    if len(uses) < 2:
        return
    put = code[uses[-1]]
    if (
        address.name != "GETTABLE"
        or address.a != base - 1
        or address.b >= address.a
        or address.c < address.rk_base
        or put.name != "SETTABLE"
        or put.a != address.a
        or put.c != base
        or put.b >= address.a
        or cfg.owner[address.pc] != cfg.owner[put.pc]
        or jit.native_pcs[address.pc] + put.pc - address.pc != jit.native_pcs[put.pc]
        or (receiver := ssa.writes[address.pc].get(address.a)) is None
        or ssa.reads[put.pc].get(address.a) != receiver
        or ssa.uses.get(receiver) != [put.pc]
        or owner in folder.local_starts
        or receiver in folder.local_starts
        or any(r in folder.first_capture for r in (address.a, base, base + 1))
    ):
        return
    following = put.pc + 1
    if following >= len(code) or (
        code[following].name != "RETURN"
        and (
            cfg.owner[following] != cfg.owner[put.pc]
            or address.a not in ssa.writes[following]
            or address.a in ssa.reads[following]
        )
    ):
        # A source local can have no further reads but still reserve its
        # slot. Reclaiming the receiver also ends both table lifetimes.
        return
    if not template:
        # Each keyed field counts toward the TNEW hash hint. Require
        # the smallest count that yields these bits so no suffix can
        # be an unrelated write after a smaller constructor.
        if not hint.hash_bits:
            return
        minimum = 1 if hint.hash_bits == 1 else (1 << (hint.hash_bits - 1)) + 1
        if len(uses) - 1 != minimum:
            return

    fields: list[int] = []
    stores = uses[:-1]
    names: set[bytes] = set()
    child = start + 1
    for pc in stores:
        field = code[pc]
        if (
            child + 1 >= pc
            or field.name != "SETTABLE"
            or (field.a, field.c) != (base, base + 1)
            or ssa.reads[pc].get(base) != owner
            or jit.templates.get(child) != []
            or (value := ssa.writes[child].get(base + 1)) is None
            or ssa.reads[pc].get(base + 1) != value
            or value in folder.local_starts
            or ssa.uses.get(value) != list(range(child + 1, pc + 1))
        ):
            return
        if field.b >= field.rk_base:
            key = jit.constants[field.b - field.rk_base]
            if (
                not template
                or not isinstance(key, bytes)
                or key in names
                or folder._constant_order(Statement("assign", child, last=pc - 1), pc) != "value"
            ):
                return
            if not names and not (
                jit.native_pcs[child] <= hint.previous_object_pc < jit.native_pcs[pc]
                and hint.next_object_pc == jit.native_pcs[pc]
            ):
                return
            names.add(key)
        elif field.b >= address.a:
            return

        child_names: set[bytes] = set()
        child_hint = jit.jit_tables[child]
        if child_hint.capacity or child_hint.previous_object_pc >= jit.native_pcs[child]:
            return
        for write in code[child + 1 : pc]:
            if (
                write.name != "SETTABLE"
                or write.a != base + 1
                or write.b < write.rk_base
                or write.c >= address.a
                or ssa.reads[write.pc].get(base + 1) != value
                or not isinstance(key := jit.constants[write.b - write.rk_base], bytes)
                or key in child_names
            ):
                return
            child_names.add(key)
            fields.append(write.pc)
        fields.append(pc)
        child = pc + 1
    if child == put.pc and (not template or names):
        folder.record_fields.update(fields)
        if names and len(names) != len(stores):
            # Computed and named fields can address the same key. The
            # folder may keep both because every write stays in order.
            folder.mixed_child_fields.update(stores)


def _array_with_children(folder: Folder, start: int) -> None:
    """Keep dense list literals behind a child that allocated the template."""
    jit = folder.jit
    assert jit is not None
    ssa = folder.ssa
    code = ssa.cfg.code
    hint = jit.jit_tables[start]
    slots = jit.templates[start]
    base = code[start].a
    if (
        not slots
        or len(slots) + 1 != hint.capacity
        or not all(type(k) is int and k == n and v is not None for n, (k, v) in enumerate(slots, 1))
        or (owner := ssa.writes[start].get(base)) is None
        or not (uses := ssa.uses.get(owner, []))
    ):
        return
    # All stores before publication must consume an adjacent private
    # child. A fresh key before that child indicates a later assignment.
    fields = []
    last = start
    for pc in uses:
        if (
            not folder.private_template_field(start, last + 1, pc)
            or not isinstance(jit.constants[code[pc].b - code[pc].rk_base], bytes)
            or folder._constant_order(Statement("assign", last + 1), pc) == "key"
        ):
            break
        fields.append(pc)
        last = pc
    if not fields:
        return
    if hint.previous_object_pc == jit.native_pcs[start + 1]:
        folder.record_fields.add(fields[0])
    if len(uses) != len(fields) + 1 or uses[-1] != last + 1:
        return
    put = code[uses[-1]]
    if (
        put.name == "SETTABLE"
        and put.a + 1 == base == put.c
        and put.b >= put.rk_base
        and type(slot := jit.constants[put.b - put.rk_base]) is int
        and (parent := ssa.reads[put.pc].get(put.a)) is not None
        and parent[1]
        and (at := ssa.lifetimes[parent][0]) < start
        and ssa.cfg.owner[at] == ssa.cfg.owner[start] == ssa.cfg.owner[put.pc]
        and (array := jit.jit_tables.get(at))
        and not array.hash_bits
        and at not in jit.templates
        and 0 < slot < array.capacity
    ):
        folder.record_fields.update(fields)


def _record_prefix(folder: Folder, start: int) -> None:
    jit = folder.jit
    assert jit is not None
    cfg = folder.ssa.cfg
    hint = jit.jit_tables[start]
    if start in folder.private_arguments:
        return
    if hint.capacity:
        _array_with_children(folder, start)
        return
    reservations = {k for k, v in jit.templates[start] if isinstance(k, bytes) and v is None}
    if start not in folder.string_templates and len(reservations) < 2:
        return
    base = cfg.code[start].a
    owner = folder.ssa.writes[start].get(base)
    if owner is None:
        return
    last = start
    static = {k for k, v in jit.templates[start] if v is not None}
    writes: list[int] = []
    keep = 0
    uses = folder.ssa.uses.get(owner, [])
    if hint.dump_nil_keys and not reservations and uses:
        # Publication through a computed key has its own proof. It
        # validates the complete sequence, including any earlier escape.
        final = cfg.code[uses[-1]]
        if final.name == "SETTABLE" and final.c == base and final.b < final.rk_base:
            return
    remaining = reservations.copy()
    delayed = hint.previous_object_pc > jit.native_pcs[start]
    for pc in uses:
        op = cfg.code[pc]
        if (
            not last < pc <= start + 512
            or len(writes) >= 128
            or op.name != "SETTABLE"
            or op.a != base
            or op.b < op.rk_base
            or not isinstance(key := jit.constants[op.b - op.rk_base], bytes)
            or key in static
            or (reservations and key not in reservations)
            or folder.ssa.reads[pc].get(base) != owner
            or folder.local_starts.get(owner, pc + 1) <= pc
            or not ((op.c == base + 1 and pc > last + 1) or (op.c < base and pc == last + 1))
            or not folder._private_fill(last, pc, base)
        ):
            break
        order = (
            folder._constant_order(Statement("assign", pc - 1, start=last + 1, last=pc - 1), pc)
            if pc > last + 1
            else None
        )
        if order == "key":
            break
        # The parser may finish a computed child before it
        # interns that child's surrounding table template.
        child = jit.jit_tables.get(last + 1)
        if (
            child
            and pc > last + 1
            and cfg.code[last + 1].a == op.c
            and child.previous_object_pc > jit.native_pcs[last + 1]
        ):
            delayed = True
        writes.append(pc)
        if reservations:
            if key in remaining:
                remaining.remove(key)
                keep = len(writes)
        elif order == "value":
            # The parser introduced the fresh name after evaluating
            # the RHS. This can confirm earlier stores from locals
            # whose values introduced no pool entry of their own.
            keep = len(writes)
        last = pc
    if reservations:
        # Reservations are consumed on first write. A repeated
        # store before the last reserved field still belongs to
        # this same private construction. Retain both effects.
        if keep > len(reservations) - len(remaining):
            folder.record_fields.update(writes[:keep])
        return
    if (
        writes
        and len(uses) == len(writes) + 1
        and uses[-1] in folder.record_fields
        and cfg.code[uses[-1]].c == base
        and uses[-1] == last + 1
        and not jit.templates[start]
    ):
        folder.record_fields.update(writes)
        return
    if not keep:
        return
    if (
        hint.dump_nil_keys
        and not jit.templates[start]
        and keep == len(writes) == len(uses) - 1
        and _returned_closure_record(folder, start, base, writes, uses[-1])
    ):
        # An empty template can come from a historical constructor or from
        # separate stores on a writer that records nil field reservations.
        # Allocate each closure before its key while keeping the empty
        # template and the original stores.
        folder.retained_slots.update((before + 1, pc) for before, pc in pairwise(writes))
        return
    if (
        hint.dump_nil_keys
        and not jit.templates[start]
        and all(pc == start + 2 * i and pc - 1 in jit.templates for i, pc in enumerate(writes, 1))
    ):
        # A run of TDUP/TSETS pairs has its own boundary rule. After
        # the first fresh name, the next child can be an independent
        # local with a lifetime that disappeared when debug data was stripped.
        return
    if delayed:
        folder.record_fields.update(writes[:keep])
        return
    # An isolated test immediately before a named write can
    # also be a saved local assigned to a completed record.
    # Look for reuse of the same result slot by a subsequent
    # computation, or a capture of the initialized object.
    computed = [pc for pc in writes[:keep] if cfg.code[pc].c == base + 1]
    joined = [pc for pc in computed if base + 1 in folder.ssa.phis.get(pc, {})]
    if not joined:
        return
    following = cfg.code[uses[keep]] if keep < len(uses) else None
    if (
        joined[0] < computed[-1]
        or (following and following.name == "CLOSURE")
        or (jit.templates[start] and keep < len(writes))
        or (len(computed) > 1 and keep == len(writes))
    ):
        folder.record_fields.update(writes[:keep])


def _returned_closure_record(
    folder: Folder, start: int, base: int, writes: list[int], exit_pc: int
) -> bool:
    """Recognize a local-valued field followed by private closure literals."""
    jit = folder.jit
    assert jit is not None
    ssa = folder.ssa
    cfg = ssa.cfg
    ret = cfg.code[exit_pc]
    if (
        len(writes) < 2
        or writes[0] != start + 1
        or cfg.code[writes[0]].c >= base
        or exit_pc != writes[-1] + 1
        or (ret.name, ret.a, ret.b) != ("RETURN", base, 2)
        or cfg.owner[start] != cfg.owner[exit_pc]
        or jit.jit_tables[start].previous_object_pc > jit.native_pcs[start]
    ):
        return False
    for before, pc in pairwise(writes):
        value = cfg.code[before + 1]
        store = cfg.code[pc]
        if (
            value.name != "CLOSURE"
            or value.a != base + 1
            or store.c != value.a
            or jit.native_pcs[value.pc] + 1 != jit.native_pcs[pc]
            or any(at not in cfg.bindings for at in range(value.pc + 1, pc))
            or any(reg >= base for reg in cfg.effects[value.pc].reads)
            or (child := ssa.writes[value.pc].get(value.a)) is None
            or child in folder.local_starts
            or ssa.reads[pc].get(value.a) != child
            or ssa.uses.get(child) != [pc]
            # A later assignment interns its key before compiling its value.
            or folder._constant_order(Statement("assign", value.pc), pc) != "value"
        ):
            return False
    return True


class _Shape(NamedTuple):
    hash_bits: int
    offset: int
    spare: int


@dataclass(slots=True)
class RecordHelpers:
    """Declarations used only by the record layouts in a single function."""

    empty: str = ""
    store: str = ""
    tails: dict[_Shape, str] = field(default_factory=dict)

    @property
    def functions(self) -> int:
        return int(bool(self.store)) + len(self.tails)

    def declarations(self, names: ChunkNames) -> list[str]:
        lines: list[str] = []
        if self.empty:
            lines.append(f"local {self.empty}")
        if self.store:
            lines.extend(
                [
                    f"local function {self.store}(t, key, value)",
                    "  t[key] = value",
                    "  return t",
                    "end",
                ]
            )
        for (bits, offset, spare), name in self.tails.items():
            select = names.builtin("select")
            iterate = names.builtin("next")
            # The reader preallocates the hash part. Repeated numeric
            # assignments count towards TNEW's hash hint but hit the
            # array, so all hash slots are free when the copy starts.
            prefix = "[1] = empty, " * ((1 << (bits - 1)) + 1) + "empty, " * offset
            # TNEW reserves at least three array slots. TSETM only
            # resizes if the results overflow that reservation. With
            # a prefix, one result fits exactly. Without it, two fit.
            short = "a, empty" if offset else "a, b, empty"
            params = "a" if offset else "a, b"
            lines.extend(
                [
                    f"local function {name}(t, ...)",
                    f"  local count = {select}('#', ...)",
                ]
            )
            if spare:
                # A new record key may already have grown the array.
                # TSETM leaves the existing nodes in place when it fits.
                lines.extend(
                    [
                        f"  if count <= {spare} then",
                        f"    for i = 1, count do t[{offset} + i] = {select}(i, ...) end",
                        "    return t",
                        "  end",
                    ]
                )
            else:
                lines.append("  if count == 0 then return t end")
            lines.extend(
                [
                    "  local result, empty",
                    "  -- Repeated writes reserve hash space without adding keys.",
                ]
            )
            if spare:
                lines.append(f"  result = {{{prefix}...}}")
            else:
                lines.extend(
                    [
                        f"  if count == {1 if offset else 2} then",
                        f"    local {params} = ...",
                        f"    result = {{{prefix}{short}}}",
                        "  else",
                        f"    result = {{{prefix}...}}",
                        "  end",
                    ]
                )
            lines.extend(
                [
                    # next steps through live hash nodes in ascending address
                    # order, just like the loader's array resize.
                    f"  for k, v in {iterate}, t do result[k] = v end",
                    "  return result",
                    "end",
                ]
            )
        return lines


def _computed(key: str) -> Expr:
    # Keep both operands primitive so concatenation cannot run user code.
    return Expr("concat", args=(Expr("literal", key), Expr("literal", '""')))


@dataclass(slots=True)
class _Record:
    fixed: dict[str, Expr]
    array: list[Expr]
    stores: list[tuple[str, Expr, int]]
    tail: Expr | None
    offset: int

    @property
    def bits(self) -> int:
        return (len(self.fixed) - 1).bit_length()

    @property
    def inline(self) -> bool:
        return len(self.fixed) + len(self.stores) <= 1 << self.bits and all(
            key.startswith('"') for key, _, _ in self.stores
        )

    def tail_shape(self) -> _Shape | None:
        """Find the hash width and remaining array space just before TSETM."""
        # A historical writer may omit nil reservations. A brand new
        # string key grows a full table if all prior values are present.
        # Once a runtime value could be nil, do not predict such a resize.
        keys = set(self.fixed)
        present = {k for k, value in self.fixed.items() if value.text != "nil"}
        bits = self.bits
        capacity = len(self.array) + 1 if self.array else 0
        dirty = False
        for key, _, _ in self.stores:
            if not key.startswith('"'):
                if int(key) < capacity:
                    dirty = True
                    continue
                if int(key) > self.offset:
                    return None
            if key not in keys and len(keys) == 1 << bits:
                if keys != present or dirty or not key.startswith('"'):
                    return None
                capacity = _array_capacity(
                    {i for i, item in enumerate(self.array, 1) if item.text != "nil"}
                )
                if self.array and capacity <= len(self.array):
                    return None  # Some array fields would move to the hash.
                bits += 1
            keys.add(key)
            present.discard(key)
        return _Shape(bits, self.offset, max(0, capacity - self.offset - 1))


def _record(order: LegacyOrder, table: Expr) -> _Record | None:
    p, pc = order.p, table.pc
    hint = p.jit_tables.get(pc)
    fields = p.templates.get(pc)
    if (
        not hint
        or not hint.dump_nil_keys
        or not fields
        or not 2 <= len(fields) <= 256
        or hint.capacity == 1
        or hint.capacity > 256
    ):
        return None
    reg = order.ssa.cfg.code[pc].a
    owner = order.ssa.writes[pc].get(reg)
    if owner is None:
        return None
    array = [Expr("literal", "nil", pc=pc)] * max(0, hint.capacity - 1)
    fixed: dict[str, Expr] = {}
    buckets = []
    for key, raw in fields:
        item = Expr("literal", literal(raw, "5.1", "normalized"), pc=pc)
        if isinstance(key, bytes):
            fixed[literal(key, "5.1")] = item
            buckets.append(_bucket(key))
        elif type(key) is int and 1 <= key < hint.capacity:
            array[key - 1] = item
        else:
            return None
    if len(fixed) < 2 or len(fixed) != len(buckets):
        return None
    stores: list[tuple[str, Expr, int]] = []
    tail = None
    position = 0
    last = pc
    for i, entry in enumerate(table.args):
        if entry.expand:
            if (
                i + 1 != len(table.args)
                or entry.kind not in ("call", "method", "vararg")
                or not entry.span
                or p.list_offsets.get(entry.span[1]) != position
            ):
                return None
            tail = entry
            continue
        if entry.kind == "literal" and entry.pc == pc:
            expected = array[position].text if position < len(array) else "nil"
            if entry.text != expected:
                return None
            position += 1
            continue
        if entry.kind != "pair":
            position += 1
            if not entry.span:
                return None
            at = entry.span[1]
            label = str(position)
            value = entry
        else:
            if not entry.text and entry.args[0].kind != "literal":
                return None
            label = f'"{entry.text}"' if entry.text else entry.args[0].text
            value = entry.args[-1]
            at = entry.pc
            if at < 0:
                if value.kind != "literal":
                    return None
                if label in fixed:
                    if value.text != fixed[label].text:
                        return None
                elif value.text != "nil" or not any(key == label for key, _, _ in stores):
                    # A final nil can erase an earlier reservation.
                    return None
                continue
        op = order.ssa.cfg.code[at]
        if (
            at <= last
            or op.name != "SETTABLE"
            or op.a != reg
            or op.b < op.rk_base
            or not isinstance(key_name := p.constants[op.b - op.rk_base], (bytes, int))
            or isinstance(key_name, bool)
            or (isinstance(key_name, int) and not 1 <= key_name <= 256)
            or literal(key_name, "5.1") != label
            or order.ssa.reads[at].get(reg) != owner
        ):
            return None
        last = at
        stores.append((label, value, at))
    if position < len(array):
        return None
    if not array and not tail and not stores and all(v.text != "nil" for v in fixed.values()):
        return None  # Pure literal order has a separate recovery path.
    mask = (1 << (len(fixed) - 1).bit_length()) - 1
    if (
        not array
        and not tail
        and len({slot & mask for slot in buckets}) == len(fixed)
        and all(key in fixed for key, _, _ in stores)
        and {key for key, _, _ in stores} >= {k for k, v in fixed.items() if v.text == "nil"}
    ):
        return None  # Each name has a distinct home slot in either layout.
    return _Record(fixed, array, stores, tail, position)


def _restore(
    table: Expr,
    data: _Record,
    shape: _Shape | None,
    helpers: RecordHelpers,
    auxiliary: Callable[[str], str],
) -> Expr:
    # A direct literal template loses hash capacity during serialization
    # if some of its keys are computed. TNEW retains both allocation hints.
    tail = data.tail
    inline = data.inline
    entries = [Expr("pair", args=(_computed(key), value)) for key, value in data.fixed.items()]
    if data.array:
        if not helpers.empty:
            helpers.empty = auxiliary("record_nil")
        # A literal list field would switch the compiler back to TDUP.
        # The private unassigned local keeps both nils and non-nils dynamic.
        empty = Expr("name", helpers.empty, pc=table.pc)
        for item in data.array:
            entries.append(empty if item.text == "nil" else Expr("bin", "or", (empty, item)))
    if inline:
        entries.extend(
            Expr("pair", args=(_computed(key), value), pc=at) for key, value, at in data.stores
        )
    restored = replace(table, args=tuple(entries))
    if not inline:
        # A named store in the constructor would affect the allocation
        # hint. Do not publish the object to its destination until all
        # original expressions and stores have completed in order.
        if not helpers.store:
            helpers.store = auxiliary("store_field")
        store = Expr("name", helpers.store)
        for key, value, at in data.stores:
            restored = Expr(
                "call",
                args=(store, restored, Expr("literal", key), value),
                pc=at,
                span=(table.pc, at),
            )
    if tail:
        assert tail.span is not None and shape is not None
        if shape not in helpers.tails:
            helpers.tails[shape] = auxiliary("record_results")
        name = Expr("name", helpers.tails[shape])
        restored = Expr(
            "call", args=(name, restored, tail), pc=tail.span[1], span=(table.pc, tail.span[1])
        )
    return restored


def _separate(stmt: Statement, data: _Record) -> list[Statement]:
    """Keep writes to a fresh, inaccessible local outside its constructor."""
    if (
        stmt.kind != "assign"
        or not stmt.local
        or stmt.readonly
        or len(stmt.lhs) != 1
        or len(stmt.rhs) != 1
        or stmt.start != stmt.pc
        or (dst := stmt.lhs[0]).kind != "reg"
        or data.tail is not None
        or not data.stores
    ):
        return []
    last = stmt.pc
    writes = []
    for key, value, pc in data.stores:
        if value.span != (last + 1, pc - 1) or any(
            e.kind in ("function", "wrapped", "capture") or e.text == dst.text for e in value.walk()
        ):
            return []
        lhs = Expr("index", args=(dst, Expr("literal", key)))
        writes.append(Statement("assign", pc, (lhs,), (value,), start=last + 1))
        last = pc
    return writes if last == stmt.last else []


def record_layouts(
    order: LegacyOrder,
    items: list[Statement],
    helpers: RecordHelpers,
    auxiliary: Callable[[str], str],
) -> dict[int, tuple[str, str]]:
    """Rewrite supported records and describe each decision at the original TDUP."""
    p = order.p
    sites: dict[int, tuple[str, str]] = {}
    fields = sum(map(len, p.templates.values()))
    if (
        not any(h.dump_nil_keys for h in p.jit_tables.values())
        or p.stack > 145
        or len(p.constants) + len(p.jit_gc_slots) + 2 * fields + 1 >= 1 << 16
    ):
        return sites

    def replay(node: Expr, data: _Record, stmt: Statement | None, after: list[Statement]) -> Expr:
        pc = node.pc
        # TNEW cannot start at two slots. A proven rehash before TSETM
        # recomputes the size from live integer keys and removes the
        # unobservable extra nil slot before the table escapes.
        shape = data.tail_shape() if data.tail else None
        if len(data.array) == 1 and (shape is None or shape.hash_bits == data.bits):
            sites[pc] = (
                "jit-record-limit",
                "the dump reserves two array slots including zero. The LuaJIT compiler "
                "reserves at least three with TNEW, so traversal and length can differ",
            )
            return node
        writes = _separate(stmt, data) if stmt is not None else []
        if writes:
            data = replace(data, stores=[])
        if data.tail and shape is None:
            sites[pc] = (
                "jit-record-limit",
                "the allocation before the open tail depends on runtime fields",
            )
            return node
        if (
            shape is not None
            and (
                data.offset > 32
                or shape.hash_bits > 6
                or (len(helpers.tails) >= 8 and shape not in helpers.tails)
            )
        ) or (not data.inline and (len(data.stores) > 32 or p.stack + 3 * len(data.stores) >= 200)):
            sites[pc] = (
                "jit-record-limit",
                "could not reproduce the mixed table allocation within supported bounds",
            )
            return node
        code = "jit-record-tail" if data.tail else "jit-record-order"
        owner = order.ssa.writes[pc].get(order.ssa.cfg.code[pc].a)
        if not order.live and (data.tail is not None or owner not in order.iterated):
            sites[pc] = (
                code,
                "loaded table traversal may differ. Try --jit-live-tables when running the source",
            )
            return node
        restored = _restore(node, data, shape, helpers, auxiliary)
        if writes:
            assert stmt is not None
            after.extend(writes)
            stmt.last = pc
        order.changed.discard(pc)
        order.iteration_sites.discard(pc)
        order.unmatched_live_sites.discard(pc)
        sites[pc] = (
            code,
            "replayed string key insertions using generated empty-string concatenations",
        )
        return restored

    def visit(root: Expr, stmt: Statement, after: list[Statement]) -> Expr:
        changed: dict[int, Expr] = {}
        for old in reversed(list(root.walk())):
            node = old
            if any(id(x) in changed for x in old.args):
                node = replace(old, args=tuple(changed.get(id(x), x) for x in old.args))
            if node.kind == "table" and (data := _record(order, node)):
                assignment = stmt if old is root and node.pc == stmt.pc else None
                node = replay(node, data, assignment, after)
            if node is not old:
                changed[id(old)] = node
        return changed.get(id(root), root)

    blocks = [items]
    for block in blocks:
        out: list[Statement] = []
        for stmt in block:
            blocks.extend(arm for arm in (stmt.body, stmt.other) if arm)
            out.append(stmt)
            stmt.rhs = tuple(visit(expr, stmt, out) for expr in stmt.rhs)
        block[:] = out
    return sites
