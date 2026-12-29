"""Reconstruct the storage of positive numeric keys in LuaJIT table templates."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

from .ast import Expr

Key = str | int
ERASED_VALUE = "false --[[placeholder overwritten by the final nil]]"


@dataclass(frozen=True, slots=True)
class _Entry:
    field: Expr
    key: Key | None
    static: bool
    hole: bool = False


def _entry(field: Expr) -> _Entry:
    if field.kind != "pair":
        return _Entry(field, None, field.kind == "literal", field.text == "nil")
    key, value = field.args[0], field.args[-1]
    if field.text:
        return _Entry(field, f'"{field.text}"', True)
    if key.kind != "literal":
        return _Entry(field, None, False)
    if key.text.startswith('"'):
        # A string record reserves a slot even for a runtime store.
        return _Entry(field, key.text, True)
    name: Key = key.text
    if key.text.isdecimal() and len(key.text) <= 10:
        name = int(key.text)
    return _Entry(field, name, value.kind == "literal", value.text == "nil")


def _hash_capacity(count: int) -> int:
    return 1 << max(1, (count - 1).bit_length()) if count else 0


def _hole(index: int, pc: int) -> _Entry:
    return _entry(Expr("pair", args=(Expr("literal", str(index)), Expr("literal", "nil", pc=pc))))


def _array_capacity(keys: set[Key]) -> int:
    """LuaJIT considers occupied integer bins ending at 2, 4, 8, ..."""
    bins: dict[int, int] = {}
    for key in keys:
        if isinstance(key, int):
            end = 1 << max(1, (key - 1).bit_length())
            bins[end] = bins.get(end, 0) + 1
    used = capacity = 0
    for end in sorted(bins):
        used += bins[end]
        if 4 * used > end:
            capacity = end + 1  # slot zero is included
    return capacity


def _layout(
    entries: list[_Entry], *, reuse_holes: bool, nil_keys: set[Key] | None = None
) -> tuple[int, int]:
    """Predict the serialized array length and count nil writes outside it.

    The parser allocates on the first constant, grows on hash overflow,
    then reserves room for the full list. Serialization trims empty slots
    from the end. A nil hash write can leave a key in a free-looking slot,
    so check both retention and immediate reuse of such holes.
    """
    array = records = holes = 0
    slots: int | None = None
    width = 1
    need_array = False
    live: set[Key] = set()
    occupied: set[Key] = set()
    reserved: set[Key] = set()
    for entry in entries:
        key = entry.key
        if entry.field.kind != "pair":
            key = width
            width += 1
            need_array = True
        elif key == 0:
            need_array = True
        else:
            records += 1
        if not entry.static or key is None:
            continue
        hole = entry.hole
        if nil_keys is not None and isinstance(key, str) and key.startswith('"'):
            # In revision 1, a computed string value reserves its key
            # with a live placeholder until after the last resize.
            value = entry.field.args[-1]
            if value.kind == "literal":
                reserved.discard(key)
                hole = value.text == "nil"
            else:
                reserved.add(key)
        if slots is None:
            array = width if need_array else 0
            slots = _hash_capacity(records)
        if not isinstance(key, int) or key >= array:
            if key not in occupied and len(occupied) == slots:
                array = _array_capacity(live | {key})
                occupied = {k for k in live if not isinstance(k, int) or k >= array}
                slots = _hash_capacity(
                    len(occupied) + int(not isinstance(key, int) or key >= array)
                )
            if not isinstance(key, int) or key >= array:
                occupied.add(key)
                if hole:
                    holes += 1
                    if reuse_holes:
                        occupied.discard(key)
        if hole:
            live.discard(key)
        else:
            live.add(key)
    if need_array and array < width:
        array = width
        occupied = {k for k in live if not isinstance(k, int) or k >= array}
    if nil_keys is not None and (occupied - live) | reserved != nil_keys:
        return -1, holes
    length = max((x + 1 for x in live if isinstance(x, int) and x < array), default=0)
    return length, holes


def retain_nil_keys(table: Expr, capacity: int, nil_keys: set[Key], known: set[Key]) -> Expr:
    """Place nil-valued records after the resizes that would erase their keys."""
    if not table.args or len(table.args) > 512:
        return table
    entries = [_entry(f) for f in table.args]

    def matches(order: list[_Entry]) -> bool:
        return _layout(order, reuse_holes=False, nil_keys=nil_keys)[0] == capacity

    if matches(entries) and not any(isinstance(k, int) for k in nil_keys):
        return table
    # In revision 1 a dynamic string field normally survives as a nil
    # reservation. Its absence before a native open tail can require
    # a later constant nil that the compiler drops during a resize.
    if entries[-1].field.expand and len(entries) <= 32:
        reset = {
            e.key: i
            for i, e in enumerate(entries)
            if isinstance(e.key, str)
            and e.key.startswith('"')
            and e.field.pc >= 0
            and e.key not in known
        }
        if reset:
            ordered = list(entries)
            for i in sorted(reset.values(), reverse=True):
                field = ordered[i].field
                nil = Expr("literal", "nil", pc=table.pc)
                ordered.insert(i + 1, _entry(Expr("pair", field.text, (*field.args[:-1], nil))))
            if matches(ordered):
                return replace(table, args=tuple(e.field for e in ordered))
            for i, entry in enumerate(ordered):
                if entry.field.pc < 0 and isinstance(entry.key, int) and not entry.hole:
                    for at in range(len(ordered) - 2, i, -1):
                        trial = list(ordered)
                        trial.insert(at, trial.pop(i))
                        if matches(trial):
                            return replace(table, args=tuple(e.field for e in trial))
    fields = []
    holes = []
    for entry in entries:
        f = entry.field
        if entry.key in nil_keys and f.pc < 0 and f.kind == "pair" and f.args[-1].text == "nil":
            holes.append(entry)
        else:
            fields.append(entry)
    if not holes:
        return table
    stop = len(fields) - int(fields[-1].field.expand) if fields else 0
    for i in range(stop, max(-1, stop - 32), -1):
        order = [*fields[:i], *holes, *fields[i:]]
        if matches(order):
            return replace(table, args=tuple(e.field for e in order))
    if len(fields) <= 20 and capacity:
        # An outlying constant can have been present before the
        # array grew. Try it first, retaining all runtime key order.
        for pos, e in enumerate(fields):
            if e.field.pc < 0 and isinstance(e.key, int) and not e.hole:
                moved = [e, *fields[:pos], *fields[pos + 1 :]]
                for i in range(stop, 0, -1):
                    order = [*moved[:i], *holes, *moved[i:]]
                    if matches(order):
                        return replace(table, args=tuple(item.field for item in order))
    if capacity == 0 and fields and fields[-1].field.expand and len(fields) <= 32:
        # When every list member is supplied at runtime, a resize at
        # the final open call can discard a reserved name. Only use
        # indices inside that empty prefix and its first open slot.
        width = sum(e.field.kind != "pair" for e in fields)
        if width >= 2 and not any(isinstance(k, int) and k <= width for k in known):
            padding = [_hole(width, table.pc), _hole(1, table.pc)]
            for i in range(stop + 1):
                order = [*fields[:i], *padding, *holes, *fields[i:]]
                if matches(order):
                    return replace(table, args=tuple(e.field for e in order))
    # An isolated high array value can require another occupied slot
    # during a resize. The dump retains only the final hole, so the
    # overwritten constant cannot be recovered. Restrict this spelling
    # to a completely static template, explicitly mark the stand-in,
    # and require the compiler to clear it before creating the table.
    if (
        2 < capacity <= 8
        and len(fields) == capacity - 1
        and all(e.field.kind == "literal" and e.hole for e in fields[:-1])
        and fields[-1].field.kind == "literal"
        and not fields[-1].hole
        and all(isinstance(e.key, int) and e.key >= capacity for e in holes)
    ):
        seed = Expr("literal", ERASED_VALUE, pc=table.pc)
        temporary = _entry(Expr("pair", args=(Expr("literal", "1"), seed)))
        high = Expr("literal", str(capacity - 1))
        value = _entry(Expr("pair", args=(high, fields[-1].field)))
        order = [temporary, value, *holes, fields[0]]
        if matches(order):
            return replace(table, args=tuple(e.field for e in order))
    return table


def restore_layout(table: Expr, capacity: int, *, dump_nil_keys: bool = False) -> Expr:
    """Move only distinct, static keyed numbers. Never exchange two evaluations."""
    if len(table.args) > 512 or not any(
        f.kind == "pair" and not f.text and f.pc < 0 and f.args[0].text.isdecimal()
        for f in table.args
    ):
        return table
    entries = [_entry(f) for f in table.args]

    def score(order: list[_Entry]) -> int | None:
        size, holes = _layout(order, reuse_holes=False)
        if size != capacity:
            return None
        if holes and _layout(order, reuse_holes=True)[0] != capacity:
            return None
        return holes

    if score(entries) is not None:
        return table
    # Explicit nil records can be artifacts of displaying an array with
    # holes before a shorter TSETM prefix. Only drop synthetic padding.
    entries = [
        field
        for field in entries
        if not (
            field.hole
            and isinstance(field.key, int)
            and (not dump_nil_keys or field.key < capacity)
            and field.field.pc < 0
            and field.field.args[-1].pc == table.pc
        )
    ]
    keys: list[_Entry] = []
    fixed: list[_Entry] = []
    for entry in entries:
        if (
            isinstance(entry.key, int)
            and entry.key > 0
            and entry.field.pc < 0
            and entry.static
            and not entry.hole
        ):
            keys.append(entry)
        else:
            fixed.append(entry)
    if not keys or len({e.key for e in keys}) != len(keys):
        return table
    # A large sparse constant map must not cause unbounded search.
    # Try boundaries nearest the existing record group first.
    end = len(fixed) - int(bool(fixed and fixed[-1].field.expand))
    first = entries.index(keys[0])
    positions = sorted(range(end + 1), key=lambda i: abs(i - first))
    best = None
    result = table

    def candidates() -> Iterator[list[_Entry]]:
        for at in positions[: min(64, 16384 // len(entries))]:
            yield [*fixed[:at], *keys, *fixed[at:]]
            if 1 < len(keys) <= 8:
                yield [*fixed[:at], *reversed(keys), *fixed[at:]]
                if len(entries) <= 12:
                    # A hash may start with the most distant indices,
                    # with a Boolean or string key between them.
                    high = sorted(keys, key=lambda e: int(e.key or 0), reverse=True)
                    for split in range(len(high)):
                        yield [
                            *fixed[:at],
                            *high[:split],
                            *fixed[at:end],
                            *high[split:],
                            *fixed[end:],
                        ]
        # A string key already present in TDUP can delay a numeric
        # rehash by reserving storage between two array writes.
        if len(entries) <= 16:
            names = [e for e in fixed if e.field.pc < 0 and isinstance(e.key, str)]
            rest = [e for e in fixed if e not in names]
            if names and not {e.key for e in names}.intersection(e.key for e in rest):
                stop = len(rest) - int(bool(rest and rest[-1].field.expand))
                for at in range(stop + 1):
                    for group in ([*names, *keys], [*keys, *names]):
                        yield [*rest[:at], *group, *rest[at:]]

    for candidate in candidates():
        cost = score(candidate)
        if cost is not None and (best is None or cost < best):
            result = replace(table, args=tuple(item.field for item in candidate))
            best = cost
            if not cost:
                break
    if best is None and not table.args[-1].expand and 1 < capacity <= 2047:
        # Out-of-order dynamic writes rule out making them positional.
        # Populate the observed array with constants and holes instead.
        width = sum(e.field.kind != "pair" for e in entries)
        array = {
            e.key: e.field.args[-1]
            for e in keys
            if isinstance(e.key, int) and width < e.key < capacity
        }
        if array:
            remaining = [e for e in entries if not (e.field.pc < 0 and e.key in array)]
            hole = Expr("literal", "nil", pc=table.pc)
            filler = [_entry(array.get(i, hole)) for i in range(width + 1, capacity)]
            last = max(
                (i + 1 for i, e in enumerate(remaining) if e.field.kind != "pair"), default=0
            )
            for at in (last, len(remaining)):
                candidate = [*remaining[:at], *filler, *remaining[at:]]
                if score(candidate) is not None:
                    return replace(table, args=tuple(item.field for item in candidate))
    if best is None and 2 < capacity <= 256 and table.args[-1].expand and len(entries) <= 32:
        # The list can reserve its slots before explicit constants
        # fill them. Both forms retain the TSETM offset and runtime order.
        reserved = []
        values = []
        ordinal = 0
        for e in fixed[:-1]:
            if e.field.kind != "pair":
                ordinal += 1
                if e.static and not e.hole:
                    values.append(
                        _entry(Expr("pair", args=(Expr("literal", str(ordinal)), e.field)))
                    )
                    reserved.append(_entry(Expr("literal", "nil", pc=table.pc)))
                    continue
            reserved.append(e)
        if values and all(isinstance(e.key, int) and e.key > ordinal for e in keys):
            for at in range(len(reserved) + 1):
                candidate = [*reserved[:at], *keys, *reserved[at:], *values, fixed[-1]]
                if score(candidate) is not None or (
                    dump_nil_keys
                    and not any(isinstance(e.key, str) for e in candidate)
                    and _layout(candidate, reuse_holes=False, nil_keys=set())[0] == capacity
                ):
                    return replace(table, args=tuple(e.field for e in candidate))
        # A sparse array can extend beyond the TSETM prefix. An explicit
        # hole can trigger the resize that put an outlying key in that
        # array. An implicit nil would change the open call's offset.
        implicit = sum(e.field.kind != "pair" for e in entries)
        used = {e.key for e in entries}
        index = next((i for i in range(capacity - 2, implicit - 1, -1) if i not in used), None)
        if index is not None:
            padding = _hole(index, table.pc)
            for at in positions:
                order = [*fixed[:at], *keys, *fixed[at:]]
                for i in (len(order) - 1, at, at + len(keys)):
                    candidate = [*order[:i], padding, *order[i:]]
                    if score(candidate) is not None:
                        return replace(table, args=tuple(item.field for item in candidate))
            if len(entries) <= 12 and len(keys) > 1 and implicit == 2:
                # With a single list hole and an open tail there can be
                # two resizes. The hole can cross computed fields without
                # moving any evaluation or changing the prefix width.
                gap = next(e for e in fixed if e.field.kind != "pair")
                if gap.hole:
                    records = [e for e in fixed[:-1] if e is not gap]
                    for cut in range(len(records), -1, -1):
                        for at in range(cut + 1):
                            candidate = [
                                *records[:at],
                                keys[0],
                                *records[at:cut],
                                gap,
                                *records[cut:],
                                *keys[1:],
                                padding,
                                fixed[-1],
                            ]
                            if score(candidate) is not None:
                                return replace(table, args=tuple(e.field for e in candidate))
        # Slot zero also contributes to LuaJIT's array allocation,
        # independently of the number of positional results.
        if 0 not in used:
            candidate = [_hole(0, table.pc), *entries]
            if score(candidate) is not None:
                return replace(table, args=tuple(item.field for item in candidate))
        # Two absent numeric slots may be needed to trigger the growth
        # of a small sparse array. Avoid dependence on a string hash.
        if implicit == 1 and not any(isinstance(e.key, str) for e in entries):
            gaps = [i for i in range(capacity - 2, 0, -1) if i not in used]
            if len(gaps) >= 2:
                padding_pair = [_hole(i, table.pc) for i in gaps[:2]]
                candidate = [*entries[:-1], *padding_pair, entries[-1]]
                if _layout(candidate, reuse_holes=False)[0] == capacity:
                    return replace(table, args=tuple(e.field for e in candidate))
    return result
