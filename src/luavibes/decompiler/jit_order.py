"""Recover literal field order for older LuaJIT 2.1 string templates.

The beta3 parser inserted constants and dynamic field names into a temporary
table. Its writer omitted the dynamic reservations and walked nodes backwards.
This module models that layout only for distinct string keys. Neither the
decoded template nor any runtime expression is changed.
"""

from __future__ import annotations

from dataclasses import replace

from ..analysis import SSA, Value
from ..chunk.prototype import Chunk, Prototype
from ..jit.reader import JitPrototype, Table
from ..literals import literal
from .ast import Expr

_MASK = (1 << 32) - 1
_MAX_KEYS = 256


def physical_order(chunk: Chunk) -> bool:
    """Look for an unsorted 2.1 dump with no reserved nil keys."""
    if chunk.version != "LuaJIT 2.1" or chunk.header.endian != "little":
        return False
    unsorted = False
    for _, p in chunk.main.walk():
        if not isinstance(p, JitPrototype):
            return False
        for obj in p.objects:
            if not isinstance(obj, Table):
                continue
            previous = b""
            for key, value in obj.pairs:
                if value is None:
                    return False
                if isinstance(key, bytes):
                    unsorted |= previous > key
                    previous = key
    return unsorted


def _bucket(key: bytes) -> int:
    """Little-endian string-table index used in LuaJIT 2.1.0-beta3 (lj_str.c)."""

    def mix(x: int, y: int, shift: int) -> int:
        y &= _MASK
        return ((x ^ y) - ((y << shift) | (y >> (32 - shift)))) & _MASK

    def word(at: int) -> int:
        return int.from_bytes(key[at : at + 4], "little")

    n = len(key)
    if not n:
        return 0
    if n < 4:
        first, middle, last, extra = key[0], key[n // 2], key[-1], 0
    else:
        first, middle, last, extra = word(0), word(n // 2 - 2), word(n - 4), word(n // 4 - 1)
    h = mix(n ^ last, middle, 14)
    a = mix(first, h, 11)
    b = mix(middle + extra, a, 25)
    return mix(h, b, 16)


def _nodes(order: list[int], buckets: list[int]) -> list[int]:
    """Replay insertions and resizes. A displaced node yields to the home key."""
    slots = [-1, -1]
    free = len(slots)

    def put(i: int) -> None:
        nonlocal free
        mask = len(slots) - 1
        at = buckets[i] & mask
        other = slots[at]
        if other >= 0:
            free -= 1
            while slots[free] >= 0:
                free -= 1
            if buckets[other] & mask == at:
                at = free
            else:
                slots[free] = other
        slots[at] = i

    for count, i in enumerate(order):
        if count == len(slots):
            old = slots
            free = count * 2
            slots = [-1] * free
            # Resizing reinserts the full old array in ascending slot order.
            for entry in old:
                put(entry)
        put(i)
    return [v for v in reversed(slots) if v >= 0]


def _homes(buckets: list[int], constants: list[int], count: int) -> list[int]:
    """Find literal home positions in a descending dump with elided reservations."""
    size = 1 << (count - 1).bit_length()
    homes = set(buckets)
    visible = {buckets[i] for i in constants}
    # Non-home entries occupy the highest remaining slots. Try assigning
    # the first of them to hidden reservations. Only the complete forward
    # simulation can confirm the resulting order for a mixed table.
    spare = [i for i in reversed(range(size)) if i not in homes]
    skip = count - len(constants) - len(homes - visible)
    used = sorted([*visible, *spare[skip : count - len(homes)]], reverse=True)
    return [
        i for i, slot in zip(constants, used, strict=True) if slot in homes and buckets[i] == slot
    ]


def _match(keys: list[bytes], constants: list[int]) -> list[int] | None:
    """Find a spelling that reproduces the complete serialized key sequence."""
    if not 2 <= len(constants) <= len(keys) <= _MAX_KEYS:
        return None
    direct = list(range(len(keys)))
    static = set(constants)
    dynamic = [i for i in direct if i not in static]
    # Repeated runtime writes reserve one node, even though every
    # expression must still be evaluated in its original position.
    first: dict[bytes, int] = {}
    for i in dynamic:
        first.setdefault(keys[i], i)
    for i in constants:
        if keys[i] in first:
            return None  # The same key is both static and dynamic.
        first[keys[i]] = i
    count = len(first)
    mask = (1 << (count - 1).bit_length()) - 1
    buckets = [_bucket(k) & mask for k in keys]
    homes = _homes(buckets, constants, count)
    occupied = set(homes)
    others = [i for i in constants if i not in occupied]
    choices = [direct]
    if not dynamic:
        choices.extend([homes + others, homes[::-1] + others])
    elif 0 not in static:
        # A child introduced the template. The remaining constants can
        # also follow all named stores without moving the first child.
        choices.extend([dynamic + constants, dynamic + homes + others])
    else:
        # A literal can establish the template before a named runtime
        # field, with the remaining literal fields parsed after it.
        choices.append([constants[0], *dynamic, *constants[1:]])
        if homes:
            choices.extend([homes + dynamic + others, homes + others + dynamic])
    for order in choices:
        inserted = [i for i in order if first[keys[i]] == i]
        dumped = [i for i in _nodes(inserted, buckets) if i in static]
        if dumped == constants:
            return order
        # Equal buckets at the final capacity also coincide at every
        # earlier capacity. Only interchange whole literal key/value pairs.
        if all(buckets[a] == buckets[b] for a, b in zip(dumped, constants, strict=True)):
            swap = dict(zip(dumped, constants, strict=True))
            return [swap.get(i, i) for i in order]
    return None


class LegacyOrder:
    """Check physical evidence while keeping all normal ownership and alias guards."""

    def __init__(self, p: Prototype, ssa: SSA):
        self.p = p
        self.ssa = ssa
        self.templates: dict[int, list[bytes]] = {}
        self.stores: set[int] = set()
        self.changed: set[int] = set()
        for pc, fields in p.templates.items():
            if not 2 <= len(fields) <= _MAX_KEYS or p.jit_tables[pc].capacity:
                continue
            keys = [k for k, v in fields if isinstance(k, bytes) and v is not None]
            if len(keys) != len(fields) or len(set(keys)) != len(keys):
                continue
            self.templates[pc] = keys
            mask = (1 << (len(keys) - 1).bit_length()) - 1
            buckets = [_bucket(k) & mask for k in keys]
            if len(_homes(buckets, list(range(len(keys))), len(keys))) < len(set(buckets)):
                # A missing home key rules out a table of just these
                # constants in every insertion order.
                self._reservations(pc, keys)

    def _name(self, pc: int) -> bytes | None:
        op = self.ssa.cfg.code[pc]
        if op.name == "SETTABLE" and op.b >= op.rk_base:
            key = self.p.constants[op.b - op.rk_base]
            if isinstance(key, bytes):
                return key
        return None

    def _child(self, value: Value, last: int) -> None:
        """An empty nested TDUP may reuse names already interned by a sibling."""
        start, end = self.ssa.lifetimes[value]
        uses = self.ssa.uses.get(value, [])
        if (
            self.p.templates.get(start) != []
            or end != last
            or self.ssa.writes[start].get(value[0]) != value
            or not 1 < len(uses) <= 32
            or uses[-1] != last
            or self.ssa.cfg.owner[start] != self.ssa.cfg.owner[last]
        ):
            return
        # Repeated runtime names are separate observable stores. Keep
        # all of them, in order. There are no literal fields to reorder
        # in this child.
        for pc in uses[:-1]:
            op = self.ssa.cfg.code[pc]
            if (
                op.a != value[0]
                or op.c == value[0]
                or self.ssa.reads[pc].get(op.a) != value
                or self._name(pc) is None
            ):
                return
        self.stores.update(uses[:-1])

    def _reservations(self, pc: int, keys: list[bytes]) -> None:
        cfg = self.ssa.cfg
        reg = cfg.code[pc].a
        value = self.ssa.writes[pc].get(reg)
        if not value:
            return
        # A bounded prefix of private writes may supply the omitted
        # placeholders. Stop at the first escape, alias or control edge.
        dynamic: list[bytes] = []
        writes: list[int] = []
        offset = int(self.p.jit_tables[pc].previous_object_pc > self.p.native_pcs[pc])
        constants = list(range(offset, offset + len(keys)))
        accepted = 0
        for at in self.ssa.uses.get(value, ()):
            op = cfg.code[at]
            if (
                not pc < at <= pc + 256
                or cfg.owner[pc] != cfg.owner[at]
                or len(writes) >= 32
                or self.ssa.reads[at].get(reg) != value
                or op.a != reg
                or op.c == reg
                or op.c >= op.rk_base
                or (name := self._name(at)) is None
                or name in keys
                or name in dynamic
            ):
                break
            dynamic.append(name)
            writes.append(at)
            inputs = [*dynamic[:offset], *keys, *dynamic[offset:]]
            order = _match(inputs, constants)
            if order is None:
                continue
            # Prefer a layout that keeps the constant run together in
            # its original position. A shorter prefix can match by
            # interleaving fields but leave later arguments detached.
            if all(offset <= order[i] < offset + len(keys) for i in constants):
                accepted = len(writes)
                break
            if not accepted:
                accepted = len(writes)
        self.stores.update(writes[:accepted])
        for store in writes[:accepted]:
            if (
                cfg.code[store].c == reg + 1
                and (child := self.ssa.reads[store].get(reg + 1))
                and child[1] > 0
            ):
                self._child(child, store)

    def arrange(self, pc: int, table: Expr) -> Expr:
        keys = self.templates.get(pc)
        if not keys or not len(keys) <= len(table.args) <= _MAX_KEYS:
            return table
        ids = {literal(k, "5.1"): i for i, k in enumerate(keys)}
        inputs: list[bytes] = []
        positions = [-1] * len(keys)
        for i, field in enumerate(table.args):
            if field.kind != "pair" or (not field.text and field.args[0].kind != "literal"):
                return table
            text = f'"{field.text}"' if field.text else field.args[0].text
            if field.pc < 0:
                if (index := ids.get(text)) is None or field.args[-1].kind != "literal":
                    return table
                positions[index] = i
                inputs.append(keys[index])
            else:
                raw = self._name(field.pc)
                if raw is None or text != literal(raw, "5.1"):
                    return table
                inputs.append(raw)
        if -1 in positions:
            return table
        order = _match(inputs, positions)
        if order is None or order == list(range(len(inputs))):
            return table
        self.changed.add(pc)
        return replace(table, args=tuple(table.args[i] for i in order))
