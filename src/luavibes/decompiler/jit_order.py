"""Recover literal field order in LuaJIT string templates written in node order.

LuaJIT 2.0 and 2.1 beta3 inserted constants and dynamic field names into a
temporary table and wrote the nodes backwards. The earlier writers omitted
dynamic reservations. Model only string keys and keep runtime stores in order.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from itertools import combinations, permutations

from ..analysis import SSA, Value
from ..chunk.prototype import Chunk, Prototype
from ..jit.reader import JitPrototype, Table
from ..literals import literal
from .ast import Expr, Statement

_MASK = (1 << 32) - 1
_MAX_KEYS = 256
_MAX_ORDER_TRIALS = 300


def physical_order(chunk: Chunk) -> bool:
    """Select the known little-endian physical table order."""
    if chunk.header.endian != "little":
        return False
    if chunk.version == "LuaJIT 2.0":
        return True
    if chunk.version != "LuaJIT 2.1":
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
    """Little-endian string-table index in LuaJIT 2.0 and 2.1 beta3 (lj_str.c)."""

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


def _nodes(order: list[int], buckets: list[int], *, capacity: int = 2) -> list[int]:
    """Replay insertions and resizes. A displaced node yields to the home key."""
    slots = [-1] * capacity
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


def _match(
    keys: list[bytes], constants: list[int], saved: list[int] | None = None
) -> list[int] | None:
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
    serialized = constants if saved is None else saved
    visible = set(serialized)
    homes = [i for i in _homes(buckets, serialized, count) if i in static]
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
        dumped = [i for i in _nodes(inserted, buckets) if i in visible]
        if dumped == serialized:
            return order
        # Equal buckets at the final capacity also coincide at every
        # earlier capacity. Only interchange whole literal key/value pairs.
        if all(
            a == b or (a in static and b in static and buckets[a] == buckets[b])
            for a, b in zip(dumped, serialized, strict=True)
        ):
            swap = dict(zip(dumped, serialized, strict=True))
            return [swap.get(i, i) for i in order]
    return None


def _iterated_tables(p: Prototype, ssa: SSA, *, named_only: bool = False) -> set[Value]:
    """Trace generic-for state and direct iteration arguments back to their producers."""
    pending: list[Value] = []
    sources = {
        phi.value: tuple(phi.incoming.values())
        for group in ssa.phis.values()
        for phi in group.values()
    }
    iterators: set[Value] = set()
    calls: list[tuple[Value, Value]] = []
    states: dict[Value, tuple[Value, ...]] = {}
    code = ssa.cfg.code
    rebound: set[bytes] = set()
    if named_only:
        # Independent phi arms can associate a function with a table it
        # never receives. Keep direct aliases for this diagnostic.
        sources.clear()
        rebound.update(
            key
            for instr in code
            if instr.name == "SETGLOBAL" and isinstance(key := p.constants[instr.bx], bytes)
        )
    for op in code:
        reads, writes = ssa.reads[op.pc], ssa.writes[op.pc]
        if (
            op.name == "GETGLOBAL"
            and op.a in writes
            and op.bx < len(p.constants)
            and p.constants[op.bx] in (b"pairs", b"next")
            and p.constants[op.bx] not in rebound
        ):
            iterators.add(writes[op.a])
        elif op.name == "MOVE" and op.a in writes and op.b in reads:
            sources[writes[op.a]] = (reads[op.b],)
        elif op.name == "JMP" and op.pc and (test := code[op.pc - 1]).test_copy:
            # A successful LuaJIT TESTSET copies on the following jump.
            if test.a in writes and test.b in reads:
                sources[writes[test.a]] = (reads[test.b],)
        elif op.name == "TFORLOOP" and op.a + 1 in reads:
            if not named_only:
                pending.append(reads[op.a + 1])
            elif op.a in reads:
                # The direct iterator form "for k in next, t do".
                calls.append((reads[op.a], reads[op.a + 1]))
        elif op.name in ("CALL", "TAILCALL"):
            arg = reads.get(op.a + 1 + p.call_gap)
            if arg is None:
                continue
            if op.a in reads:
                calls.append((reads[op.a], arg))
            if op.c == 4 and op.a + 1 in writes:
                # An iterator factory provides the state as its second result.
                states[writes[op.a + 1]] = (arg,)
    # Propagate iterator identity through aliases and joins. Keep factory
    # results out of this graph: their contents are only relevant as state.
    aliases: dict[Value, list[Value]] = defaultdict(list)
    for dest, inputs in sources.items():
        for value in inputs:
            aliases[value].append(dest)
    queue = list(iterators)
    while queue:
        for alias in aliases.get(queue.pop(), ()):
            if alias not in iterators:
                iterators.add(alias)
                queue.append(alias)
    pending.extend(arg for callee, arg in calls if callee in iterators)
    if not named_only:
        sources.update(states)
    seen: set[Value] = set()
    while pending:
        entry = pending.pop()
        if entry not in seen:
            seen.add(entry)
            pending.extend(sources.get(entry, ()))
    return seen


def iterated_records(p: Prototype, ssa: SSA) -> list[int]:
    """Locate records with multiple named keys reaching a known traversal call."""
    if not p.jit_tables or not any(k in (b"pairs", b"next") for k in p.constants):
        return []
    observed = _iterated_tables(p, ssa, named_only=True)
    sites = []
    for pc in p.jit_tables:
        reg = ssa.cfg.code[pc].a
        owner = ssa.writes[pc].get(reg)
        if owner is None or owner not in observed:
            continue
        names = {k for k, v in p.templates.get(pc, ()) if isinstance(k, bytes) and v is not None}
        for at in ssa.uses.get(owner, ()):
            op = ssa.cfg.code[at]
            # Later writes can postdate the traversal. Only examine the
            # initial writes before the first read or escape of this value.
            if (
                op.name != "SETTABLE"
                or op.a != reg
                or ssa.reads[at].get(reg) != owner
                or ssa.cfg.owner[at] != ssa.cfg.owner[pc]
            ):
                break
            if op.b >= op.rk_base and isinstance(key := p.constants[op.b - op.rk_base], bytes):
                value = ssa.reads[at].get(op.c)
                if value is not None and value in ssa.constants and ssa.constants[value] is None:
                    names.discard(key)
                else:
                    names.add(key)
        if len(names) >= 2:
            sites.append(pc)
    return sorted(sites)


class LegacyOrder:
    """Check physical evidence while keeping all normal ownership and alias guards."""

    def __init__(self, p: Prototype, ssa: SSA, *, live: bool = False):
        self.p = p
        self.ssa = ssa
        self.live = live
        self.iterated = _iterated_tables(p, ssa)
        self.iteration_sites: set[int] = set()
        self.live_sites: set[int] = set()
        self.unmatched_live_sites: set[int] = set()
        self.insertions: set[int] = set()
        self.nested_sites: set[int] = set()
        # Charge each layout by the number of fields it simulates. All
        # nested records in this frame draw from the same allowance.
        self.order_budget = 1 << 19
        self.templates: dict[int, list[bytes]] = {}
        self.reserved: dict[int, set[bytes]] = {}
        self.stores: set[int] = set()
        self.changed: set[int] = set()
        for pc, fields in p.templates.items():
            if not 2 <= len(fields) <= _MAX_KEYS or p.jit_tables[pc].capacity:
                continue
            keys = [k for k, _ in fields if isinstance(k, bytes)]
            if len(keys) != len(fields) or len(set(keys)) != len(keys):
                continue
            reserved = {k for k, v in fields if isinstance(k, bytes) and v is None}
            self.templates[pc] = keys
            if reserved:
                self.reserved[pc] = reserved
                continue
            mask = (1 << (len(keys) - 1).bit_length()) - 1
            buckets = [_bucket(k) & mask for k in keys]
            if len(_homes(buckets, list(range(len(keys))), len(keys))) < len(set(buckets)):
                # A missing home key rules out a table of just these
                # constants in every insertion order.
                self._reservations(pc, keys)

    def returned_tree(self) -> set[int]:
        """A complete LuaJIT 2.0 literal can occupy a stack of private constructors."""
        p, ssa = self.p, self.ssa
        code = ssa.cfg.code
        if (
            self.live
            or p.locals
            or len(code) < 4
            or len(code) > 4096
            or not (first := p.jit_tables.get(0))
            or not first.dump_nil_keys
            or not any(h.previous_object_pc > p.native_pcs[pc] for pc, h in p.jit_tables.items())
            or code[-1].name != "RETURN"
            or code[-1].b != 2
            or code[-1].a != p.params
        ):
            return set()
        # Every child is consumed exactly once into the immediately lower
        # table. Do not cross a table read, branch, copy or outside alias.
        stack: list[int] = []
        names: dict[int, set[bytes]] = {}
        sizes: dict[int, int] = {}
        stored: dict[int, list[bytes]] = defaultdict(list)
        newest: dict[int, int] = {}
        interned: set[int] = set()
        skip = -1
        for op in code[:-1]:
            if op.pc <= skip:
                continue
            if op.name == "LOADK" and op.pc + 3 < len(code):
                # A computed string can be a leaf too. The two operands
                # occupy fresh slots, and neither sees the parent table.
                lookup, concat, store = code[op.pc + 1 : op.pc + 4]
                if (
                    op.a != p.params + len(stack)
                    or not isinstance(p.constants[op.bx], bytes)
                    or (lookup.name, lookup.a) != ("GETGLOBAL", op.a + 1)
                    or (concat.name, concat.a, concat.b, concat.c)
                    != ("CONCAT", op.a, op.a, op.a + 1)
                    or store.name != "SETTABLE"
                    or store.c != op.a
                ):
                    return set()
                stack.append(op.pc)
                newest[op.pc] = max(
                    p.jit_gc_slots.get(p.native_pcs[at], -1) for at in (op.pc, lookup.pc)
                )
                skip = concat.pc
                continue
            if op.name == "NEWTABLE":
                if op.a != p.params + len(stack) or len(stack) > 60 or op.pc not in p.jit_tables:
                    return set()
                stack.append(op.pc)
                newest[op.pc] = p.jit_gc_slots.get(p.native_pcs[op.pc], -1)
                continue
            if (
                op.name != "SETTABLE"
                or len(stack) < 2
                or op.c != op.a + 1
                or op.c != p.params + len(stack) - 1
                or op.b < op.rk_base
            ):
                return set()
            child = stack.pop()
            parent = stack[-1]
            newest[parent] = max(newest[parent], newest[child])
            key = p.constants[op.b - op.rk_base]
            hint = p.jit_tables[parent]
            if isinstance(key, bytes):
                if parent not in p.templates or hint.capacity:
                    return set()
                if parent not in names:
                    names[parent] = {
                        k for k, v in p.templates[parent] if isinstance(k, bytes) and v is not None
                    }
                    if len(names[parent]) != len(p.templates[parent]):
                        return set()
                if key in names[parent]:
                    return set()
                # A fresh assignment name would have been interned before the
                # child. For constructor syntax both the child and its parent
                # already have a pool slot when the new name is first used.
                slot = p.jit_gc_slots.get(p.native_pcs[op.pc])
                if slot is None or (slot not in interned and slot <= newest[parent]):
                    return set()
                interned.add(slot)
                newest[parent] = max(newest[parent], slot)
                names[parent].add(key)
                stored[parent].append(key)
            elif type(key) is int:
                if (
                    parent in p.templates
                    or hint.hash_bits
                    or not 0 < key < hint.capacity
                    or key != sizes.get(parent, 0) + 1
                ):
                    return set()
                sizes[parent] = key
            else:
                return set()
        if stack != [0]:
            return set()
        # Older writers drop dynamic placeholders. Check that the parser
        # can still reproduce the serialized order of every literal group
        # after inserting the omitted keys in their actual write order.
        for pc, fields in stored.items():
            static = self.templates.get(pc)
            if not static:
                continue
            first_field = int(p.jit_tables[pc].previous_object_pc > p.native_pcs[pc])
            keys = [*fields[:first_field], *static, *fields[first_field:]]
            fixed = list(range(first_field, first_field + len(static)))
            order = _match(keys, fixed)
            if order is None or (order[0] != 0 and first_field):
                return set()
        return set(names)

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

    def arrange(self, pc: int, table: Expr, *, delayed: bool = False) -> Expr:
        keys = self.templates.get(pc)
        if not keys or not len(keys) <= len(table.args) <= _MAX_KEYS:
            return table
        reserved = self.reserved.get(pc, set())
        extra = delayed and len(keys) != len(reserved) + 1
        if delayed and not reserved:
            return table
        if extra and (
            self.live
            or not self.p.jit_tables[pc].dump_nil_keys
            or self.ssa.writes[pc].get(self.ssa.cfg.code[pc].a) in self.iterated
        ):
            return table
        ids = {literal(k, "5.1"): i for i, k in enumerate(keys)}
        inputs: list[bytes] = []
        reserved_positions: dict[bytes, int] = {}
        positions = [-1] * len(keys)
        for i, field in enumerate(table.args):
            if field.kind != "pair" or (not field.text and field.args[0].kind != "literal"):
                return table
            text = f'"{field.text}"' if field.text else field.args[0].text
            if field.pc < 0:
                if (index := ids.get(text)) is None or field.args[-1].kind != "literal":
                    return table
                if keys[index] in reserved:
                    return table
                positions[index] = i
                inputs.append(keys[index])
            else:
                raw = self._name(field.pc)
                if raw is None or text != literal(raw, "5.1"):
                    return table
                if reserved:
                    # Only a folded dynamic value proves a live parser
                    # placeholder. An explicit nil can disappear on resize.
                    if (
                        raw not in reserved
                        or raw in reserved_positions
                        or field.args[-1].kind == "literal"
                    ):
                        return table
                    reserved_positions[raw] = i
                inputs.append(raw)
        if reserved_positions.keys() != reserved:
            return table
        constants = [positions[i] for i, key in enumerate(keys) if key not in reserved]
        if -1 in constants:
            return table
        iterated = self.ssa.writes[pc].get(self.ssa.cfg.code[pc].a) in self.iterated
        live_order = None
        if len(constants) == len(inputs):
            # The reader allocates the full hash part and inserts the wire
            # pairs in order. The parser grows its table as it reads fields.
            # A matching dump can therefore visit keys in a different order
            # when the source is run directly. Model both allocations.
            capacity = 1 << (len(keys) - 1).bit_length()
            buckets = [_bucket(k) & (capacity - 1) for k in inputs]
            loaded = _nodes(constants, buckets, capacity=capacity)
            if loaded != constants:
                self.iteration_sites.add(pc)
                if self.live or iterated:
                    # Keep executable order when iteration is locally visible.
                    # A consumer outside this frame can also request it.
                    live_order = _match(inputs, loaded)
                    if live_order is None:
                        self.unmatched_live_sites.add(pc)
                    else:
                        self.live_sites.add(pc)
                        # Recompiling this spelling serializes the live
                        # nodes. If the reader permutes them again, prefer
                        # TNEW and replay the original insertions at run time.
                        if _nodes(loaded, buckets, capacity=capacity) != loaded:
                            self.unmatched_live_sites.add(pc)
        saved = (
            [
                reserved_positions[key] if key in reserved else positions[i]
                for i, key in enumerate(keys)
            ]
            if reserved
            else None
        )
        if saved is not None and len(constants) == 1:
            order = self._single_reserved_field(pc, table, inputs, constants[0], saved)
        else:
            order = live_order if live_order is not None else _match(inputs, constants, saved)
        if (
            order is None
            and saved is None
            and self.p.jit_tables[pc].dump_nil_keys
            and not self.live
            and not iterated
        ):
            order = self._reorder_literals(inputs, constants)
        if (
            saved is not None
            and len(constants) >= 2
            and self.p.jit_tables[pc].dump_nil_keys
            and not self.live
            and not iterated
        ):
            if extra and order and (order[0] in constants) != (0 in constants):
                order = None
            if order is None:
                order = self._interleave_constants(pc, table, inputs, constants, saved)
        if order is None or order == list(range(len(inputs))):
            return table
        if pc not in self.live_sites:
            self.changed.add(pc)
        return replace(table, args=tuple(table.args[i] for i in order))

    def _reorder_literals(self, keys: list[bytes], constants: list[int]) -> list[int] | None:
        """Search nearby literal orders when the writer omitted dynamic reservations."""
        count = len(keys)
        if not 3 <= len(constants) <= 8 or count - len(constants) > 3 or len(set(keys)) != count:
            return None
        static = set(constants)
        dynamic = [i for i in range(count) if i not in static]
        leading = min(constants)
        mask = (1 << (count - 1).bit_length()) - 1
        buckets = [_bucket(key) & mask for key in keys]
        target = [buckets[i] for i in constants]
        # Literal keys sharing a final bucket collide at every earlier
        # capacity too. Search one representative of each bucket order.
        identities = [bucket if i in static else ~i for i, bucket in enumerate(buckets)]
        seen: set[tuple[int, ...]] = set()
        ranked: list[tuple[int, list[int]]] = []

        def exhausted() -> bool:
            return len(seen) >= _MAX_ORDER_TRIALS or self.order_budget < count

        def check(order: list[int]) -> list[int] | None:
            if order[:leading] != dynamic[:leading] or order[leading] not in static:
                return None
            signature = tuple(identities[i] for i in order)
            if signature in seen or exhausted():
                return None
            seen.add(signature)
            self.order_budget -= count
            dumped = [i for i in _nodes(order, buckets) if i in static]
            score = sum(buckets[i] == want for i, want in zip(dumped, target, strict=True))
            if score == len(constants):
                matches = dict(zip(dumped, constants, strict=True))
                return [matches.get(i, i) for i in order]
            ranked.append((-score, order))
            return None

        ascending = sorted(constants, key=buckets.__getitem__)
        for literals in (constants, constants[::-1], ascending, ascending[::-1]):
            pending = iter(literals)
            placed = [next(pending) if i in static else i for i in range(count)]
            # Keep the prefix that determines when the parser interns TDUP.
            adjacent = [*dynamic[:leading], literals[0], *dynamic[leading:], *literals[1:]]
            for order in (placed, adjacent):
                if (match := check(order)) is not None:
                    return match
        # Expand the closest candidates by relocating one literal at a
        # time. The dynamic subsequence never moves relative to itself.
        for _ in range(4):
            best = sorted(ranked, key=lambda candidate: candidate[0])[:4]
            ranked.clear()
            for _, order in best:
                for old, item in enumerate(order):
                    if item not in static:
                        continue
                    others = order[:old] + order[old + 1 :]
                    for new in range(leading, count):
                        if exhausted():
                            return None
                        if new != old:
                            candidate = [*others[:new], item, *others[new:]]
                            if (match := check(candidate)) is not None:
                                return match
        return None

    def _interleave_constants(
        self, pc: int, table: Expr, keys: list[bytes], static: list[int], saved: list[int]
    ) -> list[int] | None:
        """Try literal placements without moving any runtime expression."""
        if not 2 <= len(static) <= 4 or len(keys) > 32 or len(keys) != len(saved):
            return None
        dynamic = [i for i in range(len(keys)) if i not in static]
        if not dynamic:
            return None
        first = table.args[dynamic[0]]
        native = self.p.native_pcs
        # A direct local cannot introduce an object before TDUP. A more
        # complex value must stay on the same side of the initial literal.
        free = (
            first.pc == pc + 1
            and native[first.pc] == native[pc] + 1
            and first.args[-1].kind == "reg"
            and self.ssa.cfg.code[first.pc].c < self.ssa.cfg.code[pc].a
        )
        buckets = [_bucket(k) for k in keys]
        capacity = 1 << (len(keys) - 1).bit_length()
        current = _nodes(list(range(len(keys))), buckets)
        if current == saved or current == _nodes(saved, buckets, capacity=capacity):
            return None
        for places in combinations(range(len(keys)), len(static)):
            if not free and ((places[0] == 0) != (0 in static)):
                continue
            for order in permutations(static):
                self.order_budget -= len(keys)
                if self.order_budget < 0:
                    return None
                candidate = dynamic.copy()
                for pos, index in zip(places, order, strict=True):
                    candidate.insert(pos, index)
                if _nodes(candidate, buckets) == saved:
                    return candidate
        return None

    def _single_reserved_field(
        self, pc: int, table: Expr, keys: list[bytes], static: int, saved: list[int]
    ) -> list[int] | None:
        """Place one literal without crossing the field that created the template."""
        if len(keys) != len(saved) or len(keys) < 2:
            return None
        first = table.args[0]
        hint = self.p.jit_tables[pc]
        native = self.p.native_pcs
        if static == 0:
            # A plain local stored immediately after TDUP introduces no
            # constant during evaluation. That field can allocate the
            # template even if its literal sibling comes later.
            item = table.args[1]
            if (
                not hint.dump_nil_keys
                or self.live
                or self.ssa.writes[pc].get(self.ssa.cfg.code[pc].a) in self.iterated
                or item.pc != pc + 1
                or native[item.pc] != native[pc] + 1
                or item.args[-1].kind != "reg"
                or self.ssa.cfg.code[item.pc].c >= self.ssa.cfg.code[pc].a
            ):
                return None
        elif not (native[pc] < hint.previous_object_pc <= native[first.pc] <= hint.next_object_pc):
            return None
        # The first dynamic name already allocated TDUP. After it, moving
        # this constant leaves every runtime write and GC operand in order.
        # Compare the entire serialized hash, including occupied nil keys.
        buckets = [_bucket(key) for key in keys]
        capacity = 1 << (len(keys) - 1).bit_length()
        loaded = _nodes(saved, buckets, capacity=capacity)
        if loaded != saved and (static or _nodes(list(range(len(keys))), buckets) == loaded):
            # Preserve a source order that already agrees with the
            # loaded table when the wire order would disagree.
            return None
        dynamic = [i for i in range(len(keys)) if i != static]
        positions = [static, *range(1, static), *range(static + 1, len(keys))]
        for position in positions:
            order = [*dynamic[:position], static, *dynamic[position:]]
            if _nodes(order, buckets) == saved:
                return order
        return None

    def restore_insertions(self, items: list[Statement]) -> None:
        """Replay the loader's writes when growing a literal cannot model them."""
        if not self.unmatched_live_sites:
            return
        # A computed string key needs two scratch slots and can move
        # both keys and values from a template to the constant pools.
        fields = sum(map(len, self.p.templates.values()))
        if (
            self.p.stack + 2 >= 250
            or len(self.p.constants) + len(self.p.jit_gc_slots) + 2 * fields + 1 >= 1 << 16
        ):
            return
        for item in items:
            for stmt in item.walk():
                rhs = []
                for expr in stmt.rhs:
                    for node in expr.walk():
                        if node.kind != "table" or node.pc not in self.unmatched_live_sites:
                            continue
                        table = self._insertions(node)
                        if table is not None:
                            expr = expr.substitute(node, table)
                            self.insertions.add(node.pc)
                            self.changed.discard(node.pc)
                    rhs.append(expr)
                stmt.rhs = tuple(rhs)

    def _insertions(self, node: Expr) -> Expr | None:
        keys = self.templates[node.pc]
        if len(keys) != len(node.args):
            return None
        values = {}
        for field in node.args:
            if (
                field.kind != "pair"
                or field.pc >= 0
                or field.args[-1].kind != "literal"
                or (not field.text and field.args[0].kind != "literal")
            ):
                return None
            key = f'"{field.text}"' if field.text else field.args[0].text
            values[key] = field.args[-1]
        order = [literal(k, "5.1") for k in keys]
        if values.keys() != set(order):
            return None
        # Concatenating two strings preserves the key bytes and emits
        # TNEW plus ordered TSETV writes at the full hash capacity.
        empty = Expr("literal", '""')
        fields = []
        for key in order:
            index = Expr("concat", args=(Expr("literal", key), empty))
            fields.append(Expr("pair", args=(index, values[key])))
        return replace(node, args=tuple(fields))
