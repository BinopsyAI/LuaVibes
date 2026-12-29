"""Executable identity across containers, pointer widths, endianness and debug levels."""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Iterator

from .chunk.prototype import Chunk, Constant, Prototype
from .jit.reader import FR2, JitPrototype, Table


def scalar(value: Constant) -> tuple[type, object]:
    # True, integer 1 and floating 1.0 are different constants. Compare float
    # bits to retain signed zero and avoid NaN equality rules.
    return type(value), struct.pack(">d", value) if isinstance(value, float) else value


def compatible(left: Chunk, right: Chunk) -> bool:
    a, b = left.header, right.header
    return (
        (
            a.version == b.version
            or (
                a.variant == b.variant == "stack-25"
                and {a.version, b.version} <= {"2.5", "3.0", "2.5-3.0"}
            )
        )
        and a.integer_size == b.integer_size
        and a.number_size == b.number_size
        and a.integral == b.integral
        and left.is_jit == right.is_jit
        and (not left.is_jit or (a.dump_flags & FR2) == (b.dump_flags & FR2))
    )


def constants(p: Prototype) -> Iterator[Constant]:
    yield from p.constants
    if isinstance(p, JitPrototype):
        for obj in p.objects:
            if isinstance(obj, bytes):
                yield obj
            elif isinstance(obj, Table):
                yield from obj.array
                for key, value in obj.pairs:
                    yield key
                    yield value


def _objects(p: Prototype) -> Iterator[object]:
    if isinstance(p, JitPrototype):
        for obj in p.objects:
            if isinstance(obj, Table):
                yield (
                    tuple(map(scalar, obj.array)),
                    tuple((scalar(k), scalar(v)) for k, v in obj.pairs),
                )
            else:
                yield obj


def table_layout_changes(p: Prototype, q: Prototype) -> Counter[str]:
    """Explain placement differences without weakening executable identity."""
    counts: Counter[str] = Counter()
    if (
        not isinstance(p, JitPrototype)
        or not isinstance(q, JitPrototype)
        or p.code != q.code
        or len(p.objects) != len(q.objects)
    ):
        return counts

    def entry_key(key: Constant) -> tuple[type, object]:
        # Integer array indices are doubles in the hash part.
        if isinstance(key, float) and key.is_integer():
            key = int(key)
        return scalar(key)

    def inventory(t: Table) -> dict[tuple[type, object], tuple[type, object]] | None:
        entries = {}
        for key, value in t.entries():
            k = entry_key(key)
            if k in entries:
                return None
            entries[k] = scalar(value)
        return entries

    for left, right in zip(p.objects, q.objects, strict=True):
        if not isinstance(left, Table) or not isinstance(right, Table):
            continue
        a, b = inventory(left), inventory(right)
        if a is None or b is None:
            continue
        if a != b:
            nil = scalar(None)
            if {k: v for k, v in a.items() if v != nil} != {k: v for k, v in b.items() if v != nil}:
                continue
            counts["nil-reservations"] += 1
        if tuple(map(scalar, left.array)) != tuple(map(scalar, right.array)):
            counts["array-hash-storage"] += 1
        # Compare the relative order of keys that remain in both hash
        # parts. Resizing the array or adding a reservation can coexist
        # with a reorder and should not hide it.
        left_keys = [entry_key(k) for k, _ in left.pairs]
        right_keys = [entry_key(k) for k, _ in right.pairs]
        common = set(left_keys).intersection(right_keys)
        if [k for k in left_keys if k in common] != [k for k in right_keys if k in common]:
            counts["hash-order"] += 1
    return counts


def changes(p: Prototype, q: Prototype) -> list[str]:
    """Compare one prototype, including its executable upvalue descriptors."""
    result = []
    if (p.params, p.flags) != (q.params, q.flags):
        result.append("signature")
    if p.stack != q.stack:
        result.append("stack")
    if len(p.children) != len(q.children):
        result.append("children")
    if [(u.instack, u.index, u.kind) for u in p.upvalues] != [
        (u.instack, u.index, u.kind) for u in q.upvalues
    ]:
        result.append("captures")
    if p.code != q.code:
        result.append("instructions")
    if len(p.constants) != len(q.constants) or any(
        scalar(x) != scalar(y) for x, y in zip(p.constants, q.constants, strict=True)
    ):
        result.append("constants")
    if p.templates or q.templates:

        def template_data(
            frame: Prototype,
        ) -> dict[int, list[tuple[tuple[type, object], tuple[type, object]]]]:
            return {
                site: [(scalar(key), scalar(value)) for key, value in fields]
                for site, fields in frame.templates.items()
                if fields
            }

        if template_data(p) != template_data(q):
            result.append("templates")
    if p.extended_literals != q.extended_literals:
        result.append("extended-literals")
    if list(_objects(p)) != list(_objects(q)):
        result.append("objects")
    return result
