"""Structural deltas between existing chunks. Neither operand is executed or compiled."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import zip_longest

from ..chunk.prototype import Chunk, Prototype
from ..comparison import compatible, scalar
from ..disassembler import listing
from ..jit.reader import BITOPS
from ..luau import LuauChunk, LuauPrototype
from ..stack.model import StackPrototype
from .native import Record
from .selection import resolve, selected


def _debug(p: Prototype) -> tuple[object, ...]:
    return (
        p.source,
        p.line_defined,
        p.last_line,
        p.lines,
        p.locals,
        [u.name for u in p.upvalues],
        getattr(p, "debug_name", None),
        getattr(p, "registers", None),
        getattr(p, "local_events", None),
    )


def _extra(p: Prototype) -> tuple[object, ...]:
    if isinstance(p, LuauPrototype):
        return (
            p.proto_flags,
            p.type_info,
            p.cost,
            p.feedback,
            [c.index for c in p.children if isinstance(c, LuauPrototype)],
        )
    if isinstance(p, StackPrototype):
        return p.constant_children, p.pools
    return ()


def _instruction(p: Prototype, i: int) -> object:
    if isinstance(p, StackPrototype):
        # Old dumps contain relocated pointer placeholders and links.
        r = p.rows[i]
        return (r.name, r.operands, r.target, r.child)
    return p.code[i]


def _example(group: str, value: Record | None) -> object:
    if value is None:
        return None
    if group == "instructions":
        return {k: value[k] for k in ("offset", "word", "name", "operands")}
    return value


def _first(group: str, a: Record, b: Record, p: Prototype, q: Prototype) -> Record | None:
    left, right = a.get(group, []), b.get(group, [])
    for i, (x, y) in enumerate(zip_longest(left, right)):
        if x is not None and y is not None:
            if group == "instructions":
                equal = _instruction(p, i) == _instruction(q, i)
            elif (
                group == "constants"
                and not isinstance(p, (StackPrototype, LuauPrototype))
                and not isinstance(q, (StackPrototype, LuauPrototype))
            ):
                equal = scalar(p.constants[i]) == scalar(q.constants[i])
            else:
                # Keep integer/float and positive/negative zero distinct.
                equal = json.dumps(x, sort_keys=True, allow_nan=False) == json.dumps(
                    y, sort_keys=True, allow_nan=False
                )
            if equal:
                continue
        return dict(
            field=group,
            left_count=len(left),
            right_count=len(right),
            **({"pc": i + 1} if group == "instructions" else {"index": i}),
            left=_example(group, x),
            right=_example(group, y),
        )
    return None


def _header(c: Chunk) -> Record:
    return dict(sha256=c.sha256, header=asdict(c.header), offset=c.offset, length=c.length)


def difference(
    left: Chunk, right: Chunk, *, function: str | None = None, children: bool = True
) -> Record:
    """Compare decoded fields by prototype path, reporting metadata separately."""
    root, _ = resolve(left, function)
    a = dict(selected(left, root, children))
    # An inlined Luau child may have a canonical name outside its
    # referencing subtree. Apply the same native selection on both sides.
    found = root == "main" or any(path == root for path, _ in right.main.walk())
    b = dict(selected(right, root, children)) if found else {}
    source = {f["path"]: f for f in listing(left, function=root, children=children)["functions"]}
    other = (
        {f["path"]: f for f in listing(right, function=root, children=children)["functions"]}
        if found
        else {}
    )
    results: list[Record] = []
    layout = compatible(left, right)
    if left.is_jit:
        layout = layout and (left.header.dump_flags & BITOPS) == (right.header.dump_flags & BITOPS)
    if isinstance(left, LuauChunk) and isinstance(right, LuauChunk):
        layout = (
            layout and left.type_version == right.type_version and left.userdata == right.userdata
        )
    for path in dict.fromkeys([*a, *b]):
        if path not in a or path not in b:
            results.append(
                dict(
                    path=path,
                    status="added" if path in b else "removed",
                    differences=[],
                    debug_changed=None,
                )
            )
            continue
        p, q = a[path], b[path]
        changes = []
        for field in ("params", "flags", "stack"):
            x, y = getattr(p, field), getattr(q, field)
            if x != y:
                changes.append(dict(field=field, left=x, right=y))
        if len(p.children) != len(q.children):
            changes.append(dict(field="children", left=len(p.children), right=len(q.children)))
        bindings = [[(u.instack, u.index, u.kind) for u in r.upvalues] for r in (p, q)]
        if bindings[0] != bindings[1]:
            changes.append(dict(field="captures", left=bindings[0], right=bindings[1]))
        if _extra(p) != _extra(q):
            changes.append(dict(field="format_metadata"))
        for k in ("instructions", "constants", "objects"):
            change = _first(k, source[path], other[path], p, q)
            if change:
                changes.append(change)
        results.append(
            dict(
                path=path,
                status="changed" if changes else "equal",
                differences=changes,
                debug_changed=_debug(p) != _debug(q),
            )
        )
    same = layout and all(row["status"] == "equal" for row in results)
    return dict(
        schema="luavibes.diff.v1",
        left=_header(left),
        right=_header(right),
        same_input_bytes=left.sha256 == right.sha256 if left.sha256 and right.sha256 else None,
        compatible=layout,
        decoded_equal=same,
        functions=results,
    )


def difference_text(doc: Record) -> str:
    lines = [
        "Decoded fields " + ("match" if doc["decoded_equal"] else "differ"),
        "Input digests "
        + (
            "match"
            if doc["same_input_bytes"]
            else "differ"
            if doc["same_input_bytes"] is False
            else "unavailable"
        ),
    ]
    if not doc["compatible"]:
        lines.append("Different bytecode or numeric profiles")
    for f in doc["functions"]:
        lines.append(
            f"{f['path']} {f['status']}"
            + (", debug metadata changed" if f["debug_changed"] else "")
        )
        for change in f["differences"]:
            label = change["field"]
            if "pc" in change:
                label += f" at PC {change['pc']}"
            elif "index" in change:
                label += f" at index {change['index']}"
            if "left" in change:
                values = []
                for side in ("left", "right"):
                    text = json.dumps(change[side], ensure_ascii=True)
                    values.append(text[:180] + ("..." if len(text) > 180 else ""))
                label += "  " + " -> ".join(values)
            lines.append("  " + label)
    return "\n".join(lines)
