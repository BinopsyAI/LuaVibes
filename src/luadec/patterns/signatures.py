"""Versioned compiler evidence. Normalization never changes instruction operands."""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

from ..chunk.prototype import Chunk, Constant, Prototype
from ..jit.reader import BITOPS, FR2, CData, Child, JitPrototype, Table
from ..luau import LuauChunk, LuauPrototype
from ..stack.model import StackPrototype


def profile(chunk: Chunk) -> str:
    """Wire features only. Never infer an OS, CPU, compiler patch or optimization level."""
    h = chunk.header
    if chunk.is_luau:
        return h.version
    if chunk.is_jit:
        return h.version + (" FR2" if h.dump_flags & FR2 else " FR1")
    version = "2.5-3.0" if h.variant == "stack-25" else h.version
    label = "Lua " + version
    if version == "3.2":
        label += " native" if h.number_size else " text"
    if h.numeric32:
        return label + " float32" + (" int32" if h.integer_size else "")
    if not chunk.is_stack and h.variant != "standard":
        label += " " + h.variant
    # Do not transfer decisions to different numeric builds. Pointer and
    # instruction storage widths disappear after decoding.
    standard = 4 if version < "3.1" else 0 if version == "3.2" and not h.number_size else 8
    if h.integral or h.number_size != standard or (version >= "5.3" and h.integer_size != 8):
        label += (
            f" {'int' if h.integral else 'float'}{h.number_size * 8}/i{(h.integer_size or 0) * 8}"
        )
    return label


def _value(x: Constant) -> object:
    # Byte strings have no implicit text encoding. Floats include the sign
    # of zero, and neither an integral float nor a bool is an integer key.
    if isinstance(x, bytes):
        return "s" + x.hex()
    if isinstance(x, float):
        return "f" + struct.pack(">d", x).hex()
    return x


def _object(x: bytes | Child | CData | Table) -> object:
    if isinstance(x, Table):
        return ["table", [_value(v) for v in x.array], [[_value(k), _value(v)] for k, v in x.pairs]]
    if isinstance(x, CData):
        return [x.kind, x.bits]
    if isinstance(x, Child):
        return ["child", x.index]
    return _value(x)


def _frame(p: Prototype) -> dict[str, Any]:
    body: dict[str, Any] = {
        "frame": (p.params, p.flags, p.stack),
        "captures": [(u.instack, u.index, u.kind) for u in p.upvalues],
        "constants": [_value(x) for x in p.constants],
    }
    if isinstance(p, StackPrototype):
        # Compare the decoded references, not serialized pointers or the
        # writer's relocation chains. Line opcodes inside code stay present.
        body.update(
            pools=p.pools,
            children=p.constant_children,
            rows=[
                (
                    r.name,
                    [_value(v) for v in r.args],
                    r.implicit,
                    r.constants,
                    r.target,
                    r.child,
                    r.upvalue,
                    r.captures,
                )
                for r in p.rows
            ],
        )
    else:
        body["words"] = p.code
    if isinstance(p, JitPrototype):
        body["objects"] = [_object(obj) for obj in p.objects]
    if isinstance(p, LuauPrototype):
        body.update(
            id=p.index,
            flags=p.proto_flags,
            special=p.special,
            children=[q.index for q in p.children if isinstance(q, LuauPrototype)],
            feedback=p.feedback,
            cost=p.cost,
            type_info=p.type_info.hex(),
        )
    return body


def decoded(chunk: Chunk) -> dict[str, Any]:
    """Canonical program data, independent of source names and debug tables."""
    doc: dict[str, Any] = {"functions": [(path, _frame(p)) for path, p in chunk.main.walk()]}
    if chunk.is_jit:
        doc["bitops"] = chunk.header.dump_flags & BITOPS
    if isinstance(chunk, LuauChunk):
        doc.update(
            types=chunk.type_version, userdata={k: v.hex() for k, v in chunk.userdata.items()}
        )
    return doc


def fingerprint(chunk: Chunk) -> str:
    """Hash the complete decoded program, including nested prototypes and their pools."""
    raw = json.dumps(decoded(chunk), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()
