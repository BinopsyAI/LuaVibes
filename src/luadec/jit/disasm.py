"""Native LuaJIT disassembly, preserving GC and number pool indexes."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..chunk.prototype import Chunk, Constant
from ..errors import ChunkError
from ..inspection.selection import raw_prefix, selected
from ..literals import literal
from .opcodes import OBJECTS, PRIMITIVES, Op, check, decode
from .reader import CData, Child, JitPrototype, Table


def _quote(item: Constant) -> str:
    return literal(item, "5.1")


def _object(obj: bytes | CData | Child | Table) -> str:
    if isinstance(obj, Child):
        return f"prototype {obj.index}"
    if isinstance(obj, Table):
        entries = [f"[{k}]={_quote(v)}" for k, v in enumerate(obj.array) if v is not None]
        entries.extend(f"[{_quote(k)}]={_quote(v)}" for k, v in obj.pairs)
        return "{" + ", ".join(entries) + "}"
    if isinstance(obj, CData):
        return obj.kind + "(" + ", ".join(f"0x{n:08x}" for n in obj.bits) + ")"
    return _quote(obj)


def _object_json(obj: bytes | CData | Child | Table) -> dict[str, Any]:
    from ..disassembler import _constant

    if isinstance(obj, Child):
        return {"type": "prototype", "index": obj.index}
    if isinstance(obj, Table):
        return {
            "type": "table",
            "array": [_constant(v, "5.1") for v in obj.array],
            "pairs": [[_constant(k, "5.1"), _constant(v, "5.1")] for k, v in obj.pairs],
        }
    if isinstance(obj, CData):
        return {"type": obj.kind, "bits": list(obj.bits)}
    return _constant(obj, "5.1")


def _description(p: JitPrototype, i: Op) -> str:
    if i.name.startswith("UNKNOWN"):
        return f"unknown opcode {i.word & 255}"
    try:
        check(p, i)
    except ChunkError as e:
        return f"invalid: {e}"
    details = []
    for mode, index in zip(i.modes, (i.a, i.b, i.arg), strict=True):
        if mode in ("var", "dst", "base", "rbase"):
            prefix = "write " if mode == "dst" else "read " if mode == "var" else "base "
            details.append(f"{prefix}R{index}")
        elif mode == "uv":
            uv = p.upvalues[index]
            details.append(f"U{index}" + ("=" + _quote(uv.name) if uv.name else ""))
        elif mode in OBJECTS:
            item = p.objects[index]
            text = (
                f"table ({len(item.array)} array slots, {len(item.pairs)} fields)"
                if isinstance(item, Table)
                else _object(item)[:180]
            )
            details.append(f"GC{index}={text}")
        elif mode == "num":
            value = p.constants[index]
            if i.name == "TSETM" and isinstance(value, (int, float)):
                details.append(f"first index {int(value - 2**52)}")
            else:
                details.append(f"K{index}=" + _quote(value))
        elif mode == "pri":
            details.append(_quote(PRIMITIVES[index]))
    return ", ".join(details)


def listing(chunk: Chunk, *, function: str | None = None, children: bool = True) -> dict[str, Any]:
    from ..disassembler import _constant, _text

    functions = []
    for path, p in selected(chunk, function, children):
        if not isinstance(p, JitPrototype):
            raise ChunkError("expected LuaJIT prototype")
        rows = []
        for i in decode(p, chunk.version):
            rows.append(
                {
                    "pc": i.pc + 1,
                    "line": p.lines[i.pc] if p.lines else None,
                    "offset": p.code_offset + 4 * i.pc,
                    "opcode": i.word & 255,
                    "word": i.word,
                    "name": i.name,
                    "mode": "ABC" if i.modes[1] else "AD",
                    "roles": list(i.modes),
                    "a": i.a,
                    "b": i.b,
                    "c": i.c,
                    "d": i.d,
                    "operands": i.operands(),
                    "target": i.target + 1 if i.target is not None else None,
                    "comment": _description(p, i),
                }
            )
        functions.append(
            {
                "path": path,
                "source": _text(p.source),
                "line_defined": p.line_defined,
                "last_line": p.last_line,
                "params": p.params,
                "flags": p.flags,
                "stack": p.stack,
                "instructions": rows,
                "constants": [_constant(c, "5.1") for c in p.constants],
                "objects": [_object_json(o) for o in p.objects],
                "upvalues": [dict(asdict(u), name=_text(u.name)) for u in p.upvalues],
                "locals": [dict(asdict(v), name=_text(v.name)) for v in p.locals],
            }
        )
    return {
        "version": chunk.version,
        "header": asdict(chunk.header),
        "offset": chunk.offset,
        "length": chunk.length,
        "functions": functions,
    }


def disassemble(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    raw: bool = False,
    positions: dict[int, tuple[str, int | None]] | None = None,
) -> str:
    lines = [
        f"{chunk.version} | {chunk.header.endian}-endian | {chunk.offset:#x} + {chunk.length} bytes"
    ]
    for path, p in selected(chunk, function, children):
        if not isinstance(p, JitPrototype):
            raise ChunkError("expected LuaJIT prototype")
        first = len(lines)
        source = _quote(p.source) if p.source else "?"
        lines.extend(
            [
                "",
                f"{path} <{source}:{p.line_defined},{p.last_line}> ({len(p.code)} instructions)",
                f"{p.params} params, {p.stack} slots, {len(p.upvalues)} upvalues, "
                f"{len(p.locals)} locals, {len(p.constants)} numbers, {len(p.objects)} GC constants",
            ]
        )
        for i in decode(p, chunk.version):
            if positions is not None:
                positions[len(lines)] = (path, i.pc)
            line = str(p.lines[i.pc]) if p.lines else "-"
            comment = _description(p, i)
            lines.append(
                (
                    (raw_prefix(chunk, p, i.pc) if raw else "")
                    + f"{i.pc + 1:6}  [{line}]  {i.name:12} {i.operands():16}"
                    + (" ; " + comment if comment else "")
                ).rstrip()
            )
        for j, c in enumerate(p.constants):
            lines.append(f"  K{j} = {_quote(c)}")
        for j, obj in enumerate(p.objects):
            lines.append(f"  GC{j} = {_object(obj)}")
        for j, u in enumerate(p.upvalues):
            lines.append(
                f"  U{j} {_quote(u.name) if u.name else '?'} <- {'R' if u.instack else 'U'}{u.index}"
            )
        for v in p.locals:
            lines.append(f"  local {_quote(v.name)} [{v.start + 1}, {v.end + 1})")
        if positions is not None:
            # The header, constants, upvalues and locals belong to this function too.
            section = (path, None)
            for row in range(first, len(lines)):
                positions.setdefault(row, section)
    return "\n".join(lines)
