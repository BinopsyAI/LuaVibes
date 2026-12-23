"""Display the native stack stream. An instruction PC and a byte position can differ."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from ..chunk.prototype import Chunk
from ..disassembler import _constant, _text
from ..errors import ChunkError
from ..inspection.selection import raw_prefix, selected
from ..literals import literal
from .model import Row, StackPrototype


def _value(p: StackPrototype, key: int) -> str:
    if key in p.constant_children:
        return "prototype " + str(p.constant_children[key])
    return literal(p.constants[key], "4.0")


def _comment(p: StackPrototype, row: Row) -> str:
    notes = []
    if row.target is not None:
        notes.append(f"to {row.target + 1} (byte {p.rows[row.target].offset - p.code_offset})")
    if row.child is not None:
        notes.append(f"prototype {row.child}")
    if row.upvalue is not None:
        notes.append(f"read U{row.upvalue}")
    if row.captures is not None:
        notes.append(f"{row.captures} captures")
    for k in row.constants:
        value = p.constants[k]
        if isinstance(value, bytes) and len(value) > 128:
            display = literal(value[:128], "4.0") + "..."
        else:
            display = _value(p, k)
        notes.append(f"K{k}={display}")
    return ", ".join(notes)


def listing(chunk: Chunk, *, function: str | None = None, children: bool = True) -> dict[str, Any]:
    functions = []
    for path, p in selected(chunk, function, children):
        if not isinstance(p, StackPrototype):
            raise ChunkError("expected a stack prototype")
        constants = []
        for k, value in enumerate(p.constants):
            entry = _constant(value, chunk.version)
            if k in p.constant_children:
                entry = {"type": "prototype", "value": f"{path}.{p.constant_children[k]}"}
            if p.pools:
                entry["pool"] = p.pools[k]
            constants.append(entry)
        rows = []
        for pc, row in enumerate(p.rows):
            rows.append(
                dict(
                    pc=pc + 1,
                    offset=row.offset,
                    byte=row.offset - p.code_offset,
                    size=len(row.raw),
                    raw=row.raw.hex(),
                    word=p.code[pc],
                    line=(p.lines[pc] or None) if p.lines else None,
                    opcode=row.opcode,
                    name=row.name,
                    mode="stack",
                    semantic=row.semantic or row.name,
                    operands=row.operands,
                    implicit=row.implicit,
                    flow=row.flow,
                    constants=row.constants,
                    upvalues=() if row.upvalue is None else (row.upvalue,),
                    capture_count=row.captures,
                    child=row.child,
                    target=row.target + 1 if row.target is not None else None,
                    comment=_comment(p, row),
                )
            )
        functions.append(
            dict(
                path=path,
                source=_text(p.source),
                line_defined=p.line_defined,
                last_line=p.last_line,
                params=p.params,
                flags=p.flags,
                stack=p.stack,
                instructions=rows,
                constants=constants,
                upvalues=[asdict(u) for u in p.upvalues],
                locals=[dict(asdict(x), name=_text(x.name)) for x in p.locals],
                local_events=[dict(line=line, name=_text(name)) for line, name in p.local_events],
            )
        )
    return dict(
        version=chunk.version,
        header=asdict(chunk.header),
        offset=chunk.offset,
        length=chunk.length,
        functions=functions,
    )


def disassemble(
    chunk: Chunk, *, function: str | None = None, children: bool = True, raw: bool = False
) -> str:
    lines = [
        f"Lua {chunk.version} | {chunk.header.variant} | {chunk.header.endian}-endian"
        f" | {chunk.offset:#x} + {chunk.length} bytes"
    ]
    for path, p in selected(chunk, function, children):
        if not isinstance(p, StackPrototype):
            raise ChunkError("expected a stack prototype")
        src = literal(p.source, chunk.version) if p.source is not None else "?"
        lines.extend(
            [
                "",
                f"{path} <{src}:{p.line_defined}> ({len(p.rows)} instructions)",
                "    PC    byte  [line] instruction   operands",
            ]
        )
        for pc, row in enumerate(p.rows):
            label = str(p.lines[pc]) if p.lines and p.lines[pc] else "-"
            comment = _comment(p, row)
            body = (
                f"{pc + 1:6} {row.offset - p.code_offset:7}  [{label}] {row.name:15} {row.operands}"
            )
            if raw:
                body = raw_prefix(chunk, p, pc) + body
            lines.append(body.rstrip() + (f" ; {comment}" if comment else ""))
        for k in range(len(p.constants)):
            lines.append(f"  K{k} = {_value(p, k)}")
        for loc in p.locals:
            lines.append(
                f"  local {literal(loc.name, chunk.version)} [{loc.start + 1}, {loc.end + 1})"
            )
        for line, name in p.local_events:
            change = "end local" if name is None else f"local {literal(name, chunk.version)}"
            lines.append(f"  line {line} {change}")
    return "\n".join(lines)
