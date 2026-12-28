"""A single function naming convention shared by every static view."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from ..chunk.prototype import Chunk, Prototype
from ..errors import LuaError
from ..literals import literal

_INDEX = r"(?:0|[1-9][0-9]*)"
_PATH = re.compile(rf"(?:main|proto{_INDEX})(?:\.{_INDEX})*")
_NUMBERED = re.compile(rf"0(?:_{_INDEX})*")


def count_label(value: int, noun: str) -> str:
    if value != 1:
        noun = "children" if noun == "child" else noun + "s"
    return f"{value} {noun}"


def resolve(chunk: Chunk, function: str | None = None) -> tuple[str, Prototype]:
    """Resolve a canonical path, a LuaVibes number or a native Luau #id."""
    if function is None or function in ("main", "0"):
        return "main", chunk.main
    if _NUMBERED.fullmatch(function):
        function = "main" + function[1:].replace("_", ".")
    by_id = bool(chunk.is_luau and re.fullmatch(rf"#{_INDEX}", function))
    if not by_id and not _PATH.fullmatch(function):
        raise LuaError(f"invalid function path {function!r}, expected main.0 or 0_0")
    for path, p in chunk.main.walk():
        if path == function or (by_id and str(getattr(p, "index", None)) == function[1:]):
            return path, p
    raise LuaError(f"function {function!r} not found, use --functions for the available paths")


def selected(
    chunk: Chunk, function: str | None = None, children: bool = True
) -> Iterator[tuple[str, Prototype]]:
    """Iterate the selected subtree without renumbering children."""
    path, p = resolve(chunk, function)
    if not children:
        yield path, p
    elif chunk.is_luau and path != "main":
        # Luau can refer to a prototype more than once. Use its canonical
        # name in the whole-file traversal even in a filtered view.
        canonical = {id(q): name for name, q in chunk.main.walk()}
        yield from ((canonical[id(q)], q) for _, q in p.walk(path))
    else:
        yield from p.walk(path)


def functions(
    chunk: Chunk, *, function: str | None = None, children: bool = True
) -> dict[str, Any]:
    """Return lightweight metadata without decoding or recovering the bodies."""
    out = []
    for path, p in selected(chunk, function, children):
        name = getattr(p, "debug_name", None)
        out.append(
            dict(
                path=path,
                parent=path.rpartition(".")[0] or None,
                number=path.replace("main", "0").replace(".", "_")
                if path.startswith("main")
                else None,
                id=getattr(p, "index", None),
                name=name.decode("utf8", "backslashreplace") if name else None,
                source=p.source.decode("utf8", "backslashreplace")
                if p.source is not None
                else None,
                line_defined=p.line_defined,
                last_line=p.last_line,
                instructions=len(p.code),
                code_offset=p.code_offset,
                params=p.params,
                flags=p.flags,
                stack=p.stack,
                locals=len(p.locals),
                constants=len(p.constants),
                objects=len(getattr(p, "objects", ())),
                upvalues=len(p.upvalues),
                children=len(p.children),
                has_lines=bool(p.lines),
            )
        )
    return dict(
        schema="luavibes.functions.v1",
        version=chunk.version,
        chunk_sha256=chunk.sha256,
        offset=chunk.offset,
        length=chunk.length,
        functions=out,
    )


def function_text(info: dict[str, Any]) -> str:
    lines = [f"{info['version']} | {len(info['functions'])} function(s)"]
    for f in info["functions"]:
        path = f["path"]
        label = f"   #{f['id']}" if f["id"] is not None else ""
        if f["name"] is not None:
            label += " " + literal(f["name"].encode("utf8"), "5.1")
        bounds = str(f["line_defined"] or "?")
        if f["last_line"]:
            bounds += f"-{f['last_line']}"
        lines.append(
            f"{path}{label}  @ {f['code_offset']:#x}  lines {bounds}  "
            f"{count_label(f['instructions'], 'instruction')}  {count_label(f['params'], 'param')}  {count_label(f['stack'], 'slot')}  "
            f"{count_label(f['upvalues'], 'upvalue')}  {count_label(f['constants'] + f['objects'], 'constant')}  {count_label(f['children'], 'child')}"
        )
    return "\n".join(lines)


def raw_prefix(chunk: Chunk, p: Prototype, pc: int) -> str:
    """Emit physical bytes in file order, never host order."""
    from ..stack.model import StackPrototype

    if isinstance(p, StackPrototype):
        row = p.rows[pc]
        offset, data = row.offset, row.raw
    else:
        width = chunk.header.instruction_size
        offset = p.code_offset + width * pc
        data = p.code[pc].to_bytes(width, chunk.header.endian)
    return f"{offset:#010x}  {data.hex():<8}  "
