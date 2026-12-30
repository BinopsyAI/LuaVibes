"""Deterministic human and JSON listings, with explicit references and offsets."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, replace
from typing import Any

from ..analysis.cfg import possible_closes
from ..chunk.prototype import Chunk, Constant, Prototype
from ..errors import ChunkError, LuaError
from ..inspection.selection import count_label, raw_prefix, selected
from ..ir import Effects, check, effects, owners
from ..literals import literal
from ..opcodes import Instruction, OpcodeTable, instructions
from ..opcodes.tables import MM
from .operands import operands

EVENTS = "index newindex gc mode len eq add sub mul mod pow div idiv band bor bxor shl shr unm bnot lt le concat call close".split()


def _text(raw: bytes | None) -> str | None:
    return raw.decode("utf-8", "backslashreplace") if raw is not None else None


def _constant(value: Constant, version: str) -> dict[str, Any]:
    kind = {
        str: "string",
        bytes: "string",
        bool: "boolean",
        int: "integer",
        type(None): "nil",
        float: "number",
    }[type(value)]
    if isinstance(value, bytes):
        return {"type": kind, "value": _text(value), "hex": value.hex()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"type": kind, "value": literal(value, version)}
    return {"type": kind, "value": value}


def _registers(regs: tuple[int, ...]) -> str:
    if len(regs) >= 4 and regs == tuple(range(regs[0], regs[-1] + 1)):
        return f"R{regs[0]}..R{regs[-1]}"
    return ", ".join(f"R{r}" for r in regs)


def _c_fallthrough(p: Prototype, i: Instruction) -> bool:
    # In Lua 5.0 through 5.3 a C callee returns to the next instruction. A Lua
    # callee still reuses the frame. Lowered dialects have their own VM.
    return (
        i.name == "TAILCALL"
        and i.version <= "5.3"
        and not p.native_pcs
        and not p.stack_version
        and i.pc + 1 < len(p.code)
        and (i.version != "5.0" or not i.c)
    )


def _open_ranges(p: Prototype, i: Instruction) -> dict[str, int]:
    """Open values may extend beyond the statically addressable registers."""
    spans = {}
    if i.name in ("CALL", "TAILCALL") and i.b == 0:
        spans["open_read_from"] = i.a + 1 + p.call_gap
    elif i.name == "RETURN" and i.b == 0:
        spans["open_read_from"] = i.a
    elif i.name == "SETLISTO" or (i.name == "SETLIST" and i.version != "5.0" and not i.b):
        spans["open_read_from"] = p.list_starts.get(i.pc, i.a + 1)
    if (i.name in ("CALL", "VARARG") and not i.count) or _c_fallthrough(p, i):
        spans["open_write_from"] = i.a
    return spans


def _register_comments(
    effects: Effects, spans: dict[str, int], first_read: int | None = None
) -> list[str]:
    comments = []
    if "open_write_from" in spans:
        comments.append(f"write R{spans['open_write_from']}..top")
    elif effects.writes:
        comments.append("write " + _registers(effects.writes))
    if "open_read_from" in spans:
        prefix = f"R{first_read}, " if first_read is not None else ""
        comments.append(f"read {prefix}R{spans['open_read_from']}..top")
    elif effects.reads:
        comments.append("read " + _registers(effects.reads))
    return comments


def describe(
    p: Prototype,
    code: list[Instruction],
    i: Instruction,
    variant: str = "standard",
    *,
    owner: int | None = None,
    close_reads: tuple[int, ...] = (),
) -> tuple[Effects, str]:
    comments: list[str] = []
    e = Effects()
    if not i.known:
        return e, f"unknown opcode {i.opcode}, raw {i.word:#010x}"
    try:
        e = effects(p, code, i)
        if i.version == "5.5" and i.name == "VARARGPREP":
            # The source SSA models a named vararg as a parameter at
            # entry. The VM populates its slot during the prologue.
            e = replace(e, writes=(p.params,))
        check(p, code, i, e)
    except ChunkError as exc:
        return e, f"invalid: {exc}"
    if owner is not None and code[owner].name == "CLOSURE":
        e = replace(e, writes=())
        comments.append(f"capture U{i.pc - owner - 1} for pc {owner + 1}")
    if i.target is not None:
        comments.append(f"to {i.target + 1}")
    if i.name == "CLOSURE":
        comments.append(f"prototype {i.bx}")
    if i.name in MM and i.c < len(EVENTS):
        comments.append("__" + EVENTS[i.c] + (" (flipped)" if i.k else ""))
    if i.name == "GETVARG":
        # B names the vararg parameter for the source lifter. The native
        # VM reads the hidden frame and key C, even when B is a nil slot.
        e = replace(e, reads=(i.c,))
        comments.append("hidden varargs")
    if i.version == "5.5" and i.name == "VARARGPREP":
        comments.append("vararg table" if p.flags & 2 else "hidden varargs, nil placeholder")
    if _c_fallthrough(p, i):
        e = replace(e, writes=tuple(range(i.a, p.stack)))
        comments.append(f"C callee resumes at pc {i.pc + 2} with open results")
    comments.extend(_register_comments(e, _open_ranges(p, i), None if i.name == "RETURN" else i.a))
    if close_reads:
        comments.append("may close " + _registers(close_reads))
        e = replace(e, reads=tuple(dict.fromkeys((*e.reads, *close_reads))))
    for index in e.upvalues:
        name = p.upvalues[index].name
        comments.append(f"U{index}" + ("=" + literal(name, i.version) if name else ""))
    for index in e.constants:
        value = p.constants[index]
        clipped = isinstance(value, bytes) and len(value) > 128
        display = value[:128] if isinstance(value, bytes) else value
        comments.append(
            f"K{index}=" + literal(display, i.version, variant) + ("..." if clipped else "")
        )
    return e, ", ".join(comments)


def listing(
    chunk: Chunk,
    table: OpcodeTable | None = None,
    *,
    function: str | None = None,
    children: bool = True,
    raw: bool = False,
) -> dict[str, Any]:
    """Produce structured rows. Optional raw bytes are in physical file order."""
    data = _listing(chunk, table, function, children)
    if raw:
        for f in data["functions"]:
            for row in f["instructions"]:
                if "raw" not in row:
                    width = chunk.header.instruction_size
                    row["raw"] = row["word"].to_bytes(width, chunk.header.endian).hex()
                    row["size"] = width
    return data


def _listing(
    chunk: Chunk, table: OpcodeTable | None, function: str | None, children: bool
) -> dict[str, Any]:
    if chunk.is_luau:
        from ..luau.disasm import listing as luau_listing

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode Luau")
        return luau_listing(chunk, function=function, children=children)
    if chunk.is_stack:
        from ..stack.disasm import listing as stack_listing

        if table is not None:
            raise LuaError("register opcode tables cannot decode a stack VM")
        return stack_listing(chunk, function=function, children=children)
    if chunk.is_jit:
        from ..jit.disasm import listing as jit_listing

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode LuaJIT")
        data = jit_listing(chunk, function=function, children=children)
        if chunk.symbols:
            data["symbols"] = asdict(chunk.symbols)
        return data
    functions = []
    for path, p in selected(chunk, function, children):
        code = list(instructions(p, chunk.version, table))
        owned = owners(p, code)
        closes = possible_closes(code, p.stack)
        rows = []
        for i in code:
            close_reads = closes.get(i.pc, ())
            e, comment = describe(
                p, code, i, chunk.header.variant, owner=owned.get(i.pc), close_reads=close_reads
            )
            rows.append(
                {
                    "pc": i.pc + 1,
                    "offset": p.code_offset + chunk.header.instruction_size * i.pc,
                    "word": i.word,
                    "line": p.lines[i.pc] if p.lines else None,
                    "opcode": i.opcode,
                    "known": i.known,
                    **({"owner": owned[i.pc] + 1} if i.pc in owned else {}),
                    "name": i.name,
                    "mode": i.mode,
                    "semantic": i.semantic,
                    "operands": operands(i),
                    "a": i.a,
                    "b": i.b,
                    "c": i.c,
                    "k": i.k,
                    "bx": i.bx,
                    "sbx": i.sbx,
                    "ax": i.ax,
                    "sj": i.sj,
                    "target": i.target + 1 if i.target is not None else None,
                    **asdict(e),
                    **({"close_reads": close_reads} if close_reads else {}),
                    **_open_ranges(p, i),
                    **({"c_return_pc": i.pc + 2} if _c_fallthrough(p, i) else {}),
                    "comment": comment,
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
                "constants": [_constant(c, chunk.version) for c in p.constants],
                "upvalues": [dict(asdict(u), name=_text(u.name)) for u in p.upvalues],
                "locals": [dict(asdict(local), name=_text(local.name)) for local in p.locals],
            }
        )
    return {
        **({"symbols": asdict(chunk.symbols)} if chunk.symbols else {}),
        "version": chunk.version,
        "header": asdict(chunk.header),
        "offset": chunk.offset,
        "length": chunk.length,
        "functions": functions,
    }


def disassemble(
    chunk: Chunk,
    *,
    table: OpcodeTable | None = None,
    as_json: bool = False,
    function: str | None = None,
    children: bool = True,
    raw: bool = False,
) -> str:
    if as_json:
        return json.dumps(
            listing(chunk, table, function=function, children=children, raw=raw),
            indent=2,
            allow_nan=False,
        )
    if chunk.is_luau:
        from ..luau.disasm import disassemble as luau_disassemble

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode Luau")
        return luau_disassemble(chunk, function=function, children=children, raw=raw)
    if chunk.is_stack:
        from ..stack.disasm import disassemble as stack_disassemble

        if table is not None:
            raise LuaError("register opcode tables cannot decode a stack VM")
        return stack_disassemble(chunk, function=function, children=children, raw=raw)
    if chunk.is_jit:
        from ..jit.disasm import disassemble as jit_disassemble

        if table is not None:
            raise LuaError("PUC-Lua opcode tables cannot decode LuaJIT")
        return jit_disassemble(chunk, function=function, children=children, raw=raw)
    layout = "" if chunk.header.variant == "standard" else " (" + chunk.header.variant + ")"
    lines = [
        f"Lua {chunk.version}{layout} | {chunk.header.endian}-endian | "
        f"{chunk.offset:#x} + {chunk.length} bytes"
    ]
    for path, p in selected(chunk, function, children):
        source = literal(p.source, chunk.version) if p.source is not None else "?"
        lines.extend(
            [
                "",
                f"{path} <{source}:{p.line_defined},{p.last_line}> ({count_label(len(p.code), 'instruction')})",
                f"{count_label(p.params, 'param')}, {count_label(p.stack, 'slot')}, {count_label(len(p.upvalues), 'upvalue')}, "
                f"{count_label(len(p.locals), 'local')}, {count_label(len(p.constants), 'constant')}, "
                f"{count_label(len(p.children), 'function')}",
            ]
        )
        code = list(instructions(p, chunk.version, table))
        owned = owners(p, code)
        closes = possible_closes(code, p.stack)
        for i in code:
            _, comment = describe(
                p,
                code,
                i,
                chunk.header.variant,
                owner=owned.get(i.pc),
                close_reads=closes.get(i.pc, ()),
            )
            line = str(p.lines[i.pc]) if p.lines and p.lines[i.pc] > 0 else "-"
            row = f"{i.pc + 1:6}  [{line}]  {i.name:12} {operands(i):16}"
            if raw:
                row = raw_prefix(chunk, p, i.pc) + row
            lines.append((row + (f" ; {comment}" if comment else "")).rstrip())
        for j, value in enumerate(p.constants):
            lines.append(f"  K{j} = {literal(value, chunk.version, chunk.header.variant)}")
        for j, u in enumerate(p.upvalues):
            name = literal(u.name, chunk.version) if u.name is not None else "?"
            binding = (
                ("R" if u.instack else "U") + str(u.index) if u.index is not None else "inline"
            )
            lines.append(f"  U{j} {name} <- {binding} (kind {u.kind})")
        for local in p.locals:
            lines.append(
                f"  local {literal(local.name, chunk.version)} [{local.start + 1}, {local.end + 1})"
            )
    return "\n".join(lines)
