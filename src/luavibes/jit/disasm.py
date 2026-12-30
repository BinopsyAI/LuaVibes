"""Native LuaJIT disassembly, preserving GC and number pool indexes."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any

from ..chunk.prototype import Chunk, Constant
from ..errors import ChunkError
from ..inspection.selection import count_label, raw_prefix, selected
from ..literals import literal, string_preview
from .effects import effects
from .opcodes import OBJECTS, PRIMITIVES, Op, check, decode
from .reader import FR2, CData, Child, JitPrototype, Table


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


def _range(start: int, count: int | None) -> str:
    if count is None:
        return f"R{start}..top"
    if count == 0:
        return "none"
    if count == 1:
        return f"R{start}"
    return f"R{start}..R{start + count - 1}"


def _values(start: int, fixed: int, spread: bool) -> str:
    if not spread:
        return _range(start, fixed)
    tail = _range(start + fixed, None)
    return f"{_range(start, fixed)} + {tail}" if fixed else tail


def _facts(
    p: JitPrototype, i: Op, flags: int, templates: dict[int, dict[str, int | bool]]
) -> dict[str, Any]:
    row = effects(p, i, flags)
    if i.name == "TDUP" and i.d < len(p.objects) and isinstance(obj := p.objects[i.d], Table):
        # Multiple sites can share a large template. Count its entries once.
        if i.d not in templates:
            templates[i.d] = {
                "array_slots": len(obj.array),
                "slot_zero_set": bool(obj.array and obj.array[0] is not None),
                "array_holes": obj.array.count(None)
                - int(bool(obj.array and obj.array[0] is None)),
                "hash_entries": len(obj.pairs),
                "nil_hash_values": sum(value is None for _, value in obj.pairs),
            }
        row["template"] = templates[i.d].copy()
    return row


def _records(p: JitPrototype, chunk: Chunk) -> Iterator[tuple[Op, dict[str, Any]]]:
    """Look ahead one word without consuming ITERL on the generic path."""
    from ..disassembler import _concat_scratch

    templates: dict[int, dict[str, int | bool]] = {}
    guards = None
    stream = decode(p, chunk.version)
    following = next(stream, None)
    while following is not None:
        i = following
        following = next(stream, None)
        row = _facts(p, i, chunk.header.dump_flags, templates)
        if i.name == "ITERN":
            if (
                following is None
                or following.name not in ("ITERL", "IITERL")
                or following.a != i.a
                or following.target is None
                or not 0 <= following.target < len(p.code)
                or i.pc + 2 >= len(p.code)
                or i.a < 3
            ):
                row["flow"] = "invalid"
            else:
                # ISNEXT can rewrite ITERN to ITERC. The original specialized
                # operation skips ITERL and uses the displacement stored in it.
                if guards is None:
                    guards = {
                        (g.target, g.a) for g in decode(p, chunk.version) if g.name == "ISNEXT"
                    }
                row.update(
                    flow="iterator",
                    specialized_target=following.target + 1,
                    exhausted_pc=i.pc + 3,
                    write_edge=dict(
                        kind="next-key", target=following.target + 1, registers=(i.a - 1,)
                    ),
                )
                if (i.pc, i.a) in guards:
                    row["generic_pc"] = following.pc + 1
                else:
                    # The specialized step itself uses the table and control.
                    row["reads"] = (i.a - 2, i.a - 1)
        scratch: tuple[int, ...] = ()
        if i.name == "CAT":
            # lj_meta_cat uses the high operand for the continuation
            # frame and can copy arguments into the slots immediately above it.
            setup = 4 if chunk.header.dump_flags & FR2 else 2
            scratch = _concat_scratch(i.b, i.c + 1, i.a, p.stack, setup=setup)
        elif i.name == "ITERC" or "generic_pc" in row:
            # Copy the iterator, state and control into the call area. FR2
            # reserves one extra frame slot after the function.
            args = i.a + 1 + int(bool(chunk.header.dump_flags & FR2))
            scratch = tuple(
                r for r in (i.a, args, args + 1) if r < p.stack and r not in row["writes"]
            )
        if scratch:
            row["writes"] = (*row["writes"], *scratch)
        if "scratch_register" in row:
            scratch = (row["scratch_register"], *scratch)
        if scratch:
            row["scratch_writes"] = scratch
        if row["flow"] == "iterator":
            fast = set(range(i.a - 1, i.a + 2)).intersection(row["writes"])
            if "generic_pc" in row:
                # Both paths may write the results, and their scratch areas may
                # overlap. Exhaustion on the fast path does not write either.
                args = i.a + 1 + int(bool(chunk.header.dump_flags & FR2))
                result_stop = min(p.stack, i.a + i.b - 1) if i.b else p.stack
                generic = set(row["writes"]).intersection(
                    (*range(i.a, result_stop), i.a, args, args + 1)
                )
                row["write_edges"] = (
                    dict(
                        kind="next-key",
                        target=row["specialized_target"],
                        registers=tuple(sorted(fast)),
                    ),
                    dict(
                        kind="generic",
                        target=row["generic_pc"],
                        registers=tuple(sorted(generic)),
                    ),
                )
                fast.difference_update(generic)
            row["write_edge"]["registers"] = tuple(sorted(fast))
        yield i, row


def _description(p: JitPrototype, i: Op, row: dict[str, Any]) -> str:
    from ..disassembler import _registers

    if i.name.startswith("UNKNOWN"):
        return f"unknown opcode {i.word & 255}"
    try:
        check(p, i)
    except ChunkError as e:
        return f"invalid: {e}"
    n, a = i.name, i.a
    if "argument_base" in row:
        kind = "tail call" if n.endswith("T") else "call"
        args = _values(row["argument_base"], row["fixed_arguments"], row["open_arguments"])
        text = f"{kind} R{a}, args {args}"
        if "result_count" in row:
            text += ", results " + _range(a, row["result_count"])
        return text
    if "fixed_returns" in row:
        return "return " + _values(a, row["fixed_returns"], row["open_returns"])
    if n in ("ISTC", "ISFC"):
        when = "truthy" if n == "ISTC" else "falsy"
        return f"read R{i.d}, write R{a} only if {when} and execute the next jump"
    if n == "ISNEXT" and "control_register" in row:
        return (
            f"test R{a - 3} for next, table R{a - 2}, control R{a - 1}, "
            f"on success initialize R{a - 1}, otherwise use generic iteration"
        )
    if n in ("ITERC", "ITERN"):
        if row["flow"] == "invalid":
            return "invalid: ITERN requires a matching loop word and valid continuations"
        text = f"iterator R{a - 3}, args R{a - 2}, R{a - 1}, results " + _range(
            a, row["result_count"]
        )
        if "control_register" in row:
            text += (
                f", specialized next updates R{a - 1} and jumps to pc {row['specialized_target']}"
                f" or exits to pc {row['exhausted_pc']}"
            )
            if "generic_pc" in row:
                text += f", generic path calls R{a - 3} then resumes at pc {row['generic_pc']}"
            if "scratch_register" in row:
                text += f", scratch R{a + 1}"
        setup = tuple(r for r in row.get("scratch_writes", ()) if r != row.get("scratch_register"))
        if setup:
            text += ", call setup scratch " + _registers(setup)
        return text
    if n in ("ITERL", "IITERL") and a:
        return f"generic path: if R{a} is not nil, copy it to R{a - 1} and loop"
    if n == "UCLO":
        return f"close upvalues from R{a}, jump to pc {row['target']}"
    if n == "VARG":
        return "varargs to " + _range(a, row["result_count"])
    if n == "TNEW":
        alloc = row["allocation"]
        return (
            f"write R{a}, allocate {count_label(alloc['array_slots'], 'array slot')}"
            f" and {count_label(alloc['hash_slots'], 'hash slot')}"
        )
    if n == "TSETM":
        return f"table R{a - 1}, first index {row['first_index']}, values R{a}..top"
    if "region_end" in row:
        return f"loop hint, region ends at pc {row['region_end']}"
    if n in ("FORI", "JFORI", "FORL", "IFORL"):
        return f"read {_registers(row['reads'])}, write {_registers(row['writes'])}"
    if n == "KNIL":
        return "write " + _registers(row["writes"])
    if n == "CAT":
        text = f"write R{a}, read " + _registers(row["reads"])
        slots = tuple(r for r in row.get("scratch_writes", ()) if r <= i.c)
        extra = tuple(r for r in row.get("scratch_writes", ()) if r > i.c)
        if slots:
            text += ", may overwrite scratch " + _registers(slots)
        if extra:
            text += ", metamethod scratch " + _registers(extra)
        return text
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
            if isinstance(item, Table):
                meta = row["template"]
                shape = [count_label(meta["array_slots"], "array slot")]
                if meta["slot_zero_set"]:
                    shape.append("index 0 set")
                if meta["array_holes"]:
                    shape.append(count_label(meta["array_holes"], "hole") + " above index 0")
                shape.append(count_label(meta["hash_entries"], "hash field"))
                if meta["nil_hash_values"]:
                    shape.append(count_label(meta["nil_hash_values"], "nil-valued key"))
                text = "table (" + ", ".join(shape) + ")"
            elif isinstance(item, bytes):
                text = string_preview(item)
            else:
                text = _object(item)
            details.append(f"GC{index}={text}")
        elif mode == "num":
            details.append(f"K{index}=" + _quote(p.constants[index]))
        elif mode == "pri":
            details.append(_quote(PRIMITIVES[index]))
    if n in ("TGETB", "TSETB"):
        details.append(f"index {i.c}")
    if n == "FNEW" and row.get("child", len(p.children)) < len(p.children):
        for slot, binding in enumerate(p.children[row["child"]].upvalues):
            source = "R" if binding.instack else "U"
            details.append(f"capture U{slot} <- {source}{binding.index}")
    return ", ".join(details)


def listing(chunk: Chunk, *, function: str | None = None, children: bool = True) -> dict[str, Any]:
    from ..disassembler import _constant, _text

    functions = []
    for path, p in selected(chunk, function, children):
        if not isinstance(p, JitPrototype):
            raise ChunkError("expected LuaJIT prototype")
        rows = []
        for i, facts in _records(p, chunk):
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
                    **facts,
                    "comment": _description(p, i, facts),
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
                f"{path} <{source}:{p.line_defined},{p.last_line}> ({count_label(len(p.code), 'instruction')})",
                f"{count_label(p.params, 'param')}, {count_label(p.stack, 'slot')}, {count_label(len(p.upvalues), 'upvalue')}, "
                f"{count_label(len(p.locals), 'local')}, {count_label(len(p.constants), 'number')}, {count_label(len(p.objects), 'GC constant')}",
            ]
        )
        for i, facts in _records(p, chunk):
            if positions is not None:
                positions[len(lines)] = (path, i.pc)
            line = str(p.lines[i.pc]) if p.lines else "-"
            comment = _description(p, i, facts)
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
            flag = "immutable" if u.kind else "immutable bit clear"
            lines.append(
                f"  U{j} {_quote(u.name) if u.name else '?'} <- {'R' if u.instack else 'U'}{u.index}"
                f" (kind {u.kind}, {flag})"
            )
        for v in p.locals:
            lines.append(f"  local {_quote(v.name)} [{v.start + 1}, {v.end + 1})")
        if positions is not None:
            # The header, constants, upvalues and locals belong to this function too.
            section = (path, None)
            for row in range(first, len(lines)):
                positions.setdefault(row, section)
    return "\n".join(lines)
