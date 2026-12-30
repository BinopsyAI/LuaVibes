"""Native, one-based word PCs for Luau. AUX words remain individually addressable."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, cast

from ..chunk.prototype import Chunk
from ..disassembler import _concat_scratch, _constant, _register_comments, _registers, _text
from ..errors import ChunkError
from ..inspection.selection import count_label, raw_prefix, selected
from ..literals import literal
from . import LuauChunk, LuauPrototype
from .opcodes import Op, decode


def describe(p: LuauPrototype, k: int, *, clip: bool = False) -> str:
    if k not in p.special:
        value = p.constants[k]
        if clip and isinstance(value, bytes) and len(value) > 128:
            return literal(value[:128], "5.1") + "..."
        return literal(value, "5.1")
    obj = p.special[k]
    kind, v = obj["type"], obj["value"]
    if kind == "import":
        return "import " + ".".join(describe(p, i, clip=clip) for i in obj["keys"])
    if kind == "closure":
        return f"prototype #{v}"
    if kind == "table":
        fields = [
            f"K{j}" + (f"=K{val}" if val is not None else "") for j, val in (v[:12] if clip else v)
        ]
        if clip and len(v) > 12:
            fields.append("...")
        return "{" + ", ".join(fields) + "}"
    if kind == "class-shape":
        return f"class K{v}"
    return f"{kind}(" + ", ".join(map(str, v)) + ")"


def instruction(p: LuauPrototype, i: Op) -> dict[str, Any]:
    effects = i.effects(p)
    notes = []
    target = i.target
    if target is not None:
        notes.append(f"to {target + 1}")
    if i.name == "AUX":
        notes.append(f"for pc {i.pc}")
    elif i.name.startswith("UNKNOWN_"):
        notes.append(f"unknown opcode {i.word & 255}")
    elif i.name == "CAPTURE":
        notes.append({0: "value", 1: "reference", 2: "upvalue"}.get(i.a, "unknown capture"))
    elif i.name in ("CALL", "CALLFB", "RETURN"):
        counts = [str(x - 1) if x else "open" for x in (i.b, i.c)]
        notes.append(
            f"return {counts[0]}"
            if i.name == "RETURN"
            else f"{counts[0]} args, {counts[1]} results"
        )
    elif i.name.startswith("JUMPXEQK"):
        if i.aux is not None and i.aux >> 31:
            notes.append("not equal")
        if i.name == "JUMPXEQKB":
            notes.append("true" if (i.aux or 0) & 1 else "false")
    elif i.name in ("GETTABLEN", "SETTABLEN"):
        notes.append(f"index {i.c + 1}")
    fallback = i.fallback(p)
    if fallback:
        label = "protected" if i.name == "FASTPCALL" else "builtin"
        notes.append(f"{label} {i.a}, fallback at pc {fallback.pc + 1}")
    for reg in (*effects.reads, *effects.writes):
        if not 0 <= reg < p.stack:
            raise ChunkError(f"pc {i.pc + 1}: invalid Luau register R{reg}")
    spans = {}
    call = fallback if fallback else i
    if i.name in ("CALL", "CALLFB", "FASTCALL", "FASTPCALL") and not call.b:
        spans["open_read_from"] = call.a + 1
    elif i.name == "RETURN" and not i.b:
        spans["open_read_from"] = i.a
    elif i.name == "SETLIST" and not i.c:
        spans["open_read_from"] = i.b
    if (fallback or i.name in ("CALL", "CALLFB")) and not call.c:
        spans["open_write_from"] = call.a
    elif i.name == "GETVARARGS" and not i.b:
        spans["open_write_from"] = i.a
    base = i.a if i.name in ("CALL", "CALLFB", "SETLIST") else None
    if i.name.startswith(("FORG", "FORN")):
        spans["control_register"] = i.a + 2
    if (count := i.iterator_result_count) is not None:
        spans["result_count"] = count
        notes.append(count_label(count, "result"))
        if count == 1 and i.a + 4 in effects.writes:
            spans["scratch_register"] = i.a + 4
            notes.append(f"scratch R{i.a + 4}")
    if i.name == "FORNPREP" or i.name.startswith("FORGPREP"):
        notes.append("may write " + _registers(effects.writes))
        notes.append("read " + _registers(effects.reads))
    else:
        notes.extend(_register_comments(effects, spans, base))
    scratch: tuple[int, ...] = ()
    if i.name == "CONCAT":
        scratch = _concat_scratch(i.b, i.c + 1, i.a, p.stack)
    elif count is not None:
        # The generic path builds a three-slot call above the control.
        scratch = tuple(r for r in range(i.a + 3, min(i.a + 6, p.stack)) if r not in effects.writes)
    if scratch:
        effects = replace(effects, writes=(*effects.writes, *scratch))
        notes.append("may overwrite scratch " + _registers(scratch))
    if "scratch_register" in spans:
        scratch = (spans["scratch_register"], *scratch)
    for k in effects.constants:
        if not 0 <= k < len(p.constants):
            raise ChunkError(f"pc {i.pc + 1}: invalid Luau constant K{k}")
        notes.append(f"K{k}=" + describe(p, k, clip=True))
    for u in effects.upvalues:
        if not 0 <= u < len(p.upvalues):
            raise ChunkError(f"pc {i.pc + 1}: invalid Luau upvalue U{u}")
        name = p.upvalues[u].name
        notes.append(f"U{u}" + ("=" + literal(name, "5.1") if name else ""))
    child = None
    proto_id = None
    if i.name == "NEWCLOSURE":
        if not 0 <= i.d < len(p.children):
            raise ChunkError(f"pc {i.pc + 1}: invalid Luau child {i.d}")
        child = i.d
        proto_id = cast(LuauPrototype, p.children[child]).index
        notes.append(f"prototype #{proto_id}")
    elif i.name == "DUPCLOSURE":
        info = p.special.get(i.d, {})
        if info.get("type") != "closure":
            raise ChunkError(f"pc {i.pc + 1}: expected Luau closure constant")
        proto_id = info["value"]
    return dict(
        pc=i.pc + 1,
        offset=p.code_offset + 4 * i.pc,
        word=i.word,
        line=p.lines[i.pc] if p.lines else None,
        opcode=None if i.name == "AUX" else i.word & 255,
        name=i.name,
        mode=i.mode,
        semantic=i.name,
        operands=i.operands,
        flow=i.flow,
        target=target + 1 if target is not None else None,
        child=child,
        proto_id=proto_id,
        a=i.a,
        b=i.b,
        c=i.c,
        d=i.d,
        e=i.e,
        aux=i.aux,
        fallback_pc=fallback.pc + 1 if fallback else None,
        fastcall_base=fallback.a if fallback else None,
        **asdict(effects),
        **({"scratch_writes": scratch} if scratch else {}),
        **spans,
        comment=", ".join(notes),
    )


def _check_words(chunk: LuauChunk, path: str, rows: list[dict[str, Any]]) -> None:
    """Mark non-executable words and check the complete native target set."""
    for row in rows:
        pc = row["pc"]
        if row["name"] == "AUX":
            row["owner"] = pc - 1
        elif row["name"] == "CAPTURE" and "owner" not in row:
            raise ChunkError(f"{path} pc {pc}: unexpected Luau CAPTURE")
        elif row["proto_id"] is not None:
            child = chunk.prototypes[row["proto_id"]]
            for slot in range(len(child.upvalues)):
                idx = pc + slot
                if idx >= len(rows) or rows[idx]["name"] != "CAPTURE" or rows[idx]["a"] > 2:
                    raise ChunkError(f"{path} pc {pc}: expected Luau CAPTURE for U{slot}")
                rows[idx]["owner"] = pc
    for row in rows:
        dest = row["target"]
        if dest is not None and (not 1 <= dest <= len(rows) or "owner" in rows[dest - 1]):
            raise ChunkError(f"{path} pc {row['pc']}: invalid Luau jump target {dest}")


def listing(chunk: Chunk, *, function: str | None = None, children: bool = True) -> dict[str, Any]:
    if not isinstance(chunk, LuauChunk):
        raise ChunkError("expected a Luau chunk")
    functions = []
    for path, p in selected(chunk, function, children):
        if not isinstance(p, LuauPrototype):
            raise ChunkError("expected Luau prototype")
        rows = [instruction(p, i) for i in decode(p, chunk.revision)]
        _check_words(chunk, path, rows)
        functions.append(
            dict(
                path=path,
                id=p.index,
                source=None,
                debug_name=_text(p.debug_name),
                line_defined=p.line_defined,
                last_line=p.last_line,
                params=p.params,
                flags=p.flags,
                proto_flags=p.proto_flags,
                stack=p.stack,
                instructions=rows,
                constants=[
                    p.special.get(j) or _constant(x, "5.1") for j, x in enumerate(p.constants)
                ],
                children=[c.index for c in p.children if isinstance(c, LuauPrototype)],
                upvalues=[dict(asdict(u), name=_text(u.name)) for u in p.upvalues],
                locals=[
                    dict(asdict(v), name=_text(v.name), register=reg)
                    for v, reg in zip(p.locals, p.registers, strict=True)
                ],
                type_info_hex=p.type_info.hex(),
                cost=p.cost,
                feedback=[
                    dict(kind=k, pc=v + 1) if k == 0 else dict(kind=k, shape=v)
                    for k, v in p.feedback
                ],
            )
        )
    return dict(
        version=chunk.version,
        header=asdict(chunk.header),
        offset=chunk.offset,
        length=chunk.length,
        entry=cast(LuauPrototype, chunk.main).index,
        type_version=chunk.type_version,
        userdata={str(k): _text(v) for k, v in chunk.userdata.items()},
        strings=[_constant(s, "5.1") for s in chunk.strings],
        functions=functions,
    )


def disassemble(
    chunk: Chunk, *, function: str | None = None, children: bool = True, raw: bool = False
) -> str:
    if not isinstance(chunk, LuauChunk):
        raise ChunkError("expected Luau chunk")
    doc = listing(chunk, function=function, children=children)
    lines = [
        f"{chunk.version} | types {chunk.type_version} | {chunk.offset:#x} + {chunk.length} bytes"
    ]
    for f in doc["functions"]:
        p = chunk.prototypes[f["id"]]
        title = literal(p.debug_name, "5.1") if p.debug_name else "?"
        lines.extend(
            [
                "",
                f"{f['path']} <{title}:{p.line_defined}> (#{p.index}, {count_label(len(p.code), 'word')})",
                f"{count_label(p.params, 'param')}, {count_label(p.stack, 'slot')}, {count_label(len(p.upvalues), 'upvalue')}, "
                f"{count_label(len(p.locals), 'local')}, {count_label(len(p.constants), 'constant')}, {count_label(len(p.children), 'function')}",
            ]
        )
        for row in f["instructions"]:
            note = row["comment"]
            text = f"{row['pc']:6}  [{row['line'] or '-'}]  {row['name']:16} {row['operands']:16}"
            if raw:
                text = raw_prefix(chunk, p, row["pc"] - 1) + text
            lines.append((text + (" ; " + note if note else "")).rstrip())
        for j in range(len(p.constants)):
            lines.append(f"  K{j} = {describe(p, j)}")
        for j, u in enumerate(p.upvalues):
            lines.append(f"  U{j} {literal(u.name, '5.1') if u.name is not None else '?'}")
        for local, reg in zip(p.locals, p.registers, strict=True):
            lines.append(
                f"  local R{reg} {literal(local.name, '5.1')} [{local.start + 1}, {local.end + 1})"
            )
    return "\n".join(lines)
