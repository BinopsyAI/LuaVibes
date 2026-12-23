"""Normalize *inspection* facts without changing native words, PCs or pool indices."""

from __future__ import annotations

from typing import Any

from ..chunk.prototype import Chunk, Prototype, Upvalue
from ..disassembler import listing
from ..errors import ChunkError
from ..jit.opcodes import OBJECTS
from ..jit.reader import FR2, Child, JitPrototype
from ..opcodes import OpcodeTable
from ..opcodes.tables import MM, RETURNS, TESTS

Record = dict[str, Any]


def _jit(p: JitPrototype, row: Record, frame_gap: int) -> None:
    """Native LuaJIT operands include separate numeric and GC pools."""
    a, b, d = row["a"], row["b"], row["d"]
    n = row["name"]
    roles = row["roles"]
    arg = row["c"] if roles[1] else d
    reads: list[int] = []
    writes: list[int] = []
    uv: list[int] = []
    numbers: list[int] = []
    objects: list[int] = []
    for kind, index in zip(roles, (a, b, arg), strict=True):
        if kind in OBJECTS:
            objects.append(index)
        elif kind == "num":
            numbers.append(index)
        elif kind == "uv":
            uv.append(index)
        elif kind == "var":
            reads.append(index)
        elif kind == "dst":
            writes.append(index)
    if n == "FNEW" and d < len(p.objects):
        obj = p.objects[d]
        if isinstance(obj, Child):
            row["child"] = obj.index
    if n == "CAT":
        reads.extend(range(b, arg + 1))
    elif n == "KNIL":
        writes.extend(range(a, min(d + 1, p.stack)))
    elif n in ("CALL", "CALLT", "CALLM", "CALLMT"):
        reads.append(a)
        stop = p.stack if n in ("CALLM", "CALLMT") else min(p.stack, a + frame_gap + arg)
        reads.extend(range(a + 1 + frame_gap, stop))
        if n in ("CALL", "CALLM"):
            writes.extend(range(a, min(p.stack, a + b - 1) if b else p.stack))
    elif n == "TSETM":
        reads.extend(range(a - 1, p.stack))
    elif n in ("RETM", "RET", "RET1"):
        stop = p.stack if n == "RETM" else a + 1 if n == "RET1" else min(p.stack, a + d - 1)
        reads.extend(range(a, stop))
    elif n in ("ITERC", "ITERN", "VARG"):
        if n != "VARG":
            reads.extend(range(a - 3, a))
        writes.extend(range(a, a + b - 1 if b else p.stack))
    elif n in ("FORI", "JFORI", "FORL", "IFORL"):
        reads.extend(range(a, a + 3))
        writes.extend((a, a + 3))
    elif n in ("ITERL", "IITERL"):
        reads.append(a)
        writes.append(a - 1)
    elif n == "ISNEXT":
        reads.extend(range(a - 3, a))
    target = row["target"]
    if n in ("LOOP", "ILOOP"):
        # A hot-loop hint, with a region end in the displacement field.
        row["region_end"] = target
        row["target"] = None
        flow = "next"
    elif n in ("RETM", "RET", "RET0", "RET1", "CALLMT", "CALLT"):
        flow = "return"
    elif n in ("UCLO", "JMP", "ISNEXT"):
        flow = "jump"
    elif n in ("FORI", "JFORI", "FORL", "IFORL", "ITERL", "IITERL"):
        flow = "branch"
    elif n.startswith("IS") and n not in ("ISTYPE", "ISNUM"):
        flow = "test"
    else:
        flow = "next"
    row.update(
        reads=tuple(dict.fromkeys(reads)),
        writes=tuple(dict.fromkeys(writes)),
        constants=numbers,
        objects=objects,
        upvalues=uv,
        flow=flow,
    )


def _puc(c: Chunk, row: Record, rows: list[Record]) -> None:
    n, pc = row["name"], row["pc"]
    if n == "CLOSURE":
        row["child"] = row["bx"]
    next_name = rows[pc]["name"] if pc < len(rows) else ""
    if n in RETURNS:
        flow = "return"
    elif n in TESTS or (n == "TFORLOOP" and c.version <= "5.1"):
        flow = "test"
    elif row["target"] is not None:
        branch = n in ("FORLOOP", "TFORLOOP") or (n == "FORPREP" and c.version >= "5.4")
        flow = "branch" if branch else "jump"
    elif next_name in MM and n not in MM:
        flow = "arithmetic"
    else:
        flow = "next"
    row["flow"] = flow


def _bind(owner: Record, child: str, slot: int, up: Upvalue, pc: int) -> None:
    if up.index is None:
        return
    source = "R" if up.instack else "U"
    owner.setdefault("bindings", []).append(
        dict(pc=pc, target=child, slot=slot, source=source + str(up.index))
    )
    field = "reads" if up.instack else "upvalues"
    if up.index not in owner.get(field, ()):
        owner[field] = (*owner.get(field, ()), up.index)


def _children(
    c: Chunk, p: Prototype, paths: dict[int, str], by_id: dict[int, Prototype], rows: list[Record]
) -> None:
    for r in rows:
        if "owner" in r:
            continue
        pc = r["pc"]
        if pc < len(rows) and rows[pc]["name"] in ("EXTRAARG", "DATA", "AUX"):
            rows[pc]["owner"] = pc
        child = None
        if c.is_luau and r.get("proto_id") is not None:
            child = by_id.get(r["proto_id"])
        elif r.get("child") is not None:
            j = r["child"]
            if 0 <= j < len(p.children):
                child = p.children[j]
            else:
                raise ChunkError(f"pc {pc}: invalid child index {j}")
        if child is None:
            continue
        path = paths[id(child)]
        r["child_path"] = path
        inline = c.version in ("5.0", "5.1") or c.is_luau
        for slot, uv in enumerate(child.upvalues):
            at = pc
            if inline:
                at = pc + slot + 1
                if at > len(rows):
                    raise ChunkError(f"pc {pc}: missing capture")
                binding = rows[at - 1]
                if c.is_luau:
                    if binding["name"] != "CAPTURE" or binding["a"] > 2:
                        raise ChunkError(f"pc {at}: expected CAPTURE")
                    uv = Upvalue(binding["a"] != 2, binding["b"])
                else:
                    if binding["name"] not in ("MOVE", "GETUPVAL"):
                        raise ChunkError(f"pc {at}: expected inline binding")
                    uv = Upvalue(binding["name"] == "MOVE", binding["b"])
                binding["owner"] = pc
            _bind(r, path, slot, uv, at)


def native(
    chunk: Chunk,
    *,
    function: str | None = None,
    children: bool = True,
    table: OpcodeTable | None = None,
) -> Record:
    """Create an independent view for graphs, pool uses and closure references."""
    doc = listing(chunk, table, function=function, children=children)
    prototypes = dict(chunk.main.walk())
    paths = {id(p): path for path, p in prototypes.items()}
    by_id = {getattr(p, "index", -1): p for p in prototypes.values()} if chunk.is_luau else {}
    for f in doc["functions"]:
        p = prototypes[f["path"]]
        rows = f["instructions"]
        for r in rows:
            if isinstance(p, JitPrototype):
                _jit(p, r, int(bool(chunk.header.dump_flags & FR2)))
            elif not chunk.is_stack and not chunk.is_luau:
                _puc(chunk, r, rows)
        _children(chunk, p, paths, by_id, rows)
    return doc
