"""Normalize *inspection* facts without changing native words, PCs or pool indices."""

from __future__ import annotations

from typing import Any

from ..chunk.prototype import Chunk, Prototype, Upvalue
from ..disassembler import listing
from ..errors import ChunkError
from ..opcodes import OpcodeTable
from ..opcodes.tables import MM, RETURNS, TESTS

Record = dict[str, Any]


def _puc(c: Chunk, row: Record, rows: list[Record]) -> None:
    n, pc = row["name"], row["pc"]
    if n == "CLOSURE":
        row["child"] = row["bx"]
    next_name = rows[pc]["name"] if pc < len(rows) else ""
    if "c_return_pc" in row:
        flow = "tailcall"
    elif n in RETURNS:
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


def binding_details(version: str, kind: int) -> Record:
    """Describe only metadata present in the input's capture encoding."""
    if version.startswith("LuaJIT"):
        status = "immutable" if kind else "immutable bit clear"
        return dict(binding_kind=kind, immutable=bool(kind), binding_label=f"kind {kind}, {status}")
    if version in ("5.4", "5.5"):
        names = ["regular", "constant", "to-be-closed", "compile-time constant"]
        if version == "5.5":
            names.insert(2, "vararg parameter")
        label = "kind " + str(kind)
        if 0 <= kind < len(names):
            label += ", " + names[kind]
        return dict(binding_kind=kind, binding_label=label)
    return {}


def _bind(owner: Record, child: str, slot: int, up: Upvalue, pc: int, details: Record) -> None:
    if up.index is None:
        return
    source = "R" if up.instack else "U"
    owner.setdefault("bindings", []).append(
        dict(pc=pc, target=child, slot=slot, source=source + str(up.index), **details)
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
            details = binding_details(c.version, uv.kind)
            if inline:
                at = pc + slot + 1
                if at > len(rows):
                    raise ChunkError(f"pc {pc}: missing capture")
                binding = rows[at - 1]
                if c.is_luau:
                    if binding["name"] != "CAPTURE" or binding["a"] > 2:
                        raise ChunkError(f"pc {at}: expected CAPTURE")
                    uv = Upvalue(binding["a"] != 2, binding["b"])
                    mode = binding["a"]
                    label = ("value", "reference", "upvalue")[mode]
                    details = dict(capture_mode=mode, binding_label=f"mode {mode}, {label}")
                else:
                    if binding["name"] not in ("MOVE", "GETUPVAL"):
                        raise ChunkError(f"pc {at}: expected inline binding")
                    uv = Upvalue(binding["name"] == "MOVE", binding["b"])
                binding["owner"] = pc
            _bind(r, path, slot, uv, at, details)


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
        if not (chunk.is_stack or chunk.is_luau or chunk.is_jit):
            for r in rows:
                _puc(chunk, r, rows)
        _children(chunk, p, paths, by_id, rows)
    return doc
