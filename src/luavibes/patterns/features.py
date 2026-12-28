"""Bounded native instruction signatures for optimization and ambiguity reports."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..chunk.prototype import Chunk, Prototype
from ..jit.reader import JitPrototype
from ..literals import identifier

Record = dict[str, Any]


def features(c: Chunk, p: Prototype, rows: list[Record]) -> Iterator[tuple[int, int, int, str]]:
    """Yield inclusive first PC, consumer PC, last PC and signature for each idiom."""
    for j, row in enumerate(rows):
        pc, name = j + 1, row["name"]
        if "owner" in row:
            continue
        last = pc + int(c.is_luau and row.get("aux") is not None)
        constants = row.get("constants", ())
        k = constants[0] if len(constants) == 1 else -1
        value = p.constants[k] if 0 <= k < len(p.constants) else None
        if name == "LOADK" and type(value) is float and value == 16777216.0:
            yield pc, pc, pc, "precision/LOADK.float.2^24"
        if name in ("LOADI", "LOADF", "LOADN", "KSHORT"):
            yield pc, pc, pc, "literal/" + name
        elif name in ("LOADK", "KNUM") and type(value) in (int, float):
            yield pc, pc, pc, f"literal/{name}.{type(value).__name__}"
        if c.is_stack:
            if name == "ADDI" and int(row["operands"]) < 0:
                yield pc, pc, pc, "negative/ADDI"
            if name.startswith("GETDOTTED") and isinstance(value, bytes) and identifier(value):
                yield pc, pc, pc, "key/GETDOTTED"
            if name == "GETTABLE" and j and rows[j - 1]["name"].startswith("PUSHCONSTANT"):
                keys = rows[j - 1]["constants"]
                if (
                    len(keys) == 1
                    and 0 <= keys[0] < len(p.constants)
                    and isinstance(p.constants[keys[0]], bytes)
                    and identifier(p.constants[keys[0]])
                ):
                    yield pc - 1, pc, pc, "key/PUSHCONSTANT.GETTABLE"
            if name == "PUSHINDEXED" and j and rows[j - 1]["name"] == "PUSHSTRING":
                keys = rows[j - 1]["constants"]
                if (
                    len(keys) == 1
                    and 0 <= keys[0] < len(p.constants)
                    and isinstance(p.constants[keys[0]], bytes)
                    and identifier(p.constants[keys[0]])
                ):
                    yield pc - 1, pc, pc, "key/PUSHINDEXED"
            continue
        if name in ("ADDI", "SHRI", "SHLI") and j + 1 < len(rows) and c.version in ("5.4", "5.5"):
            mm = rows[j + 1]
            if mm["name"] == "MMBINI" and mm["a"] == row["b"]:
                a, b = row["c"] - 127, mm["b"] - 127
                relation = (
                    "zero" if a == b == 0 else "same" if a == b else "negated" if a == -b else ""
                )
                if relation:
                    yield pc, pc, pc + 1, f"immediate/{name}.MMBINI.{mm['c']}.{mm['k']}.{relation}"
        if name == "TGETS" and isinstance(p, JitPrototype):
            idx = row["d"] if row["mode"] == "AD" else row["c"]
            if idx < len(p.objects):
                item = p.objects[idx]
                value = item if isinstance(item, bytes) else None
        if (
            name in ("GETTABLE", "GETFIELD", "TGETS", "GETTABLEKS")
            and isinstance(value, bytes)
            and identifier(value)
        ):
            if name == "GETTABLEKS":
                # A global access at O0 and an import at O1 use the
                # same lookup word. Retain the base producer as evidence.
                if (
                    j >= 2
                    and rows[j - 1]["name"] == "AUX"
                    and rows[j - 2]["name"] in ("GETGLOBAL", "GETIMPORT")
                    and rows[j - 2]["a"] == row["b"]
                ):
                    yield pc - 2, pc, last, "key/" + rows[j - 2]["name"] + "." + name
            else:
                yield pc, pc, last, "key/" + name
        if name in ("TAILCALL", "CALLT", "CALLMT"):
            yield pc, pc, pc, "tail/" + name
        if name in ("CALL", "CALLFB", "CALLM"):
            count = row["b"] if c.is_jit else row["c"]
            if count in (0, 2):
                yield pc, pc, last, f"call/{name}.{count}"
        if name in ("VARARG", "VARG", "GETVARARGS"):
            count = row["c"] if c.version in ("5.4", "5.5") else row["b"]
            if count in (0, 2):
                yield pc, pc, pc, f"arguments/{name}.{count}"
        if c.is_luau and name.startswith("FASTCALL") and row.get("fallback_pc") is not None:
            yield pc, pc, last, "builtin/" + name
