"""Suggest small, deterministic test inputs from register uses. No code runs here."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from luavibes.analysis import SSA, Value, analyze
from luavibes.chunk.prototype import Chunk, Prototype
from luavibes.decompiler.bindings import close_level
from luavibes.decompiler.hints import _key
from luavibes.errors import LuaError
from luavibes.inspection.selection import resolve
from luavibes.ir import captures
from luavibes.jit.lower import IR_TABLE, lower
from luavibes.opcodes import Instruction
from luavibes.opcodes.tables import BINARY, COMPARE

# The wire format allows 64 arguments and 255 captures. Limit the depth
# and fan-out of *suggestions* as well. Large records can be edited by hand.
_MAX_FIELDS = 32
_MAX_DEPTH = 6
_MAX_NODES = 512
_STRING_METHODS = frozenset(
    "byte find format gmatch gsub len lower match rep reverse sub upper".split()
)


@dataclass(slots=True, eq=False)
class _Shape:
    kinds: set[str] = field(default_factory=set)
    fields: dict[int | str, _Shape] = field(default_factory=dict)
    results: dict[int, _Shape] = field(default_factory=dict)
    library: str = ""
    environment: bool = False

    def member(self, name: int | str | None) -> _Shape | None:
        if self.environment or self.library:
            if not isinstance(name, str) or "." in self.library:
                return None
            return _Shape(library=f"{self.library}.{name}" if self.library else name)
        self.kinds.add("table")
        if name is None or (name not in self.fields and len(self.fields) >= _MAX_FIELDS):
            return None
        return self.fields.setdefault(name, _Shape())


def _field(p: Prototype, ssa: SSA, op: Instruction) -> int | str | None:
    # Only field identifiers become keys. In particular '$returns' and
    # other input tags cannot be introduced by strings inside a dump.
    name = _key(p, ssa, op)
    if name is not None:
        if re.fullmatch(rb"[A-Za-z_][A-Za-z0-9_]{0,31}", name):
            return name.decode("ascii")
        return None
    if op.name == "GETI":
        return op.c
    if op.name == "SETI":
        return op.b
    read = op.name in ("GETTABLE", "SELF")
    pos = op.c if read else op.b
    if not op.modern and pos >= op.rk_base:
        key = p.constants[pos - op.rk_base]
    elif op.name in ("GETTABLE", "SETTABLE"):
        key = ssa.constants.get(ssa.reads[op.pc].get(pos, (-1, -1)))
    else:
        return None
    if (
        isinstance(key, (int, float))
        and not isinstance(key, bool)
        and 0 <= key <= 255
        and int(key) == key
    ):
        return int(key)
    return None


def _environment(chunk: Chunk, path: str) -> set[int]:
    """Follow inherited top-level _ENV slots, even without debug names."""
    if chunk.is_jit or chunk.version < "5.2":
        return set()
    p = chunk.main
    slots = {0} if p.upvalues else set()
    for component in path.split(".")[1:]:
        p = p.children[int(component)]
        slots = {i for i, u in enumerate(p.upvalues) if u.instack is False and u.index in slots}
    return slots


@dataclass(slots=True)
class _Frame:
    args: list[_Shape]
    returned: tuple[Prototype, list[_Origins]] | None = None


_Origins = tuple[_Shape, ...]


def _merge(groups: Iterable[_Origins]) -> _Origins:
    # A phi may select either input. Retain their order but cap the
    # analysis work on wide branches.
    origins: dict[_Shape, None] = {}
    for group in groups:
        for ref in group:
            origins[ref] = None
            if len(origins) >= 8:
                return tuple(origins)
    return tuple(origins)


def _constrain(items: _Origins, kind: str) -> None:
    for item in items:
        item.kinds.add(kind)


def _library_call(lib: str, args: _Origins) -> None:
    if lib in ("next", "pairs", "ipairs", "rawget", "rawset", "unpack") or lib.startswith("table."):
        _constrain(
            args, "list" if lib in ("ipairs", "unpack", "table.concat", "table.unpack") else "table"
        )
    elif lib.startswith("string."):
        _constrain(args, "text")
    elif lib.startswith(("math.", "bit.")) or lib == "tonumber":
        _constrain(args, "number")
    elif lib == "assert":
        _constrain(args, "required")


def _comparison(p: Prototype, s: SSA, op: Instruction, refs: dict[Value, _Origins]) -> None:
    # Use the constant's type without copying its value into the file.
    # Vary operands independently to reach equality and both orderings.
    kinds = set()
    reads = s.reads[op.pc].values()
    constants = [p.constants[slot] for slot in s.cfg.effects[op.pc].constants]
    constants.extend(s.constants[v] for v in reads if v in s.constants)
    for val in constants:
        if isinstance(val, bytes):
            kinds.add("text")
        elif isinstance(val, bool):
            kinds.add("boolean")
        elif val is None:
            kinds.add("optional")
        else:
            kinds.add("number")
    kind = next(iter(kinds)) if len(kinds) == 1 else "number"
    inputs = [refs[v] for v in reads if v in refs]
    for pos, items in enumerate(inputs):
        _constrain(items, kind)
        if pos:
            _constrain(items, "other")


def _linked_inputs(
    p: Prototype,
    s: SSA,
    origin: Instruction,
    ret: int,
    refs: dict[Value, _Origins],
    up: list[_Origins],
) -> list[_Origins]:
    """A closure observes its live cell, including updates made before return."""
    code = s.cfg.code
    linked: list[_Origins] = []
    for u in captures(p, code, origin):
        reg = u.index
        if reg is None:
            linked.append(())
        elif not u.instack:
            linked.append(up[reg])
        else:
            values = refs.get(s.reads[origin.pc].get(reg, (-1, -1)), ())
            for pc in range(origin.pc + 1, ret):
                if pc in s.cfg.bindings or s.cfg.owner[pc] not in s.cfg.idom:
                    continue
                if 0 <= close_level(code[pc]) <= reg:
                    break
                if reg in s.writes[pc]:
                    new = refs.get(s.writes[pc][reg], ())
                    if s.cfg.dominates(s.cfg.owner[pc], s.cfg.owner[ret]):
                        values = new
                    else:
                        values = _merge((values, new))
            linked.append(values)
    return linked


def _frame(chunk: Chunk, p: Prototype, up: list[_Origins], *, jit: bool, follow: bool) -> _Frame:
    """Track input origins through copies, field reads and fixed call results."""
    if p.params > 64:
        raise LuaError("more than 64 fixed parameters, supply a manual test vector")
    frame = _Frame([_Shape() for _ in range(p.params)])
    s = analyze(p, chunk.header.version, IR_TABLE if jit else None, header=chunk.header)
    refs: dict[Value, _Origins] = {(k, 0): (item,) for k, item in enumerate(frame.args)}
    closures: dict[Value, Instruction] = {}
    returns: list[tuple[int, Instruction | None]] = []
    stores: dict[tuple[_Shape, int | str], deque[tuple[int, _Origins]]] = {}
    bindings = up.copy()
    code = s.cfg.code
    for op in code:
        pc = op.pc
        block = s.cfg.owner[pc]
        if pc in s.cfg.bindings or block not in s.cfg.idom:
            continue
        for phi in s.phis.get(pc, {}).values():
            refs[phi.value] = _merge(refs[v] for v in phi.incoming.values() if v in refs)
        read, write = s.reads[pc], s.writes[pc]
        a, b = op.a, op.b
        name = op.name

        def get(reg: int, sources: dict[int, Value] = read) -> _Origins:
            return refs.get(sources.get(reg, (-1, -1)), ())

        def put(reg: int, items: _Origins, dest: dict[int, Value] = write) -> None:
            if items and reg in dest:
                refs[dest[reg]] = items

        if name == "MOVE":
            put(a, get(b))
            src = read.get(b)
            if follow and src is not None and src in closures and a in write:
                closures[write[a]] = closures[src]
        elif name == "GETUPVAL":
            put(a, bindings[b])
        elif name == "SETUPVAL":
            bindings[b] = get(a)
        elif name == "GETGLOBAL":
            if isinstance(label := _key(p, s, op), bytes) and len(label) <= 32:
                put(a, (_Shape(library=label.decode("ascii", "replace")),))
        elif name in ("GETFIELD", "GETI", "GETTABLE", "GETTABUP", "SELF"):
            parents = bindings[b] if name == "GETTABUP" else get(b)
            if name == "SELF":
                put(a + 1, parents)
            key = _field(p, s, op)
            values = []
            for table in parents:
                history = stores.get((table, key)) if key is not None else None
                for owner, origins in reversed(history or ()):
                    values.append(origins)
                    if s.cfg.dominates(owner, block):
                        break
                else:
                    # An assignment on one branch leaves the input field
                    # in place on paths without an executed assignment.
                    if (field_shape := table.member(key)) is not None:
                        values.append((field_shape,))
            put(a, _merge(values))
        elif name in ("SETTABLE", "SETFIELD", "SETI", "SETTABUP", "SETLIST"):
            parents = bindings[a] if name == "SETTABUP" else get(a)
            _constrain(parents, "table")
            if name != "SETLIST" and (key := _field(p, s, op)) is not None:
                constant = op.k if op.modern else op.c >= op.rk_base
                for table in parents:
                    entry = (block, () if constant else get(op.c))
                    history = stores.setdefault((table, key), deque(maxlen=8))
                    if history and history[-1][0] == block:
                        history[-1] = entry
                    else:
                        history.append(entry)
        elif name in ("TEST", "TESTSET", "NOT"):
            for r in read:
                _constrain(get(r), "boolean")
            # In the normalized graph the conditional copy is defined
            # on the taken jump, not at the preceding test.
            if name == "TESTSET" and pc + 1 < len(code) and code[pc + 1].name == "JMP":
                put(a, get(b), s.writes[pc + 1])
        elif op.semantic in BINARY or name in ("UNM", "BNOT", "FORPREP"):
            for r in read:
                _constrain(get(r), "number")
        elif op.semantic in COMPARE or name in ("GTI", "GEI"):
            _comparison(p, s, op, refs)
        elif name in ("LEN", "CONCAT"):
            for r in read:
                _constrain(get(r), "text")
        elif name == "VARARG":
            for reg in sorted(write):
                arg = p.params + reg - a
                if p.params <= arg < 64:
                    while len(frame.args) <= arg:
                        frame.args.append(_Shape())
                    put(reg, (frame.args[arg],))
        elif name == "TFORCALL" or (name == "TFORLOOP" and op.version == "5.1"):
            _constrain(get(a), "iterator")
        elif name in ("CALL", "TAILCALL"):
            results: dict[int, list[_Shape]] = {}
            for fn in get(a):
                if fn.library:
                    _library_call(fn.library, get(a + 1 + p.call_gap))
                else:
                    fn.kinds.add("call")
                    for reg in write:
                        if a <= reg < a + 8:
                            results.setdefault(reg, []).append(
                                fn.results.setdefault(reg - a, _Shape())
                            )
            for register, inputs in results.items():
                put(register, tuple(inputs))
        elif follow and name == "CLOSURE" and a in write:
            closures[write[a]] = op
        if follow and name in ("RETURN", "RETURN0", "RETURN1", "TAILCALL"):
            returning = name == "RETURN1" or (name == "RETURN" and b == 2)
            returns.append((pc, closures.get(read.get(a, (-1, -1))) if returning else None))
    if follow:
        if len(returns) != 1 or (origin := returns[0][1]) is None:
            raise LuaError("--invoke-return requires a single directly returned closure")
        child = p.children[origin.bx]
        frame.returned = (child, _linked_inputs(p, s, origin, returns[0][0], refs, bindings))
    return frame


class _Vector:
    def __init__(self, index: int):
        self.index = index
        self.remaining = _MAX_NODES

    def make(self, item: _Shape, depth: int = 0) -> Any:
        if item.environment:
            return {"$input": "environment"}
        if depth >= _MAX_DEPTH or self.remaining <= 0:
            return 1
        self.remaining -= 1
        n = self.index
        kinds = item.kinds
        if "iterator" in kinds:
            # A finite iterator reaches the terminating nil on its next call.
            return {"$sequence": [[1, "item"]]}
        if kinds & {"boolean", "optional"} and "required" not in kinds and n % 4 == 2:
            return None
        if "call" in kinds:
            if not item.results:
                return {"$returns": [(1, False, None, "item")[n % 4]]}
            width = max(item.results, default=0) + 1
            return {
                "$returns": [
                    self.make(item.results[k], depth + 1) if k in item.results else None
                    for k in range(width)
                ]
            }
        if item.fields or "table" in kinds or "list" in kinds:
            # A string method and a method on a table can use the
            # same lookup. Offer both interpretations on different rows.
            if (
                item.fields
                and n % 2
                and all(
                    key in _STRING_METHODS and "call" in child.kinds
                    for key, child in item.fields.items()
                )
            ):
                return "item"
            fields = {k: self.make(v, depth + 1) for k, v in item.fields.items()}
            if "list" in kinds:
                fields.setdefault(1, n + 1)
            if any(isinstance(k, int) for k in fields):
                return {"$table": [[k, v] for k, v in fields.items()]}
            return fields
        if "text" in kinds and "number" in kinds:
            return str(n + 1)
        if "text" in kinds:
            return ("item", "sample", "1", "")[n % 4]
        if "number" in kinds:
            if "other" in kinds and n % 4 in (1, 2):
                return n + 2 if n % 4 == 1 else n
            return n + 1
        if "required" in kinds:
            return True
        if "boolean" in kinds:
            return (True, False, None, 0)[n % 4]
        return (1, False, 0, None, "test", {})[n % 6]


def suggest(
    chunk: Chunk, function: str, *, count: int = 4, invoke_return: bool = False
) -> list[dict[str, Any]]:
    """Return candidate JSON rows. No inferred value is a verified runtime input."""
    if not 1 <= count <= 16:
        raise ValueError("suggestion count must be between 1 and 16")
    path, _ = resolve(chunk, function)
    env = _environment(chunk, path)
    native = lower(chunk) if chunk.is_jit else chunk
    _, p = resolve(native, path)
    external = [_Shape(environment=k in env) for k in range(len(p.upvalues))]
    inputs: list[_Origins] = [(item,) for item in external]
    root = _frame(native, p, inputs, jit=chunk.is_jit, follow=invoke_return)
    child = None
    if root.returned is not None:
        code, links = root.returned
        child = _frame(native, code, links, jit=chunk.is_jit, follow=False)
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(count):
        vector = _Vector(index)
        row: dict[str, Any] = {"args": [vector.make(i) for i in root.args]}
        if path != "main" and external:
            row["captures"] = [vector.make(i) for i in external]
        if child is not None:
            row["invoke"] = [{"args": [vector.make(i) for i in child.args]}]
        # Python considers False and 0 equal. Lua distinguishes them,
        # and in particular takes opposite branches on these inputs.
        encoded = json.dumps(row, ensure_ascii=True, sort_keys=True)
        if encoded not in seen:
            seen.add(encoded)
            output.append(row)
    return output
