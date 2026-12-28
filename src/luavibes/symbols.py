"""Apply explicit debug references without altering the executable chunk or input bytes."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis.ssa import local_slots
from .chunk import load
from .chunk.prototype import Chunk, Local, Prototype, SymbolInfo
from .comparison import changes, compatible
from .errors import LuaError
from .ir import captures
from .jit.opcodes import Op
from .jit.opcodes import decode as jit_instructions
from .jit.reader import Child, JitPrototype
from .opcodes import Instruction, OpcodeTable, instructions
from .opcodes.tables import TESTS

MAX_MAP = 32 * 1024 * 1024


def _fields(value: bytes | None) -> dict[str, Any]:
    return {
        "name": value.decode("utf-8", "backslashreplace") if value else None,
        "name_hex": value.hex() if value is not None else None,
    }


def symbol_map(target: Chunk, reference: Chunk) -> dict[str, Any]:
    """Build a JSON-serializable, digest-bound map for one matching debug dump."""
    if target.is_luau or reference.is_luau or target.is_stack or reference.is_stack:
        raise LuaError("symbol import is unavailable for this format")
    if not target.sha256:
        raise LuaError("symbol matching requires an original chunk digest")
    if not compatible(target, reference):
        raise LuaError("symbol reference has a different Lua version, numeric or call layout")
    if reference.stripped:
        raise LuaError("symbol reference has no debug information")
    functions = []
    for (path, p), (_, q) in zip(target.main.walk(), reference.main.walk(), strict=True):
        different = changes(p, q)
        if different:
            raise LuaError(f"symbol reference differs at {path}: {', '.join(different)}")
        bounds = [p.line_defined, p.last_line]
        ref = [q.line_defined, q.last_line]
        allow_lines = bounds == ref or (target.is_jit and not p.lines and bounds == [0, 0])
        functions.append(
            {
                "path": path,
                "instructions": len(p.code),
                "target_definition_range": bounds,
                "reference_definition_ranges": [ref],
                "candidate_line_by_pc": q.lines.copy() if q.lines and allow_lines else None,
                "locals": [
                    {**_fields(v.name), "start_pc": v.start + 1, "end_pc_exclusive": v.end + 1}
                    for v in q.locals
                ],
                "upvalues": [{"index": n, **_fields(u.name)} for n, u in enumerate(q.upvalues)],
            }
        )
    return {
        "schema": "luavibes.symbols.v1",
        "stripped_sha256": target.sha256,
        "reference_sha256": reference.sha256,
        "functions": functions,
    }


def _int(n: Any, low: int = 0, high: int = 0xFFFFFFFF) -> int:
    if type(n) is not int or not low <= n <= high:
        raise LuaError(f"invalid symbol integer, expected {low}..{high}")
    return n


def _name(row: dict[str, Any]) -> bytes | None:
    text = row.get("name")
    if text is not None and not isinstance(text, str):
        raise LuaError("invalid symbol name")
    if row.get("name_hex") is not None:
        value = bytes.fromhex(row["name_hex"])
        if text is not None and value.decode("utf-8", "backslashreplace") != text:
            raise LuaError("symbol name and raw bytes disagree")
    elif text is not None:
        value = text.encode("utf8")
    else:
        return None
    if len(value) > 65536 or b"\x00" in value:
        raise LuaError("invalid length or NUL in symbol name")
    return value


def _objects(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise LuaError("expected an array of symbol records")
    return rows


def _bounds(pair: Any, *, first_only: bool) -> tuple[int, int]:
    if not isinstance(pair, list) or len(pair) != 2:
        raise LuaError("invalid function line range")
    first = _int(pair[0])
    if first_only:
        # Lua 5.0 records only the definition line. The zero end is a sentinel.
        return first, _int(pair[1], 0, 0)
    return first, _int(pair[1], first)


def _lines(path: str, p: Prototype, entry: dict[str, Any], chunk: Chunk) -> list[int]:
    bounds = (p.line_defined, p.last_line)
    if (
        "target_definition_range" in entry
        and _bounds(entry["target_definition_range"], first_only=chunk.version == "5.0") != bounds
    ):
        raise LuaError(f"wrong target line range at {path}")
    offered = entry.get("candidate_line_by_pc")
    if offered is None:
        return p.lines.copy()
    if not isinstance(offered, list) or len(offered) != len(p.code):
        raise LuaError(f"invalid line table at {path}")
    ranges = entry.get("reference_definition_ranges", [])
    if not isinstance(ranges, list):
        raise LuaError("invalid source range records")
    # Stripping LuaJIT removes even the function definition bounds. An
    # unambiguous donor can supply this check, without changing the target.
    references = {_bounds(ref, first_only=chunk.version == "5.0") for ref in ranges}
    if chunk.is_jit and not p.lines and bounds == (0, 0) and len(references) == 1:
        bounds = next(iter(references))
    if references - {bounds}:
        raise LuaError(f"symbol line ranges disagree at {path}")
    first, last = bounds
    lines = [_int(n) for n in offered]
    if any(n < max(1, first) or (last and n > last) for n in lines):
        raise LuaError(f"invalid source line at {path}")
    if p.lines and p.lines != lines:
        raise LuaError(f"symbol lines conflict with existing debug data at {path}")
    return lines


def _slots(path: str, p: Prototype) -> dict[int, list[Local]]:
    """Check lexical nesting before assigning names to physical slots."""
    if p.locals and (len(p.locals) < p.params or any(v.start for v in p.locals[: p.params])):
        raise LuaError(f"invalid parameter lifetimes at {path}")
    slots: dict[int, list[Local]] = {}
    start = 0
    for reg, var in local_slots(p):
        if var.start < start:
            raise LuaError(f"unordered symbol locals at {path}")
        start = var.start
        if var.start == var.end:
            continue
        if reg and var.end > slots[reg - 1][-1].end:
            raise LuaError(f"crossing local lifetimes at {path}")
        slots.setdefault(reg, []).append(var)
    return slots


def _close_level(op: Instruction | Op) -> int | None:
    if op.name in ("CLOSE", "UCLO"):
        return op.a
    if isinstance(op, Instruction) and op.version in ("5.2", "5.3") and op.name == "JMP" and op.a:
        return op.a - 1
    return None


def _returns(op: Instruction | Op) -> bool:
    return op.name.startswith("RET") or op.name in ("TAILCALL", "CALLT", "CALLMT")


def _ends_capture(code: Sequence[Instruction | Op], reg: int, end: int) -> bool:
    # Different compilers put the end of a local before or after the close
    # instruction. An ordinary return also closes the whole frame.
    if end == len(code):
        return True
    for op in code[max(0, end - 1) : end + 1]:
        level = _close_level(op)
        if _returns(op) or (level is not None and level <= reg):
            return True
    return False


def _check_close(
    path: str,
    code: Sequence[Instruction | Op],
    op: Instruction | Op,
    level: int,
    captured: dict[int, Local],
) -> None:
    # A break or goto may close a variable before its lexical end. Follow
    # the exit edge, which must not continue inside the closed binding.
    dest = op.target
    if op.name == "CLOSE" and op.pc + 1 < len(code):
        following = code[op.pc + 1]
        dest = following.target if following.name == "JMP" else op.pc + 1
    if dest is None or not 0 <= dest < len(code) or _returns(code[dest]):
        return
    closing = _close_level(code[dest])
    for reg, local in captured.items():
        # A jump to a closing label can meet the normal close for the same slot.
        if closing is not None and closing <= reg:
            continue
        if reg >= level and op.pc < local.end and local.start < dest < local.end:
            raise LuaError(f"captured local outlives its close at {path} pc {op.pc + 1}")


def _validate_bindings(path: str, p: Prototype, version: str, table: OpcodeTable | None) -> None:
    # A digest binds the map to the bytecode, not the local table to its
    # captures. Splitting a captured slot can silently lose later writes.
    slots = _slots(path, p)
    if not slots and not p.children:
        return

    # A zero-length recursive declaration can start exactly when all outer
    # locals expire. It has no active slot, but its declaration PC is known.
    empty = {v.start: v for v in reversed(p.locals) if v.start == v.end}

    def at(reg: int, pc: int) -> Local | None:
        records = slots.get(reg, [])
        pos = bisect_right(records, pc, key=lambda v: v.start)
        return records[pos - 1] if pos and pc < records[pos - 1].end else None

    code: Sequence[Instruction | Op]
    if isinstance(p, JitPrototype):
        code = list(jit_instructions(p, version))
    else:
        code = puc = list(instructions(p, version, table))
    captured: dict[int, Local] = {}
    targets = {i.target for i in code if i.target is not None}
    targets.update(i.pc + 2 for i in code if i.name in TESTS)
    for op in code:
        level = _close_level(op)
        if level is not None:
            # Lua 5.5 can leave a dead CLOSE just after a goto.
            if (
                op.name == "CLOSE"
                and op.pc
                and code[op.pc - 1].name == "JMP"
                and op.pc not in targets
            ):
                continue
            _check_close(path, code, op, level, captured)
            continue
        if op.name in ("FORLOOP", "FORL", "IFORL", "TFORCALL", "ITERC", "ITERN") or (
            version in ("5.0", "5.1") and op.name == "TFORLOOP"
        ):
            if not slots:
                continue
            if op.name in ("FORLOOP", "FORL", "IFORL"):
                start = op.target
                first, count = op.a + (0 if version == "5.0" else 2 if version == "5.5" else 3), 1
            else:
                start = code[op.pc + 1].target if op.pc + 1 < len(code) else None
                if isinstance(op, Op):
                    first, count = op.a, op.b - 1
                elif version == "5.0":
                    first, count = op.a + 2, op.c + 1
                else:
                    first, count = op.a + (4 if version == "5.4" else 3), op.c
            if start is not None and start < op.pc:
                for reg in range(first, first + count):
                    local = at(reg, start)
                    if local is None or local.start != start:
                        raise LuaError(f"wrong loop variable lifetime at {path} pc {start + 1}")
            continue
        resume = op.pc + 1
        if isinstance(op, Op) and op.name == "FNEW" and isinstance(p, JitPrototype):
            obj = p.objects[op.d] if op.d < len(p.objects) else None
            if not isinstance(obj, Child):
                raise LuaError(f"invalid child at {path} pc {resume}")
            bindings = p.children[obj.index].upvalues
        elif isinstance(op, Instruction) and op.name == "CLOSURE":
            bindings = captures(p, puc, op)
            if version in ("5.0", "5.1"):
                resume += len(bindings)
        else:
            continue
        for uv in bindings:
            index = uv.index
            if index is None:
                raise LuaError(f"missing capture index at {path}")
            name: bytes | None
            if uv.instack:
                if not p.locals:
                    continue
                local = at(index, op.pc)
                if local is None and index == op.a:
                    # A recursive declaration starts after CLOSURE and its
                    # inline binding words, sometimes with an empty lifetime.
                    local = at(index, resume) or empty.get(resume)
                    if local and local.start != resume:
                        local = None
                if local is None or not _ends_capture(code, index, local.end):
                    raise LuaError(f"invalid captured local lifetime at {path} pc {op.pc + 1}")
                captured[index] = local
                name = local.name
            else:
                if index >= len(p.upvalues):
                    raise LuaError(f"invalid upvalue index at {path}")
                name = p.upvalues[index].name
            if name is not None and uv.name is not None and name != uv.name:
                raise LuaError(f"conflicting capture name at {path} pc {op.pc + 1}")


def _apply(
    target: Chunk, data: dict[str, Any], kind: str, digest: str | None, table: OpcodeTable | None
) -> Chunk:
    if data.get("schema", "luavibes.symbols.v1") not in (
        "luavibes.symbols.v1",
        "luadec.symbols.v1",
    ):
        raise LuaError("unsupported symbol map schema")
    if not target.sha256 or data.get("stripped_sha256") != target.sha256:
        raise LuaError("symbol map SHA-256 does not match this chunk")
    records = _objects(data["functions"])
    by_path = {v["path"]: v for v in records}
    if len(records) != len(by_path) or set(by_path) != {name for name, _ in target.main.walk()}:
        raise LuaError("symbol map needs exactly one entry for each function path")
    added_lines: list[str] = []
    missing_lines: list[str] = []
    locals_count = upvalues_count = 0

    def merge(path: str, p: Prototype) -> Prototype:
        nonlocal locals_count, upvalues_count
        entry = by_path[path]
        if _int(entry["instructions"]) != len(p.code):
            raise LuaError(f"wrong symbol instruction count at {path}")
        lines = _lines(path, p, entry, target)
        if lines and not p.lines:
            added_lines.append(path)
        if not lines:
            missing_lines.append(path)
        variables = []
        for v in _objects(entry["locals"]):
            name = _name(v)
            if not name:
                raise LuaError(f"missing local name at {path}")
            begin = _int(v["start_pc"], 1, len(p.code) + 1)
            end = _int(v["end_pc_exclusive"], begin, len(p.code) + 1)
            variables.append(Local(name, begin - 1, end - 1))
        if p.locals and variables and variables != p.locals:
            raise LuaError(f"symbol locals conflict with existing debug data at {path}")
        if not p.locals:
            locals_count += len(variables)
        ups = [replace(u) for u in p.upvalues]
        entries = _objects(entry["upvalues"])
        if len(entries) != len(ups):
            raise LuaError(f"wrong upvalue count at {path}")
        for i, v in enumerate(entries):
            if _int(v["index"]) != i:
                raise LuaError(f"invalid upvalue index at {path}")
            label = _name(v)
            if label is None:
                continue
            if ups[i].name is not None and ups[i].name != label:
                raise LuaError(f"symbol upvalue conflicts at {path}")
            if ups[i].name is None:
                upvalues_count += 1
                ups[i].name = label
        result = replace(
            p,
            lines=lines,
            locals=variables or p.locals.copy(),
            upvalues=ups,
            children=[merge(f"{path}.{i}", c) for i, c in enumerate(p.children)],
        )
        _validate_bindings(path, result, target.version, table)
        return result

    main = merge("main", target.main)
    if not (added_lines or locals_count or upvalues_count) and target.stripped:
        raise LuaError("symbol map supplied no usable metadata")
    info = SymbolInfo(
        kind,
        digest,
        target.stripped,
        locals_count,
        upvalues_count,
        tuple(added_lines),
        tuple(missing_lines),
    )
    return replace(target, main=main, symbols=info)


class MissingSymbols(LuaError):
    """A symbol directory did not contain a file for this digest."""


def symbol_file(path: Path, target: Chunk) -> Path:
    if not path.is_dir():
        return path
    if (
        not target.sha256
        or len(target.sha256) != 64
        or not all(c in "0123456789abcdef" for c in target.sha256)
    ):
        raise LuaError("need original SHA-256 to select a symbol map")
    name = target.sha256 + ".json"
    for root in (path, path / "maps"):
        candidate = root / name
        if not root.is_symlink() and not candidate.is_symlink() and candidate.is_file():
            return candidate
    raise MissingSymbols(f"no symbols for chunk {target.sha256}")


def apply_symbols(
    target: Chunk,
    reference: Path | str | Chunk | dict[str, Any],
    *,
    table: OpcodeTable | None = None,
) -> Chunk:
    """Return a new chunk with candidate names and source lines.

    A binary donor must match every executable field. A JSON reference
    is user-supplied metadata. No path in it is opened or executed.
    """
    if target.is_luau or target.is_stack:
        raise LuaError("symbol import is unavailable for this format")
    if target.symbols is not None:
        raise LuaError("symbols have already been applied")
    digest = None
    try:
        if isinstance(reference, (str, Path)):
            path = symbol_file(Path(reference), target)
            if not path.is_file():
                raise LuaError("expected a regular symbol file")
            with path.open("rb") as stream:
                magic = stream.read(4)
                if not magic.startswith((b"\x1bLua", b"\x1bLJ", b"#!")):
                    stream.seek(0)
                    raw = stream.read(MAX_MAP + 1)
                    if len(raw) > MAX_MAP:
                        raise LuaError("symbol map exceeds size limit")
                    digest = hashlib.sha256(raw).hexdigest()
                    reference = json.loads(raw)
                else:
                    reference = load(path)
                    if reference.offset + reference.length != path.stat().st_size:
                        raise LuaError("expected one complete debug reference chunk")
        if isinstance(reference, Chunk):
            return _apply(
                target, symbol_map(target, reference), "debug-chunk", reference.sha256, table
            )
        if not isinstance(reference, dict):
            raise LuaError("expected a JSON symbol map or debug chunk")
        return _apply(target, reference, "json", digest, table)
    except LuaError:
        raise
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise LuaError(f"invalid symbol map: {exc}") from exc
