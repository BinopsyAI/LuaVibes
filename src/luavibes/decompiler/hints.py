"""Conservative labels for unnamed slots. Never change register allocation or lifetimes."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from ..analysis.ssa import SSA
from ..chunk.prototype import Prototype
from ..literals import RESERVED
from ..opcodes import Instruction
from .ast import Statement


@dataclass(frozen=True, slots=True)
class NameHint:
    function: str
    register: int
    name: str
    pc: int
    reason: str


def _identifier(text: bytes, *, module: bool = False) -> str | None:
    if module:
        parts = re.split(rb"[./\\]", text)
        if not all(re.fullmatch(rb"[A-Za-z0-9_-]{1,48}", part) for part in parts):
            return None
        text = parts[-1].replace(b"-", b"_")
    if not re.fullmatch(rb"[A-Za-z][A-Za-z0-9_]{0,47}", text):
        return None
    value = text.decode("ascii")
    if re.fullmatch(r"(?:r\d+|arg\d+|slots_\d+)(?:_\d+)?", value):
        return None
    if value in RESERVED or value in {"arg", "global", "continue", "export", "type"}:
        return value + "_value"
    return value


def _key(p: Prototype, ssa: SSA, op: Instruction) -> bytes | None:
    if op.name in ("GETGLOBAL", "SETGLOBAL"):
        index = op.bx
    elif op.name in (
        "GETTABUP",
        "GETFIELD",
        "GETTABLE",
        "SELF",
        "SETFIELD",
        "SETTABLE",
        "SETTABUP",
    ):
        read = op.name.startswith("GET") or op.name == "SELF"
        operand = op.c if read else op.b
        if op.modern and op.name in ("GETFIELD", "GETTABUP", "SETFIELD", "SETTABUP"):
            index = operand
        elif op.modern and op.name == "SELF" and (op.k or op.version == "5.5"):
            index = operand
        elif not op.modern and operand >= op.rk_base:
            index = operand - op.rk_base
        else:
            key = ssa.constants.get(ssa.reads[op.pc].get(operand, (-1, -1)))
            return key if isinstance(key, bytes) else None
    else:
        return None
    value = p.constants[index]
    return value if isinstance(value, bytes) else None


def suggestions(p: Prototype, ssa: SSA) -> dict[int, tuple[str, int, str]]:
    """Choose at most one piece of evidence for each existing scratch name."""
    if p.locals:
        return {}
    defs = {v: i for i, instruction in enumerate(ssa.writes) for v in instruction.values()}
    code = ssa.cfg.code
    candidates: dict[int, list[tuple[str, int, str]]] = defaultdict(list)
    ambiguous = {reg for group in ssa.phis.values() for reg in group}
    # Do not label parameters, captured input positions or implicit vararg tables.
    version = code[0].version
    implicit = {"5.0": 1, "5.1": 4, "5.5": 2}.get(version, 0)
    start = p.params + int(bool(p.flags & implicit))
    for value, pc in defs.items():
        reg = value[0]
        if reg < start or reg in ambiguous:
            continue
        op = code[pc]
        uses = ssa.uses.get(value, [])
        if not uses:
            continue
        hint = None
        why = ""
        if op.name == "CALL" and op.c == 2:
            callee = ssa.reads[pc].get(op.a)
            origin = defs.get(callee) if callee is not None else None
            if origin is not None:
                key = _key(p, ssa, code[origin])
                arg = ssa.reads[pc].get(op.a + 1 + p.call_gap)
                value_arg = ssa.constants.get(arg) if arg is not None else None
                # A later closure can capture this argument slot. This
                # suppresses general propagation for the slot, but an
                # immediately preceding LOADK still describes this call.
                if arg is not None and defs.get(arg) == pc - 1 and code[pc - 1].name == "LOADK":
                    value_arg = p.constants[code[pc - 1].bx]
                if key == b"require" and op.b == 2 and isinstance(value_arg, bytes):
                    hint = _identifier(value_arg, module=True)
                    why = "module import"
                elif key and (
                    getter := re.fullmatch(
                        rb"(?:get|read|load|fetch)(?:_([A-Za-z]\w*)|([A-Z]\w*))", key
                    )
                ):
                    label = getter[1] or getter[2]
                    hint = _identifier(label[:1].lower() + label[1:])
                    why = "getter result"
        elif op.name in ("GETFIELD", "GETTABLE", "GETTABUP"):
            key = _key(p, ssa, op)
            if key and len(uses) > 1:
                hint = _identifier(key)
                why = "reused field"
        elif op.name == "CLOSURE":
            names = set()
            for use in uses:
                store = code[use]
                if store.name == "SETGLOBAL" and store.a == reg:
                    names.add(_key(p, ssa, store))
                elif (
                    store.name in ("SETFIELD", "SETTABLE", "SETTABUP")
                    and store.c == reg
                    and not store.k
                ):
                    names.add(_key(p, ssa, store))
            if len(names) == 1 and (key := next(iter(names))) is not None:
                hint = _identifier(key)
                why = "function assignment"
        elif op.name == "LEN" and len(uses) > 1:
            hint, why = "length", "reused length"
        elif op.name == "LEN" and code[uses[0]].name == "FORPREP" and reg == code[uses[0]].a + 1:
            # After conversion FORLOOP reads a new SSA value, but the
            # original length still supplies the numeric loop's limit.
            hint, why = "length", "numeric loop limit"
        elif op.name == "FORPREP" and all(code[use].name == "FORLOOP" for use in uses):
            # Internal loop bookkeeping does not create a second visible binding.
            continue
        if hint:
            candidates[reg].append((hint, pc, why))
        elif len(uses) > 1 or any(ssa.cfg.owner[pc] != ssa.cfg.owner[k] for k in uses):
            ambiguous.add(reg)
    return {
        reg: hints[0]
        for reg, hints in candidates.items()
        if len(hints) == 1 and reg not in ambiguous
    }


def surviving_slots(items: list[Statement], ssa: SSA, registers: list[str]) -> dict[int, set[int]]:
    """Identify definitions that still have a binding after folding.

    A getter result folded into a condition must not name a later use of
    the same physical slot. Track reads as well as writes, including the
    bindings needed by embedded closures.
    """
    definitions = {v: pc for pc, row in enumerate(ssa.writes) for v in row.values()}
    result: dict[int, set[int]] = defaultdict(set)
    for item in items:
        for stmt in item.walk():
            for root in (*stmt.lhs, *stmt.rhs):
                for expr in root.walk():
                    reg = expr.reg
                    if reg < 0 or expr.text != registers[reg]:
                        continue
                    pc = expr.pc
                    if not 0 <= pc < len(ssa.reads):
                        result[reg].add(-1)
                        continue
                    code = ssa.cfg.code[pc]
                    write = (
                        root is expr and any(root is x for x in stmt.lhs) and stmt.kind == "assign"
                    ) or (expr.kind == "capture" and code.name == "CLOSURE" and code.a == reg)
                    if write and code.test_copy:
                        pc += 1
                    access = ssa.writes if write else ssa.reads
                    value = access[pc].get(reg) if pc < len(access) else None
                    result[reg].add(definitions.get(value, -1) if value is not None else -1)
    return result
