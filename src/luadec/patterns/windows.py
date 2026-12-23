"""Small compiler idioms over checked register effects, shared by mining and recovery."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..analysis import SSA
from ..chunk.prototype import Prototype
from ..opcodes import Instruction
from ..opcodes.tables import BINARY, COMPARE, MM, STACK_COMPARE, UNARY


@dataclass(frozen=True, slots=True)
class Window:
    """A consumer and its inputs, in physical evaluation order, in one basic block."""

    key: str
    pc: int
    first: int
    last: int
    definitions: tuple[int, ...]
    registers: tuple[int, ...]
    users: tuple[int, ...]
    reversed: bool


def _boolean(p: Prototype, code: list[Instruction], pc: int) -> tuple[str, int, int] | None:
    """Require the whole test and both branches writing the same result slot."""
    if pc + 3 >= len(code) or code[pc + 1].name != "JMP":
        return None
    jump, left, right = code[pc + 1 : pc + 4]
    if left.name == "LFALSESKIP" and right.name == "LOADTRUE":
        shape = "skip"
    elif left.name == right.name == "LOADBOOL" and (left.b, left.c, right.b, right.c) == (
        0,
        1,
        1,
        0,
    ):
        shape = "bool"
    elif (
        left.name in ("LOADK", "LOADNIL")
        and right.name == "JMP"
        and right.target == pc + 5
        and pc + 4 < len(code)
    ):
        right = code[pc + 4]
        if right.name != "LOADK":
            return None
        if p.stack_version:
            if left.name != "LOADNIL" or left.a != left.b or p.constants[right.bx] != 1:
                return None
        elif (
            left.name != "LOADK"
            or p.constants[left.bx] is not False
            or p.constants[right.bx] is not True
        ):
            return None
        shape = "branch"
    else:
        return None
    if left.a != right.a or jump.target != right.pc:
        return None
    return shape, left.a, right.pc


def _producer(p: Prototype, ssa: SSA, at: int) -> tuple[str, int] | None:
    g = ssa.cfg
    i = g.code[at]
    if g.effects[at].writes != (i.a,) or at in g.bindings:
        return None
    if p.stack_version and i.name == "MOVE" and i.b < i.a:
        return "PUSHLOCAL", at
    if i.name == "GETGLOBAL" or (i.name == "GETTABUP" and not g.effects[at].reads):
        return i.name, at
    if i.name == "CALL" and i.b == 1 and i.c == 2 and at > g.owner[at]:
        start = g.code[at - 1]
        if (
            start.name in ("GETGLOBAL", "GETTABUP")
            and not g.effects[at - 1].reads
            and start.a == i.a
            and at - 1 not in g.bindings
        ):
            return start.name + "+CALL1", at - 1
    if i.name == "CALL" and i.c == 2:
        # The callee and its arguments are outside this window. Retention
        # of a result can still be learned from the destination slot.
        return "RESULT1", at
    if i.semantic == "GETTABLE" and i.name != "GETVARG":
        return i.name + ".field" if g.effects[at].constants else i.name, at
    if i.name == "CLOSURE" and not p.stack_version and i.bx not in p.shared_closures:
        return "CLOSURE", at
    if i.name == "VARARG" and i.count == 2 and not i.k:
        return "VARARG1", at
    if i.name == "LOADK":
        return "LOADK." + type(p.constants[i.bx]).__name__, at
    if i.name in ("LOADI", "LOADF"):
        return i.name, at
    return None


def _consumer(p: Prototype, ssa: SSA, i: Instruction) -> tuple[str, int, int] | None:
    """Describe operand forms and register allocation, independent of constant pool order."""
    code = ssa.cfg.code
    pc, name, last, dest = i.pc, i.name, i.pc, i.a
    if i.semantic in COMPARE:
        result = _boolean(p, code, pc)
        if result is None:
            # Conditions have no result register. Keep the direction of
            # the paired jump and distinguish them from boolean values.
            if pc + 1 >= len(code) or code[pc + 1].name != "JMP":
                return None
            target = code[pc + 1].target
            if target is None or target <= pc + 1:
                return None
            shape, dest, last = "guard", -1, pc + 1
        else:
            shape, dest, last = result
        name += f".{shape}.{i.k if i.modern else i.a}"
    elif i.semantic in BINARY and i.modern:
        if pc + 1 >= len(code) or code[pc + 1].name not in MM:
            return None
        mm = code[pc + 1]
        # Include the original tag method and operand flip. An ADDI alone
        # cannot distinguish subtraction from addition with a negative RHS.
        name += f".{mm.name}.{mm.c}.{mm.k}"
        last = pc + 1
    elif i.name in ("SETGLOBAL", "SETTABUP"):
        if (
            p.stack_version
            or code[pc - 1].name != "CLOSURE"
            or len(ssa.cfg.effects[pc].constants) != 1
        ):
            return None
        dest = -1
    elif i.name == "MOVE" and not p.stack_version:
        value = ssa.writes[pc].get(i.a)
        uses = ssa.uses.get(value, []) if value is not None else []
        if len(uses) != 1 or i.a != i.b + 1:
            return None
        call = code[uses[0]]
        if (
            call.name not in ("CALL", "TAILCALL")
            or call.a != i.a
            or call.pc <= pc
            or ssa.cfg.owner[call.pc] != ssa.cfg.owner[pc]
            or ssa.reads[call.pc].get(i.a) != value
        ):
            return None
        name += "." + call.name
        last = call.pc
    elif i.semantic == "RETURN":
        if i.name not in ("RETURN", "RETURN1") or (i.name == "RETURN" and i.b != 2):
            return None
        # A trailing empty return can encode the number of live locals.
        if pc + 1 == len(code) - 1:
            end = code[pc + 1]
            if end.name == "RETURN0" or (end.name == "RETURN" and end.b == 1):
                name += f".{end.name}.{end.a - i.a}"
                last = end.pc
    elif not (
        i.semantic in BINARY
        or i.name in UNARY
        or i.name in STACK_COMPARE
        or i.name in ("GETFIELD", "GETI", "GETTABLE")
    ):
        return None
    if not i.modern and i.b >= i.rk_base and (i.semantic in BINARY or i.semantic in COMPARE):
        name += ".leftK"
    for k in ssa.cfg.effects[pc].constants:
        name += "." + type(p.constants[k]).__name__
    return name, dest, last


def windows(p: Prototype, ssa: SSA) -> Iterator[Window]:
    """Only adjacent single-use definitions, with no intervening operations or join."""
    g = ssa.cfg
    for op in g.code:
        pc = op.pc
        reads = g.effects[pc].reads
        if len(reads) not in (1, 2) or g.owner[pc] not in g.idom or pc == g.owner[pc]:
            continue
        if len(reads) == 2 and reads[0] == reads[1]:
            continue
        description = _consumer(p, ssa, op)
        if description is None:
            continue
        name, dest, last = description
        at = pc
        inputs: list[tuple[int, int, str]] = []
        for _ in reads:
            definition = at - 1
            if definition < g.owner[pc]:
                break
            source = _producer(p, ssa, definition)
            if source is None:
                break
            reg = g.code[definition].a
            value = ssa.writes[definition].get(reg)
            if (
                reg not in reads
                or value is None
                or ssa.reads[pc].get(reg) != value
                or ssa.uses.get(value) != [pc]
            ):
                break
            kind, at = source
            inputs.append((definition, reg, kind))
        if len(inputs) != len(reads):
            continue
        inputs.reverse()
        regs = tuple(reg for _, reg, _ in inputs)
        users = [pc] * len(inputs)
        if p.stack_version:
            # PUSHLOCAL copies a lexical slot to the evaluation stack. Walk
            # back through that copy to protect the original definition.
            copied = [slot for slot, (_, _, kind) in enumerate(inputs) if kind == "PUSHLOCAL"]
            if copied != list(range(len(copied))):
                continue
            for slot in reversed(copied):
                use = inputs[slot][0]
                reg = g.code[use].b
                definition = at - 1
                if definition < g.owner[pc] or g.code[definition].a != reg:
                    break
                source = _producer(p, ssa, definition)
                value = ssa.writes[definition].get(reg)
                if (
                    not source
                    or source[0] == "PUSHLOCAL"
                    or value is None
                    or ssa.reads[use].get(reg) != value
                    or ssa.uses.get(value) != [use]
                ):
                    break
                kind, at = source
                users[slot] = use
                inputs[slot] = (definition, reg, kind + "+PUSHLOCAL")
            if any(kind == "PUSHLOCAL" for _, _, kind in inputs):
                continue
        if p.native_pcs and p.native_pcs[pc] == p.native_pcs[at]:
            name += ".sharedPC"
        if op.semantic == "GETTABLE" and p.native_pcs and p.native_pcs[at] in p.import_pcs:
            name += ".import"
        pool_order = False
        if (
            op.semantic in COMPARE
            and not op.modern
            and not p.native_pcs
            and op.b >= op.rk_base
            and len(inputs) == 1
            and at == 0
        ):
            # On register Lua 5.0 through 5.3 a constant on the left of LT can
            # precede the global in the source or be swapped there by the
            # compiler. First use at entry can distinguish their pool order.
            before = g.effects[at].constants
            if before == (0,) and op.b == op.rk_base + 1:
                name += ".globalFirst"
                pool_order = True
            elif before == (1,) and op.b == op.rk_base:
                name += ".constantFirst"
        base = regs[0]
        # Preserve operand order, destination reuse and gaps. Ignore absolute
        # register numbers so independent instances can match within a function.
        defs = ",".join(f"{kind}@{reg - base}" for _, reg, kind in inputs)
        uses = ",".join(str(reg - base) for reg in reads)
        output = str(dest - base) if dest >= 0 else "none"
        key = f"{defs} {name}({uses})->{output}"
        yield Window(
            key,
            pc,
            at,
            last,
            tuple(n for n, _, _ in inputs),
            tuple(r for _, r, _ in inputs),
            tuple(users),
            reads != regs or pool_order,
        )


def copied_values(p: Prototype, ssa: SSA) -> Iterator[Window]:
    """Luau value captures for which an ordinary lexical binding is immutable.

    A later slot reuse, write through any alias, repeated initializer or
    self capture would require a distinct snapshot at closure creation.
    """
    if not p.value_captures:
        return
    from ..luau.lower import IR_TABLE
    from ..opcodes import instructions

    g = ssa.cfg
    writes: dict[int, list[int]] = {}
    captured: dict[int, int] = {}
    for op, effect in zip(g.code, g.effects, strict=True):
        for reg in effect.writes:
            writes.setdefault(reg, []).append(op.pc)
        if op.name == "CLOSURE":
            for reg in effect.reads:
                captured[reg] = captured.get(reg, 0) + 1
    for pc, slots in p.value_captures.items():
        op = g.code[pc]
        child = p.children[op.bx]
        if (
            slots != {0}
            or len(child.upvalues) != 1
            or child.children
            or child.native_id is None
            or g.owner[pc] not in g.idom
        ):
            continue
        reg = g.code[pc + 1].b
        if reg == op.a or captured.get(reg) != 1 or reg not in ssa.reads[pc]:
            continue
        if reg < p.params:
            if reg in writes:
                continue
            origin = "parameter"
        else:
            definitions = writes.get(reg, [])
            if len(definitions) != 1 or g.blocks[0].predecessors:
                continue
            at = definitions[0]
            if g.owner[at] != 0 or at >= pc or ssa.writes[at].get(reg) != ssa.reads[pc][reg]:
                continue
            origin = "local"
        if any(i.name == "SETUPVAL" for i in instructions(child, "5.1", IR_TABLE)):
            continue
        key = "CLOSURE CAPTURE.VAL." + origin
        yield Window(key, pc, pc, pc + 1, (), (), (), False)
