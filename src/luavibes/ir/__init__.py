"""Register and operand effects for each normalized instruction."""

from __future__ import annotations

from dataclasses import dataclass

from ..chunk.prototype import Prototype, Upvalue
from ..errors import ChunkError
from ..opcodes import Instruction
from ..opcodes.tables import BINARY, COMPARE, STACK_COMPARE, TESTS, UNARY


@dataclass(frozen=True, slots=True)
class Effects:
    reads: tuple[int, ...] = ()
    writes: tuple[int, ...] = ()
    constants: tuple[int, ...] = ()
    upvalues: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class WriteEdge:
    """A subset of the instruction's writes that only reach one successor."""

    target: int
    registers: tuple[int, ...]
    kind: str = "taken"
    integer_on_skip: tuple[int, ...] = ()

    def record(self) -> dict[str, object]:
        """Use the one-based destinations of the public views."""
        data: dict[str, object] = dict(
            kind=self.kind, target=self.target + 1, registers=self.registers
        )
        if self.integer_on_skip:
            data["integer_on_skip"] = self.integer_on_skip
        return data


def forprep_modes(p: Prototype, code: list[Instruction]) -> dict[int, str]:
    """Prove Lua 5.4 integer vs floating preparation from straight-line producers."""
    if not code or code[0].version != "5.4" or not any(i.name == "FORPREP" for i in code):
        return {}
    joins = {i.target for i in code if i.target is not None}
    # Tests may skip the following word even if it is not a normal JMP.
    joins.update(i.pc + 2 for i in code if i.name in TESTS)
    facts: dict[int, str] = {}
    known: dict[int, str] = {}
    for i in code:
        if i.pc in joins:
            known.clear()
        if i.name in ("LOADI", "LOADF"):
            known[i.a] = "integer" if i.name == "LOADI" else "float"
        elif i.name == "LOADK" and i.bx < len(p.constants):
            value = p.constants[i.bx]
            known[i.a] = "integer" if type(value) is int else "float"
        elif i.name == "MOVE":
            known[i.a] = known.get(i.b, "unknown")
        else:
            if i.name == "FORPREP":
                # The limit is converted separately. Only the initial
                # value and the step select the integer fast path.
                types = {known.get(i.a), known.get(i.a + 2)}
                if types == {"integer"}:
                    facts[i.pc] = "integer"
                elif "float" in types:
                    facts[i.pc] = "float"
            known.clear()
    return facts


def write_edge(p: Prototype, i: Instruction, mode: str | None = None) -> WriteEdge | None:
    """Conditional assignments in the register machine, in zero-based PCs."""
    if p.stack_version or p.loop_layout:
        return None
    a = i.a
    if i.test_copy:
        return WriteEdge(i.pc + 1, (a,), "execute-next")
    if p.native_pcs:
        return None
    if i.name == "TFORLOOP":
        if i.version == "5.1":
            # The iterator always returns values. Only the continuing path
            # copies its first result into the control register.
            return WriteEdge(i.pc + 1, (a + 2,), "execute-next")
        if i.target is not None and i.version in ("5.2", "5.3", "5.4"):
            return WriteEdge(i.target, (a + 2 if i.version == "5.4" else a,))
    if i.name == "FORLOOP" and i.target is not None:
        if i.version == "5.0":
            # Limit and step coercions precede the test.
            return WriteEdge(i.target, (a,))
        if i.version == "5.4":
            return WriteEdge(i.target, (a, a + 1, a + 3))
        return WriteEdge(i.target, (a, a + (2 if i.version == "5.5" else 3)))
    if i.name == "FORPREP" and i.modern:
        # An empty loop skips initialization. In 5.4 the integer path can
        # still initialize A+3 before the empty-range check.
        slots = (a, a + 1, a + 2)
        if i.version == "5.4" and mode == "integer":
            return WriteEdge(i.pc + 1, (a + 1,), "fallthrough")
        if i.version == "5.4" and mode == "float":
            return WriteEdge(i.pc + 1, (*slots, a + 3), "fallthrough")
        maybe = (a + 3,) if i.version == "5.4" and mode is None else ()
        return WriteEdge(i.pc + 1, slots, "fallthrough", maybe)
    return None


def c_tail_results(p: Prototype, i: Instruction) -> range | None:
    """Slots filled if a C callee resumes this frame. None means no continuation."""
    if (
        i.name != "TAILCALL"
        or i.version > "5.3"
        or p.native_pcs
        or p.stack_version
        or i.pc + 1 >= len(p.code)
    ):
        return None
    # Lua 5.0 shares CALL's result adjustment. The later VMs always request
    # an open set of results from a C tail callee, regardless of field C.
    stop = min(p.stack, i.a + i.c - 1) if i.version == "5.0" and i.c else p.stack
    return range(i.a, stop)


def captures(p: Prototype, code: list[Instruction], i: Instruction) -> list[Upvalue]:
    if i.bx >= len(p.children):
        raise ChunkError(f"pc {i.pc + 1}: invalid child reference {i.bx}")
    upvalues = p.children[i.bx].upvalues
    if i.version > "5.1":
        return upvalues
    bindings = code[i.pc + 1 : i.pc + 1 + len(upvalues)]
    if len(bindings) != len(upvalues) or any(b.name not in ("MOVE", "GETUPVAL") for b in bindings):
        raise ChunkError(f"pc {i.pc + 1}: missing Lua {i.version} capture bindings")
    return [
        Upvalue(b.name == "MOVE", b.b, name=u.name) for b, u in zip(bindings, upvalues, strict=True)
    ]


def effects(
    p: Prototype, code: list[Instruction], i: Instruction, *, prep_mode: str | None = None
) -> Effects:
    n, a, b, c = i.name, i.a, i.b, i.c
    reads: list[int] = []
    writes: list[int] = []
    const: list[int] = []
    uv: list[int] = []

    def rk(index: int, is_constant: bool = False) -> None:
        if not i.modern and index >= i.rk_base:
            const.append(index - i.rk_base)
        elif is_constant:
            const.append(index)
        else:
            reads.append(index)

    def span(start: int, count: int) -> range:
        return range(start, start + count if count >= 0 else p.stack)

    if n == "MOVE" or n in UNARY:
        reads.append(b)
        writes.append(a)
    elif n == "LOADNIL":
        writes.extend(range(a, b + 1 if i.version <= "5.1" else a + b + 1))
    elif n.startswith("LOAD") or n in ("LFALSESKIP", "NEWTABLE", "CLOSURE"):
        writes.append(a)
        if n == "LOADK":
            const.append(i.bx)
        if n == "LOADKX" and i.pc + 1 < len(code):
            const.append(code[i.pc + 1].ax)
        if n == "CLOSURE":
            for u in captures(p, code, i):
                if u.index is not None:
                    (reads if u.instack else uv).append(u.index)
    elif n in ("GETGLOBAL", "SETGLOBAL"):
        const.append(i.bx)
        (reads if n == "SETGLOBAL" else writes).append(a)
    elif n in ("GETUPVAL", "SETUPVAL"):
        uv.append(b)
        (reads if n == "SETUPVAL" else writes).append(a)
    elif n in ("GETTABLE", "GETTABUP", "GETFIELD", "GETI", "SELF", "GETVARG"):
        writes.append(a)
        if n == "SELF":
            writes.append(a + 1)
        (uv if n == "GETTABUP" else reads).append(b)
        if n != "GETI":
            rk(
                c,
                i.modern
                and (
                    n in ("GETFIELD", "GETTABUP")
                    or (n == "SELF" and (i.k == 1 or i.version == "5.5"))
                ),
            )
    elif n in ("SETTABLE", "SETTABUP", "SETFIELD", "SETI"):
        (uv if n == "SETTABUP" else reads).append(a)
        if n != "SETI":
            rk(b, i.modern and n in ("SETFIELD", "SETTABUP"))
        rk(c, bool(i.k))
    elif i.semantic in BINARY or n in STACK_COMPARE:
        writes.append(a)
        rk(b)
        if n not in ("ADDI", "SHLI", "SHRI"):
            rk(c, n.endswith("K"))
    elif n == "CONCAT":
        reads.extend(range(a, a + b) if i.modern else range(b, c + 1))
        writes.append(a)
    elif n in ("MMBIN", "MMBINI", "MMBINK"):
        # The fallback stores its result into the preceding operation's
        # destination. The SSA graph folds the two into a single definition.
        if i.pc and code[i.pc - 1].semantic in BINARY:
            writes.append(code[i.pc - 1].a)
        reads.append(a)
        if n != "MMBINI":
            rk(b, n == "MMBINK")
    elif i.semantic in COMPARE:
        if i.modern:
            reads.append(a)
            if not n.endswith("I"):
                rk(b, n == "EQK")
        else:
            rk(b)
            rk(c)
    elif i.test_copy:
        reads.append(b)
        writes.append(a)
    elif n in ("TEST", "TBC", "ERRNNIL"):
        reads.append(a)
        if n == "ERRNNIL" and i.bx:
            const.append(i.bx - 1)
    elif n in ("CALL", "TAILCALL"):
        reads.append(a)
        reads.extend(span(a + 1 + p.call_gap, b - 1))
        if n == "CALL":
            writes.extend(span(a, c - 1))
    elif n == "VARARG":
        if i.k:
            reads.append(b)
        writes.extend(span(a, i.count - 1))
    elif n == "RETURN":
        reads.extend(span(a, b - 1))
    elif n == "RETURN1":
        reads.append(a)
    elif p.loop_layout and n in ("FORPREP", "FORLOOP"):
        index, limit, step, var = p.loop_layout
        reads.extend((a + index, a + limit, a + step))
        writes.append(a + var)
    elif i.version == "5.0" and n == "FORLOOP":
        reads.extend(span(a, 3))
        # Lua 5.0 coerces the limit and step in place on the loop opcode.
        writes.extend(span(a, 3))
    elif i.version == "5.0" and n == "TFORPREP":
        reads.extend((a, a + 1, a + 2))
        writes.extend((a, a + 1))
    elif i.version == "5.0" and n == "TFORLOOP":
        reads.extend((a, a + 1, a + 2))
        writes.extend(span(a + 2, c + 1))
    elif n in ("FORPREP", "FORLOOP"):
        reads.extend(span(a, 3))
        # FORPREP may coerce all three operands in place. Lua 5.4 also
        # initializes a separate visible index. Lua 5.5 reuses the third
        # slot for that index and keeps the step in A+1 across iterations.
        if n == "FORPREP" and i.version == "5.4" and prep_mode == "integer":
            # No coercions. Only the limit becomes a counter, while the
            # visible index is initialized even if the loop is skipped.
            writes.extend((a + 1, a + 3))
        elif n == "FORPREP" and not p.stack_version and p.loop_layout is None:
            writes.extend(span(a, 4 if i.version == "5.4" else 3))
        else:
            writes.append(a)
            if i.version == "5.4":
                writes.append(a + 1)
            if n == "FORLOOP" or i.modern:
                writes.append(a + (2 if i.version == "5.5" else 3))
    elif n == "TFORPREP":
        reads.append(a + 3)
        if i.version == "5.5":
            reads.append(a + 2)
            writes.extend([a + 2, a + 3])
    elif n == "TFORLOOP" and p.stack_version == "4.0":
        # The native protocol consumes the table and yields key and value.
        reads.append(a)
        writes.extend((a + 1, a + 2))
    elif n == "TFORCALL" or (n == "TFORLOOP" and i.version == "5.1"):
        reads.extend([a, a + 1, a + (3 if i.version == "5.5" else 2)])
        writes.extend(span(a + (4 if i.version == "5.4" else 3), c))
        if i.version == "5.1":
            writes.append(a + 2)
    elif n == "TFORLOOP":
        reads.append(a + {"5.4": 4, "5.5": 3}.get(i.version, 1))
        if i.version != "5.5":
            writes.append(a + (2 if i.modern else 0))
    elif i.version == "5.0" and n in ("SETLIST", "SETLISTO"):
        reads.append(a)
        reads.extend(span(a + 1, (i.bx & 31) + 1 if n == "SETLIST" else -1))
    elif n == "SETLIST":
        const.extend(p.map_keys.get(i.pc, ()))
        reads.append(a)
        reads.extend(span(p.list_starts.get(i.pc, a + 1), b or -1))
    return Effects(tuple(dict.fromkeys(reads)), tuple(writes), tuple(const), tuple(uv))


def delayed_lookup(p: Prototype, code: list[Instruction], pc: int, base: int) -> bool:
    """A normalized Luau lookup can occur after open arguments are evaluated."""

    def key_load(at: int) -> bool:
        if not 0 <= at < len(code) - 1 or not p.native_pcs:
            return False
        load, lookup = code[at : at + 2]
        return (
            load.name == "LOADK"
            and lookup.name in ("SELF", "GETTABLE")
            and lookup.c == load.a
            and p.native_pcs[at] == p.native_pcs[at + 1]
        )

    # A key beyond the RK range uses a temporary from the same native
    # instruction. The temporary cannot overlap any native open value.
    i = code[pc]
    if key_load(pc):
        return True
    return (
        i.name in ("GETGLOBAL", "GETTABLE", "GETUPVAL", "MOVE", "SELF")
        and i.a + int(i.name == "SELF") < base
        and (i.name not in ("GETTABLE", "SELF", "MOVE") or i.b < base)
        and (i.name not in ("GETTABLE", "SELF") or not base <= i.c < 256 or key_load(pc - 1))
    )


def list_width_55(base: int) -> int:
    """Lua 5.5 maxtostore after reserving the table's own slot."""
    free = 255 - (base + 1)
    return free // 5 if free >= 160 else 10 if free >= 80 else 1


def list_offset(p: Prototype, code: list[Instruction], i: Instruction) -> tuple[int, int]:
    """Number of preceding list slots and final word of a SETLIST flush."""
    if i.version == "5.0":
        return i.bx & ~31, i.pc
    offset, last = i.c, i.pc
    if i.modern:
        if i.k:
            last += 1
            offset += code[last].ax << (10 if i.version == "5.5" else 8)
    else:
        if not offset:
            last += 1
            offset = code[last].word if i.version == "5.1" else code[last].ax
        offset = (offset - 1) * 50
    return p.list_offsets.get(i.pc, offset), last


def extension(i: Instruction) -> str | None:
    if (
        i.name == "LOADKX"
        or (i.name == "NEWTABLE" and i.modern)
        or (i.name == "SETLIST" and i.version != "5.0" and (i.k if i.modern else i.c == 0))
    ):
        return "DATA" if i.version == "5.1" else "EXTRAARG"
    return None


def owners(p: Prototype, code: list[Instruction]) -> dict[int, int]:
    """Associate operand words with their instruction, using zero-based PCs."""
    result: dict[int, int] = {}
    for i in code:
        pc = i.pc
        if i.name == "CLOSURE" and i.version <= "5.1" and i.bx < len(p.children):
            size = len(p.children[i.bx].upvalues)
            bindings = code[pc + 1 : pc + 1 + size]
            if len(bindings) == size and all(b.name in ("MOVE", "GETUPVAL") for b in bindings):
                result.update((b.pc, pc) for b in bindings)
        elif pc + 1 < len(code) and extension(i) == code[pc + 1].name:
            result[pc + 1] = pc
    return result


def check_owners(code: list[Instruction], owned: dict[int, int]) -> None:
    """Operand data cannot be an instruction or a branch destination."""
    for i in code:
        if i.name in ("EXTRAARG", "DATA") and i.pc not in owned:
            # Preserve lossless assembly of unknown custom operations.
            if not i.pc or code[i.pc - 1].known:
                raise ChunkError(f"pc {i.pc + 1}: unexpected {i.name}")
        if i.target is not None and i.target in owned:
            raise ChunkError(f"pc {i.pc + 1}: branch targets operand word {i.target + 1}")


def check(p: Prototype, code: list[Instruction], i: Instruction, e: Effects) -> None:
    def invalid(message: str) -> None:
        raise ChunkError(f"pc {i.pc + 1} {i.name}: {message}")

    for values, length, kind in (
        (e.constants, len(p.constants), "constant"),
        (e.upvalues, len(p.upvalues), "upvalue"),
        (e.reads + e.writes, p.stack, "register"),
    ):
        for value in values:
            if not 0 <= value < length:
                invalid(f"invalid {kind} reference {value}")
    if i.target is not None and not 0 <= i.target < len(code):
        invalid(f"branch target {i.target + 1} outside function")
    if expected := extension(i):
        if i.pc + 1 >= len(code) or code[i.pc + 1].name != expected:
            invalid(f"missing {expected}")
