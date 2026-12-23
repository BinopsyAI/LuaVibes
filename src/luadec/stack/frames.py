"""Stack operands and data-flow joins for the historical instruction sets."""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import ReconstructionError
from .model import Row, StackPrototype

# Source-level arithmetic and comparison names for both opcode families.
_ARITH = {"ADD", "SUB", "MULT", "DIV", "POW", "MINUS", "NOT", "CONC"}
CMP = {"EQ", "NE", "LT", "LE", "GT", "GE"}
_MARKERS = {"SETLINE", "CHECKSTACK", "NOP", "STACK", "ARGS", "VARARGS", "LONGARG"}


@dataclass(frozen=True, slots=True)
class Op:
    """A common spelling and argument order, independent of operand width."""

    name: str
    a: int = 0
    b: int = 0


def operation(version: str, r: Row) -> Op:
    name = r.semantic or r.name
    a = (
        r.implicit
        if r.implicit is not None
        else int(r.args[0])
        if r.args and name != "PUSHFLOAT"
        else 0
    )
    b = int(r.args[1]) if len(r.args) > 1 else 0
    if name in _MARKERS:
        return Op("NOP")
    if name in ("ENDCODE", "END"):
        return Op("END")
    if name in ("RETCODE", "RETCODE0", "RETURN"):
        return Op("RETURN", a)
    if name in ("PUSHFUNCTION", "CLOSURE") or r.child is not None:
        if r.child is None:
            raise ReconstructionError("missing stack closure prototype")
        return Op("CLOSURE", r.child, r.captures or 0)
    if name == "PUSHNIL":
        return Op("NIL", 1 if version < "3.1" else a + 1 if version < "4" else a)
    if name == "POP":
        return Op("POP", 1 if version < "3.1" else a + int(version == "3.1"))
    if name in ("ADJUST", "ADJUST0"):
        return Op("ADJUST", a)
    if name in ("PUSH0", "PUSH1", "PUSH2"):
        return Op("NUMBER", int(name[-1]))
    if name in ("PUSHBYTE", "PUSHWORD", "PUSHINT", "PUSHNUMBER", "PUSHNUMBERNEG"):
        return Op("NUMBER", -a if name == "PUSHNUMBERNEG" else a)
    if name in ("PUSHCONSTANT", "PUSHSTRING", "PUSHFLOAT", "PUSHNUM", "PUSHNEGNUM"):
        return Op("CONSTANT")
    if name in ("PUSHGLOBAL", "GETGLOBAL"):
        return Op("GLOBAL")
    if name in ("STOREGLOBAL", "SETGLOBAL"):
        return Op("SETGLOBAL")
    if name.startswith(("GETLOCAL", "PUSHLOCAL")):
        return Op("LOCAL", a)
    if name.startswith(("SETLOCAL", "STORELOCAL")):
        return Op("SETLOCAL", a)
    if name == "PUSHUPVALUE":
        return Op("UPVALUE", a)
    if name in ("PUSHINDEXED", "GETTABLE"):
        return Op("GETTABLE")
    if name in ("CREATEARRAY", "CREATETABLE"):
        return Op("TABLE", a)
    if name in ("SETTABLE0", "SETTABLEPOP", "STOREINDEXED0"):
        return Op("STORE", 3, 3)
    if name in ("SETTABLE", "STOREINDEXED"):
        return Op("STORE", a, b) if version == "4.0" else Op("STORE", a + 3, 1)
    if name in ("SETLIST", "SETLIST0", "STORELIST", "STORELIST0"):
        if name.endswith("0"):
            a, b = 0, a
        # 4.0 caps the block at MAXSTACK/4, i.e. 250//4 words.
        width = 40 if version < "3.1" else 62 if version == "4.0" else 64
        return Op("LIST", a * width, b)
    if name in ("SETMAP", "STOREMAP"):
        return Op("MAP", a + int(version in ("3.1", "3.2")))
    if name == "STORERECORD":
        return Op("RECORD", a)
    if name in ("UPJMP", "JMP"):
        return Op("JMP")
    if name in (
        "JMPT",
        "JMPF",
        "JMPONT",
        "JMPONF",
        "ONTJMP",
        "ONFJMP",
        "IFFJMP",
        "IFTUPJMP",
        "IFFUPJMP",
    ):
        # In 2.4 through 3.0 the following explicit POP removes a
        # non-retained value. In 3.1+ the test itself does the pop.
        if version < "3.1" and name in ("ONTJMP", "ONFJMP"):
            return Op("PEEK", int(name == "ONTJMP"))
        return Op("TEST", int(name in ("JMPT", "JMPONT", "ONTJMP", "IFTUPJMP")), int("ON" in name))
    if name.startswith("JMP") and name[3:] in CMP:
        return Op(name[3:], 1)
    if name in ("EQOP", "NEQOP", "LTOP", "GTOP", "LEOP", "GEOP"):
        return Op(name[:2])
    if name.removesuffix("OP") in _ARITH:
        return Op(name.removesuffix("OP"))
    if name in ("CALL", "TAILCALL", "CALLFUNC", "CALLFUNC0", "CALLFUNC1"):
        # CALL uses a result and argument count in 3.x, the opposite in
        # earlier versions. 4.0 specifies a fixed stack base and uses top.
        if name == "TAILCALL":
            return Op("TAIL", a, b) if version == "4.0" else Op("TAIL", -b - 1, a)
        if version == "4.0":
            return Op("CALL", a, b)
        if name in ("CALLFUNC0", "CALLFUNC1"):
            return Op("CALL", -a - 1, int(name[-1]))
        if version < "3.1":
            return Op("CALL", -a - 1, b)
        return Op("CALL", -b - 1, a)
    return Op(name, a, b)


@dataclass(frozen=True, slots=True)
class Frame:
    # If open, top is the start of a variable-length call result.
    top: int
    open: bool = False


@dataclass(frozen=True, slots=True)
class Step:
    op: Op
    before: Frame
    after: Frame | None
    taken: Frame | None = None


def step(op: Op, frame: Frame) -> Step:
    n, a, b = op.name, op.a, op.b
    t = frame.top
    out = t
    taken = None
    if n == "NOP":
        return Step(op, frame, frame)
    if frame.open and n not in ("CALL", "TAIL", "RETURN"):
        raise ReconstructionError("unconsumed open stack results")
    if n in ("RETURN", "END"):
        if n == "RETURN" and a > t:
            raise ReconstructionError("invalid stack return base")
        return Step(op, frame, None)
    if n in ("CALL", "TAIL"):
        base = t + a if a < 0 else a
        if not 0 <= base < t or (n == "TAIL" and b > base):
            raise ReconstructionError("invalid stack call base")
        return Step(
            Op(n, base, b),
            frame,
            None if n == "TAIL" else Frame(base if b == 255 else base + b, b == 255),
        )
    if n in ("NUMBER", "CONSTANT", "GLOBAL", "LOCAL", "UPVALUE", "TABLE", "PUSHSELF"):
        out += 1
    elif n == "CLOSURE":
        out += 1 - b
    elif n == "NIL":
        out += a
    elif n == "POP":
        out -= a
    elif n == "ADJUST":
        out = a
    elif n in ("GETDOTTED", "GETINDEXED", "ADDI", "MINUS", "NOT"):
        pass
    elif n in ("SETLOCAL", "SETGLOBAL", "GETTABLE", "ADD", "SUB", "MULT", "DIV", "POW", "CONC"):
        out -= 1
    elif n == "STORE":
        out -= b
    elif n == "LIST":
        out -= b
    elif n == "MAP":
        out -= 2 * a
    elif n == "RECORD":
        out -= a
    elif n == "CONCAT":
        out += 1 - a
    elif n in CMP:
        out -= 1 + a
        if a:
            taken = Frame(out)
    elif n == "PEEK":
        taken = frame
    elif n == "TEST":
        out -= 1
        taken = Frame(out + b)
    elif n in ("JMP", "PUSHNILJMP"):
        return Step(op, frame, None, Frame(t + int(n == "PUSHNILJMP")))
    elif n in ("FORPREP", "LFORPREP"):
        out += 2 if n == "LFORPREP" else 0
        taken = Frame(out - 3)
    elif n in ("FORLOOP", "LFORLOOP"):
        out -= 3
        taken = frame
    else:
        raise ReconstructionError(f"unsupported stack operation {n}")
    return Step(op, frame, Frame(out), taken)


def frames(p: StackPrototype, version: str) -> list[Step | None]:
    """Propagate height on each edge, including conditional pops and empty loops."""
    states: list[Step | None] = [None] * len(p.rows)
    todo = [(0, Frame(p.params + int(bool(p.flags))))]
    while todo:
        pc, frame = todo.pop()
        if not 0 <= pc < len(states):
            raise ReconstructionError("stack control flow leaves the function")
        if frame.top < 0:
            raise ReconstructionError(f"pc {pc + 1}: stack underflow")
        prev = states[pc]
        if prev is not None:
            if prev.before != frame:
                raise ReconstructionError(f"pc {pc + 1}: inconsistent stack heights at branch join")
            continue
        row = p.rows[pc]
        try:
            current = step(operation(version, row), frame)
        except ReconstructionError as exc:
            raise ReconstructionError(f"pc {pc + 1}: {exc}") from exc
        states[pc] = current
        if current.after is not None:
            todo.append((pc + 1, current.after))
        if current.taken is not None:
            if row.target is None:
                raise ReconstructionError(f"pc {pc + 1}: missing stack branch target")
            todo.append((row.target, current.taken))
    return states
