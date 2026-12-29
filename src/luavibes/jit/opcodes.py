"""LuaJIT AD/ABC instruction layouts, references and stock ordinals."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..chunk.prototype import Chunk
from ..errors import ChunkError
from .reader import CData, Child, JitPrototype, Table

# Names are ordered by wire number. V1 lacks the type tests and raw table operations.
_V2 = """ISLT ISGE ISLE ISGT ISEQV ISNEV ISEQS ISNES ISEQN ISNEN ISEQP ISNEP
    ISTC ISFC IST ISF ISTYPE ISNUM MOV NOT UNM LEN
    ADDVN SUBVN MULVN DIVVN MODVN ADDNV SUBNV MULNV DIVNV MODNV
    ADDVV SUBVV MULVV DIVVV MODVV POW CAT KSTR KCDATA KSHORT KNUM KPRI KNIL
    UGET USETV USETS USETN USETP UCLO FNEW TNEW TDUP GGET GSET
    TGETV TGETS TGETB TGETR TSETV TSETS TSETB TSETM TSETR
    CALLM CALL CALLMT CALLT ITERC ITERN VARG ISNEXT RETM RET RET0 RET1
    FORI JFORI FORL IFORL JFORL ITERL IITERL JITERL LOOP ILOOP JLOOP JMP""".split()
_V1 = [n for n in _V2 if n not in {"ISTYPE", "ISNUM", "TGETR", "TSETR"}]
BIT_NAMES = "BNOT BAND BOR BXOR BSHL BSHR BSAR".split()
NAMES = {"LuaJIT 2.0": _V1, "LuaJIT 2.1": _V2 + BIT_NAMES}
OBJECTS = {"str": bytes, "func": Child, "tab": Table, "cdata": CData}
PRIMITIVES = (None, False, True)


def modes(name: str) -> tuple[str, str, str]:
    if name in ("ISLT", "ISLE", "ISGT", "ISGE", "ISEQV", "ISNEV"):
        return "var", "", "var"
    if name.startswith(("ISEQ", "ISNE")) and name != "ISNEXT":
        return "var", "", {"P": "pri", "N": "num", "S": "str"}[name[-1]]
    if name.startswith("USET"):
        return "uv", "", {"P": "pri", "N": "num", "S": "str", "V": "var"}[name[-1]]
    if name in ("IST", "ISF"):
        return "", "", "var"
    if name in ("ISTYPE", "ISNUM"):
        return "var", "", "lit"
    if name in ("ISTC", "ISFC", "MOV", "NOT", "UNM", "LEN", "BNOT"):
        return "dst", "", "var"
    if name.endswith(("VN", "NV")):
        return "dst", "var", "num"
    if name.endswith("VV") or name in ("POW", *BIT_NAMES):
        return "dst", "var", "var"
    if name == "CAT":
        return "dst", "rbase", "rbase"
    if name == "KNIL":
        return "base", "", "base"
    if name == "GSET":
        return "var", "", "str"
    if name in ("KSTR", "KCDATA", "KSHORT", "KNUM", "KPRI", "UGET", "FNEW", "TNEW", "TDUP", "GGET"):
        return (
            "dst",
            "",
            {
                "KSTR": "str",
                "KCDATA": "cdata",
                "KSHORT": "lits",
                "KNUM": "num",
                "KPRI": "pri",
                "UGET": "uv",
                "FNEW": "func",
                "TNEW": "lit",
                "TDUP": "tab",
                "GGET": "str",
            }[name],
        )
    if name == "TSETM":
        return "base", "", "num"
    if name.startswith(("TGET", "TSET")):
        return (
            "dst" if name.startswith("TGET") else "var",
            "var",
            {"S": "str", "B": "lit"}.get(name[-1], "var"),
        )
    if name in ("CALL", "CALLM", "ITERC", "ITERN", "VARG"):
        return "base", "lit", "lit"
    if name in ("CALLT", "CALLMT", "RETM", "JFORL", "JITERL"):
        return "base", "", "lit"
    if name in ("RET", "RET0", "RET1", "JLOOP"):
        return "rbase", "", "lit"
    if name in ("JMP", "UCLO", "LOOP", "ILOOP"):
        return "rbase", "", "jump"
    if name in ("ISNEXT", "FORI", "JFORI", "FORL", "IFORL", "ITERL", "IITERL"):
        return "base", "", "jump"
    return "", "", ""


@dataclass(frozen=True, slots=True)
class Op:
    pc: int
    word: int
    name: str
    modes: tuple[str, str, str]

    @property
    def a(self) -> int:
        return (self.word >> 8) & 255

    @property
    def b(self) -> int:
        return self.word >> 24

    @property
    def c(self) -> int:
        return (self.word >> 16) & 255

    @property
    def d(self) -> int:
        return self.word >> 16

    @property
    def arg(self) -> int:
        return self.c if self.modes[1] else self.d

    @property
    def target(self) -> int | None:
        if self.modes[2] == "jump":
            return self.pc + 1 + self.d - 32768
        return None

    def operands(self) -> str:
        if not self.modes[2]:
            return f"0x{self.word:08x}"
        values = [str(self.a)] if self.modes[0] else []
        if self.modes[1]:
            values.append(str(self.b))
        if self.target is not None:
            values.append(f"=> {self.target + 1:04d}")
        elif self.modes[2] == "lits" and self.d >= 32768:
            values.append(str(self.d - 65536))
        else:
            values.append(str(self.arg))
        return " ".join(values)


def decode(p: JitPrototype, version: str) -> Iterator[Op]:
    names = NAMES[version]
    for pc, word in enumerate(p.code):
        number = word & 255
        name = names[number] if number < len(names) else f"UNKNOWN_{number}"
        yield Op(pc, word, name, modes(name))


def tnew_sizes(operand: int) -> tuple[int, int]:
    """Decode the VM's initial array capacity (including zero) and hash bits."""
    array = operand & 0x7FF
    # The largest 11-bit code is a sentinel for 2,048 positive slots.
    return (0x801 if array == 0x7FF else array), operand >> 11


def check(p: JitPrototype, op: Op) -> None:
    def fail(what: str) -> None:
        raise ChunkError(f"pc {op.pc + 1} {op.name}: invalid {what}")

    for kind, index in zip(op.modes, (op.a, op.b, op.arg), strict=True):
        if kind in ("dst", "var") and index >= p.stack:
            fail(f"register {index}")
        if kind in ("base", "rbase") and index > p.stack:
            fail(f"base {index}")
        if kind == "num" and index >= len(p.constants):
            fail(f"numeric constant {index}")
        if kind == "pri" and index >= 3:
            fail(f"primitive {index}")
        if kind == "uv" and index >= len(p.upvalues):
            fail(f"upvalue {index}")
        if kind in OBJECTS and (
            index >= len(p.objects) or not isinstance(p.objects[index], OBJECTS[kind])
        ):
            fail(f"{kind} constant {index}")
    if op.name == "TSETM":
        value = p.constants[op.d]
        if not isinstance(value, (float, int)) or not 2**52 < value < 2**53:
            fail("extended table index")
    if op.target is not None and not 0 <= op.target < len(p.code):
        fail("jump target")


def validate(chunk: Chunk) -> None:
    for _, p in chunk.main.walk():
        if not isinstance(p, JitPrototype):
            raise ChunkError("expected LuaJIT prototype")
        for op in decode(p, chunk.version):
            check(p, op)
