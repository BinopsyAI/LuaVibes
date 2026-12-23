"""Instruction decoding, including variant fields and 5.1 inline data words."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..chunk.prototype import Prototype
from ..errors import LuaError
from .tables import BINARY, COMPARE, LOOPS, NAMES, STACK_COMPARE, TABLES, UNARY, OpcodeTable

__all__ = ["TABLES", "Instruction", "OpcodeTable", "decode", "instructions"]


@dataclass(frozen=True, slots=True)
class Instruction:
    pc: int
    word: int
    opcode: int
    name: str
    mode: str
    a: int
    b: int
    c: int
    k: int
    bx: int
    sbx: int
    ax: int
    sj: int
    version: str

    @property
    def sb(self) -> int:
        return self.b - 127

    @property
    def sc(self) -> int:
        return self.c - 127

    @property
    def modern(self) -> bool:
        return self.version >= "5.4"

    @property
    def semantic(self) -> str:
        n = self.name
        if n.endswith(("K", "I")) and (n[:-1] in BINARY or n[:-1] in COMPARE):
            return n[:-1]
        if n in ("LOADFALSE", "LFALSESKIP", "LOADTRUE"):
            return "LOADBOOL"
        if n in ("LOADI", "LOADF", "LOADKX"):
            return "LOADK"
        if n in ("RETURN0", "RETURN1"):
            return "RETURN"
        if n in ("GETI", "GETFIELD", "GETVARG"):
            return "GETTABLE"
        if n in ("SETI", "SETFIELD"):
            return "SETTABLE"
        return n

    @property
    def target(self) -> int | None:
        """Zero-based branch destination in the instruction stream."""
        if self.name == "JMP":
            return self.pc + 1 + (self.sj if self.modern else self.sbx)
        if self.name in LOOPS and self.mode != "ABC":
            if not self.modern:
                return self.pc + 1 + self.sbx
            if self.name.endswith("LOOP"):
                return self.pc + 1 - self.bx
            return self.pc + 1 + self.bx + (self.name == "FORPREP")
        if self.name == "LFALSESKIP" or (self.name == "LOADBOOL" and self.c):
            return self.pc + 2
        return None

    @property
    def known(self) -> bool:
        return (
            self.name in NAMES[self.version]
            or self.name == "DATA"
            or self.name in STACK_COMPARE
            or self.name in BINARY
            or self.name in UNARY
        )

    @property
    def rk_base(self) -> int:
        """First RK constant operand in the pre-5.4 layouts."""
        return 250 if self.version == "5.0" else 256

    @property
    def test_copy(self) -> bool:
        return self.name == "TESTSET" or (
            self.version == "5.0" and self.name == "TEST" and self.a != self.b
        )

    @property
    def count(self) -> int:
        """Encoded number of result slots plus one, with zero denoting open results."""
        return self.b if self.name == "VARARG" and not self.modern else self.c


def decode(word: int, pc: int, table: OpcodeTable, *, data: bool = False) -> Instruction:
    opcode = word & ((1 << table.opbits) - 1)
    name, mode = table.entries.get(opcode, (f"UNKNOWN_{opcode}", "raw"))
    if data:
        name, mode = "DATA", "raw"
    ax = word >> table.opbits
    if table.version == "5.0":
        # C is next to the opcode. A occupies the most significant bits.
        a = ax >> (table.bbits + table.cbits)
        bx = ax & ((1 << (table.bbits + table.cbits)) - 1)
    else:
        a = ax & ((1 << table.abits) - 1)
        bx = ax >> table.abits
    k = bx & 1 if table.has_k else 0
    if mode == "vABC":
        b, c = (bx >> 1) & 63, bx >> 7
    elif table.has_k:
        b, c = (bx >> 1) & ((1 << table.bbits) - 1), bx >> (table.bbits + 1)
    else:
        b, c = bx >> table.cbits, bx & ((1 << table.cbits) - 1)
    sbx = bx - ((1 << (31 - table.opbits - table.abits)) - 1)
    sj = ax - ((1 << (31 - table.opbits)) - 1)
    return Instruction(pc, word, opcode, name, mode, a, b, c, k, bx, sbx, ax, sj, table.version)


def instructions(
    p: Prototype, version: str, table: OpcodeTable | None = None
) -> Iterator[Instruction]:
    table = table or TABLES[version]
    if table.version != version:
        raise LuaError(f"opcode table for Lua {table.version} cannot decode Lua {version}")
    data = False
    for pc, word in enumerate(p.code):
        ins = decode(word, pc, table, data=data)
        yield ins
        data = version == "5.1" and ins.name == "SETLIST" and ins.c == 0
