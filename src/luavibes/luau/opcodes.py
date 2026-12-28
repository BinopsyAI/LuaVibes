"""Luau instruction words including the versioned ordinal reuse and AUX data."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from ..errors import ChunkError
from ..ir import Effects
from . import LuauPrototype
from .reader import import_indices

NAMES = """NOP BREAK LOADNIL LOADB LOADN LOADK MOVE GETGLOBAL SETGLOBAL GETUPVAL SETUPVAL
CLOSEUPVALS GETIMPORT GETTABLE SETTABLE GETTABLEKS SETTABLEKS GETTABLEN SETTABLEN
NEWCLOSURE NAMECALL CALL RETURN JUMP JUMPBACK JUMPIF JUMPIFNOT JUMPIFEQ JUMPIFLE JUMPIFLT
JUMPIFNOTEQ JUMPIFNOTLE JUMPIFNOTLT ADD SUB MUL DIV MOD POW ADDK SUBK MULK DIVK MODK
POWK AND OR ANDK ORK CONCAT NOT MINUS LENGTH NEWTABLE DUPTABLE SETLIST FORNPREP
FORNLOOP FORGLOOP FORGPREP_INEXT FASTCALL3 FORGPREP_NEXT NATIVECALL GETVARARGS
DUPCLOSURE PREPVARARGS LOADKX JUMPX FASTCALL COVERAGE CAPTURE SUBRK DIVRK FASTCALL1
FASTCALL2 FASTCALL2K FORGPREP JUMPXEQKNIL JUMPXEQKB JUMPXEQKN JUMPXEQKS IDIV IDIVK
GETUDATAKS SETUDATAKS NAMECALLUDATA NEWCLASSMEMBER CALLFB CMPPROTO FASTPCALL
NEWCLASS CONSTRUCT FINCONSTRUCT GETPRIVATEFIELD SETPRIVATEFIELD""".split()

_COMPARE = set("JUMPIFEQ JUMPIFLE JUMPIFLT JUMPIFNOTEQ JUMPIFNOTLE JUMPIFNOTLT".split())
_JUMP_K = {"JUMPIFEQK", "JUMPIFNOTEQK", "JUMPXEQKNIL", "JUMPXEQKB", "JUMPXEQKN", "JUMPXEQKS"}
_JUMP_D = (
    _COMPARE
    | _JUMP_K
    | set(
        """JUMP JUMPBACK JUMPIF JUMPIFNOT FORNPREP FORNLOOP FORGPREP
FORGLOOP FORGPREP_INEXT FORGPREP_NEXT FORGLOOP_INEXT FORGLOOP_NEXT CMPPROTO""".split()
    )
)
_UNCONDITIONAL = {"JUMP", "JUMPBACK", "JUMPX", "FORGPREP", "FORGPREP_INEXT", "FORGPREP_NEXT"}
_KEYS = {"GETGLOBAL", "SETGLOBAL", "GETTABLEKS", "SETTABLEKS", "NAMECALL"}
_UDATA = {"GETUDATAKS", "SETUDATAKS", "NAMECALLUDATA"}
AUX = (
    _COMPARE
    | _JUMP_K
    | _KEYS
    | _UDATA
    | set(
        """GETIMPORT NEWTABLE SETLIST FORGLOOP LOADKX
FASTCALL2 FASTCALL2K FASTCALL3 NEWCLASSMEMBER CALLFB CMPPROTO""".split()
    )
)
AUX.update(("NEWCLASS", "CONSTRUCT", "GETPRIVATEFIELD", "SETPRIVATEFIELD"))
_AD = _JUMP_D | {"LOADN", "LOADK", "GETIMPORT", "NEWCLOSURE", "DUPTABLE", "DUPCLOSURE"}
_KC = set("ADDK SUBK MULK DIVK MODK POWK IDIVK ANDK ORK".split())
_RR = set("ADD SUB MUL DIV MOD POW IDIV AND OR".split())


def name_of(code: int, revision: int) -> str:
    if 0 <= code < len(NAMES):
        n = NAMES[code]
        if revision < 3:
            old = {
                "FASTCALL3": "FORGLOOP_INEXT",
                "NATIVECALL": "FORGLOOP_NEXT",
                "SUBRK": "JUMPIFEQK",
                "DIVRK": "JUMPIFNOTEQK",
            }
            if n in old:
                return old[n]
        first = next(
            (
                v
                for last, v in (
                    (75, 1),
                    (76, 2),
                    (80, 3),
                    (82, 4),
                    (85, 9),
                    (86, 10),
                    (88, 11),
                    (89, 14),
                    (94, 100),
                )
                if code <= last
            ),
            15,
        )
        if n == "FASTCALL3":
            first = 6
        if n in {"SUBRK", "DIVRK"}:
            first = 5
        if revision >= first:
            return n
    return f"UNKNOWN_{code}"


@dataclass(frozen=True, slots=True)
class Op:
    pc: int
    word: int
    name: str
    aux: int | None = None
    revision: int | None = None

    @property
    def a(self) -> int:
        return (self.word >> 8) & 255

    @property
    def b(self) -> int:
        return (self.word >> 16) & 255

    @property
    def c(self) -> int:
        return self.word >> 24

    @property
    def d(self) -> int:
        return (self.word >> 16) - (65536 if self.word >> 31 else 0)

    @property
    def e(self) -> int:
        return (self.word >> 8) - (1 << 24 if self.word >> 31 else 0)

    @property
    def mode(self) -> str:
        if self.name.startswith("UNKNOWN_") or self.name == "AUX":
            return "raw"
        if self.name in ("JUMPX", "COVERAGE"):
            return "E"
        return "AD" if self.name in _AD else "ABC"

    @property
    def target(self) -> int | None:
        if self.name in _JUMP_D:
            return self.pc + 1 + self.d
        if self.name == "JUMPX":
            return self.pc + 1 + self.e
        if self.name.startswith(("FASTCALL", "FASTPCALL")) or self.name == "FINCONSTRUCT":
            return self.pc + 2 + self.c
        if self.name == "LOADB" and self.c:
            return self.pc + 1 + self.c
        return None

    @property
    def flow(self) -> str:
        if self.name == "RETURN":
            return "return"
        if self.target is None:
            return "next"
        if self.name in _UNCONDITIONAL or self.name == "LOADB":
            return "jump"
        return "branch"

    @property
    def operands(self) -> str:
        if self.mode == "raw":
            return f"0x{self.word:08x}"
        if self.mode == "AD":
            return f"{self.a} {self.d}"
        if self.mode == "E":
            return str(self.e)
        return f"{self.a} {self.b} {self.c}"

    def fallback(self, p: LuauPrototype) -> Op | None:
        """The CALL following the slow path supplies both arities and the output base."""
        if not self.name.startswith(("FASTCALL", "FASTPCALL")):
            return None
        pc = self.pc + 1 + self.c
        if pc >= len(p.code) or (p.code[pc] & 255) != NAMES.index("CALL"):
            raise ChunkError(f"pc {self.pc + 1}: missing Luau fallback CALL")
        return Op(pc, p.code[pc], "CALL", revision=self.revision)

    @property
    def iterator_result_count(self) -> int | None:
        """Generic loop result slots encoded in AUX or implicit in the older opcodes."""
        if self.name == "FORGLOOP":
            return (self.aux or 0) & 255
        if self.name in ("FORGLOOP_INEXT", "FORGLOOP_NEXT"):
            return 2
        return None

    def effects(self, p: LuauPrototype) -> Effects:
        n, a, b, c, d, aux = self.name, self.a, self.b, self.c, self.d, self.aux or 0
        reads: list[int] = []
        writes: list[int] = []
        constants: list[int] = []
        up: list[int] = []
        if n in {"LOADK", "DUPTABLE", "DUPCLOSURE", "GETIMPORT"}:
            constants.append(d)
        if n in _KEYS or n in ("LOADKX", "FASTCALL2K", "JUMPIFEQK", "JUMPIFNOTEQK"):
            constants.append(aux)
        if n in _UDATA:
            constants.append(aux & 65535)
        if n in ("JUMPXEQKN", "JUMPXEQKS"):
            constants.append(aux & 0xFFFFFF)
        if (n == "NEWCLASSMEMBER" and b == 0) or n == "NEWCLASS":
            constants.append(aux)
        if n == "GETIMPORT":
            constants.extend(import_indices(aux))
        if n in _KC:
            constants.append(c)
        if n in ("SUBRK", "DIVRK"):
            constants.append(b)
        if n in ("GETUPVAL", "SETUPVAL"):
            up.append(b)
        if n == "CAPTURE":
            if a in (0, 1):
                reads.append(b)
            elif a == 2:
                up.append(b)
        if n.startswith("LOAD") or n in (
            "GETIMPORT",
            "GETGLOBAL",
            "GETUPVAL",
            "NEWCLOSURE",
            "NEWTABLE",
            "DUPTABLE",
            "DUPCLOSURE",
        ):
            writes.append(a)
        elif n in {"MOVE", "NOT", "MINUS", "LENGTH", "GETTABLEKS", "GETTABLEN", "GETUDATAKS"} | _KC:
            reads.append(b)
            writes.append(a)
        elif n in ("SUBRK", "DIVRK"):
            reads.append(c)
            writes.append(a)
        elif n in _RR or n == "GETTABLE":
            reads.extend((b, c))
            writes.append(a)
        elif n == "SETTABLE":
            reads.extend((a, b, c))
        elif n in ("SETTABLEKS", "SETTABLEN", "SETUDATAKS"):
            reads.extend((a, b))
        elif n in ("SETGLOBAL", "SETUPVAL", "JUMPIF", "JUMPIFNOT", "CMPPROTO") or n in _JUMP_K:
            reads.append(a)
        elif n in _COMPARE:
            reads.extend((a, aux & 255))
        elif n in ("NAMECALL", "NAMECALLUDATA"):
            reads.append(b)
            writes.extend((a, a + 1))
        elif n in ("CALL", "CALLFB"):
            reads.extend(range(a, a + b if b else p.stack))
            writes.extend(range(a, a + c - 1 if c else p.stack))
        elif n == "RETURN":
            reads.extend(range(a, a + b - 1 if b else p.stack))
        elif n == "GETVARARGS":
            writes.extend(range(a, a + b - 1 if b else p.stack))
        elif n == "SETLIST":
            reads.append(a)
            reads.extend(range(b, b + c - 1 if c else p.stack))
        elif n == "CONCAT":
            reads.extend(range(b, c + 1))
            writes.append(a)
        elif n in ("FORNPREP", "FORNLOOP"):
            reads.extend(range(a, a + 3))
            if n == "FORNPREP":
                # Numeric conversion can replace the limit, step and index in place.
                writes.extend(range(a, a + 3))
            else:
                writes.append(a + 2)
        elif (count := self.iterator_result_count) is not None:
            reads.extend(range(a, a + 3))
            writes.extend(range(a + 2, a + 3 + count))
            # Revision 1 only has fast paths in the fixed two-result variants.
            # Later table traversal copies a value even for a key-only loop.
            if self.revision != 1 and count == 1 and a + 4 < p.stack:
                writes.append(a + 4)
        elif n.startswith("FORGPREP"):
            reads.extend(range(a, a + 3))
            if n == "FORGPREP":
                # A table or __iter can replace the generator, state and index.
                writes.extend(range(a, a + 3))
            else:
                # The specialized path keeps the table. Starting in revision 2
                # it also clears the generator to mark built-in iteration.
                if self.revision != 1:
                    writes.append(a)
                writes.append(a + 2)
        elif n in ("FASTCALL1", "FASTCALL2", "FASTCALL2K", "FASTCALL3"):
            reads.append(b)
            if n in ("FASTCALL2", "FASTCALL3"):
                reads.append(aux & 255)
            if n == "FASTCALL3":
                reads.append((aux >> 8) & 255)
        elif n in ("NEWCLASS", "CONSTRUCT"):
            if b != 255:
                reads.append(b)
            writes.append(a)
        elif n in ("GETPRIVATEFIELD", "SETPRIVATEFIELD"):
            reads.append(b)
            up.append(c)
            (writes if n == "GETPRIVATEFIELD" else reads).append(a)
        elif n == "FINCONSTRUCT":
            reads.append(a)
        elif n == "NEWCLASSMEMBER":
            reads.extend((a, c))
        if call := self.fallback(p):
            if n in ("FASTCALL", "FASTPCALL"):
                reads.extend(range(call.a + 1, call.a + call.b if call.b else p.stack))
            writes.extend(range(call.a, call.a + call.c - 1 if call.c else p.stack))
        return Effects(
            tuple(dict.fromkeys(reads)), tuple(writes), tuple(dict.fromkeys(constants)), tuple(up)
        )


def decode(p: LuauPrototype, revision: int) -> Iterator[Op]:
    pc = 0
    while pc < len(p.code):
        word = p.code[pc]
        name = name_of(word & 255, revision)
        if name in AUX:
            if pc + 1 >= len(p.code):
                raise ChunkError(f"pc {pc + 1}: missing Luau AUX word")
            yield Op(pc, word, name, p.code[pc + 1], revision)
            pc += 1
            yield Op(pc, p.code[pc], "AUX", revision=revision)
        else:
            yield Op(pc, word, name, revision=revision)
        pc += 1
