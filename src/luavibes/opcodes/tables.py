"""PUC Lua instruction sets. The order in each tuple is the wire ordinal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..chunk.header import version_name
from ..errors import LuaError

NAMES = {
    "5.0": """MOVE LOADK LOADBOOL LOADNIL GETUPVAL GETGLOBAL GETTABLE SETGLOBAL SETUPVAL
        SETTABLE NEWTABLE SELF ADD SUB MUL DIV POW UNM NOT CONCAT JMP EQ LT LE TEST
        CALL TAILCALL RETURN FORLOOP TFORLOOP TFORPREP SETLIST SETLISTO CLOSE CLOSURE""".split(),
    "5.1": """MOVE LOADK LOADBOOL LOADNIL GETUPVAL GETGLOBAL GETTABLE SETGLOBAL SETUPVAL
        SETTABLE NEWTABLE SELF ADD SUB MUL DIV MOD POW UNM NOT LEN CONCAT JMP EQ LT LE
        TEST TESTSET CALL TAILCALL RETURN FORLOOP FORPREP TFORLOOP SETLIST CLOSE CLOSURE
        VARARG""".split(),
    "5.2": """MOVE LOADK LOADKX LOADBOOL LOADNIL GETUPVAL GETTABUP GETTABLE SETTABUP
        SETUPVAL SETTABLE NEWTABLE SELF ADD SUB MUL DIV MOD POW UNM NOT LEN CONCAT JMP
        EQ LT LE TEST TESTSET CALL TAILCALL RETURN FORLOOP FORPREP TFORCALL TFORLOOP
        SETLIST CLOSURE VARARG EXTRAARG""".split(),
    "5.3": """MOVE LOADK LOADKX LOADBOOL LOADNIL GETUPVAL GETTABUP GETTABLE SETTABUP
        SETUPVAL SETTABLE NEWTABLE SELF ADD SUB MUL MOD POW DIV IDIV BAND BOR BXOR SHL
        SHR UNM BNOT NOT LEN CONCAT JMP EQ LT LE TEST TESTSET CALL TAILCALL RETURN
        FORLOOP FORPREP TFORCALL TFORLOOP SETLIST CLOSURE VARARG EXTRAARG""".split(),
}
for _version in ("5.4", "5.5"):
    _shifts = "SHRI SHLI" if _version == "5.4" else "SHLI SHRI"
    _extra = "" if _version == "5.4" else "GETVARG ERRNNIL"
    NAMES[_version] = f"""MOVE LOADI LOADF LOADK LOADKX LOADFALSE LFALSESKIP LOADTRUE
        LOADNIL GETUPVAL SETUPVAL GETTABUP GETTABLE GETI GETFIELD SETTABUP SETTABLE
        SETI SETFIELD NEWTABLE SELF ADDI ADDK SUBK MULK MODK POWK DIVK IDIVK BANDK
        BORK BXORK {_shifts} ADD SUB MUL MOD POW DIV IDIV BAND BOR BXOR SHL SHR MMBIN
        MMBINI MMBINK UNM BNOT NOT LEN CONCAT CLOSE TBC JMP EQ LT LE EQK EQI LTI LEI
        GTI GEI TEST TESTSET CALL TAILCALL RETURN RETURN0 RETURN1 FORLOOP FORPREP
        TFORPREP TFORCALL TFORLOOP SETLIST CLOSURE VARARG {_extra} VARARGPREP EXTRAARG""".split()

BINARY = dict(
    zip(
        "ADD SUB MUL MOD POW DIV IDIV BAND BOR BXOR SHL SHR SAR".split(),
        "+ - * % ^ / // & | ~ << >> ~>>".split(),
        strict=True,
    )
)
# AND/OR are used only by the internal Luau register form.
BINARY.update(AND="and", OR="or")
UNARY = {"NOT": "not ", "BNOT": "~", "UNM": "-", "LEN": "#"}
COMPARE = {"EQ": "==", "LT": "<", "LE": "<=", "GT": ">", "GE": ">="}
# Historical comparisons produce a value, including the actual result
# of a 3.x tag method. These names exist only in normalized stack IR.
STACK_COMPARE = {"VALUE" + name: op for name, op in COMPARE.items()}
STACK_COMPARE["VALUENE"] = "~="
TESTS = frozenset("EQ LT LE EQK EQI LTI LEI GTI GEI TEST TESTSET".split())
RETURNS = frozenset(("RETURN0", "RETURN1", "RETURN", "TAILCALL"))
MM = frozenset(("MMBIN", "MMBINI", "MMBINK"))
LOOPS = frozenset(("FORLOOP", "FORPREP", "TFORLOOP", "TFORPREP"))
FORMATS = ("ABC", "vABC", "ABx", "AsBx", "Ax", "sJ")


def mode(version: str, name: str) -> str:
    if name == "JMP":
        return "sJ" if version >= "5.4" else "AsBx"
    if version == "5.0" and name in ("SETLIST", "SETLISTO"):
        return "ABx"
    if name in LOOPS and not (name == "TFORLOOP" and version <= "5.1"):
        return "ABx" if version >= "5.4" else "AsBx"
    if name in ("LOADI", "LOADF"):
        return "AsBx"
    if name in ("LOADK", "LOADKX", "GETGLOBAL", "SETGLOBAL", "CLOSURE", "ERRNNIL"):
        return "ABx"
    if name == "EXTRAARG":
        return "Ax"
    if version == "5.5" and name in ("NEWTABLE", "SETLIST"):
        return "vABC"
    return "ABC"


@dataclass(frozen=True)
class OpcodeTable:
    version: str
    entries: dict[int, tuple[str, str]]
    opbits: int
    abits: int
    bbits: int
    cbits: int
    has_k: bool

    @classmethod
    def standard(cls, version: str) -> OpcodeTable:
        if version not in NAMES:
            raise LuaError(f"unsupported register opcode version {version}")
        entries = {i: (name, mode(version, name)) for i, name in enumerate(NAMES[version])}
        layout = (7, 8, 8, 8, True) if version >= "5.4" else (6, 8, 9, 9, False)
        return cls(version, entries, *layout)

    @classmethod
    def read(cls, path: str | Path) -> OpcodeTable:
        """Read Pascal-style directives followed by ordinal, mnemonic, format."""
        return cls.from_text(Path(path).read_text(encoding="utf-8-sig"), str(path))

    @classmethod
    def from_text(cls, text: str, path: str = "<opcode table>") -> OpcodeTable:
        config: dict[str, str] = {}
        entries: dict[int, tuple[str, str]] = {}
        formats = {f.upper(): f for f in FORMATS}
        for line_no, line in enumerate(text.splitlines(), 1):
            words = line.partition("#")[0].upper().split()
            if not words:
                continue
            if len(words) == 2 and words[0] in (
                "VERSION",
                "OPBITS",
                "ABITS",
                "BBITS",
                "CBITS",
                "HASKFLAG",
            ):
                config[words[0]] = words[1]
            elif len(words) == 3 and words[0].isdigit() and words[2] in formats:
                index = int(words[0])
                if index in entries:
                    raise LuaError(f"{path}:{line_no}: duplicate opcode {index}")
                entries[index] = (words[1].removeprefix("OP_"), formats[words[2]])
            else:
                raise LuaError(f"{path}:{line_no}: invalid opcode table entry")
        version = version_name(config.get("VERSION", ""))
        base = cls.standard(version)
        bits = [
            int(config.get(k, getattr(base, k.lower())))
            for k in ("OPBITS", "ABITS", "BBITS", "CBITS")
        ]
        flag = config.get("HASKFLAG", str(base.has_k).upper())
        if flag not in ("TRUE", "FALSE", "0", "1"):
            raise LuaError("invalid HASKFLAG")
        has_k = flag in ("TRUE", "1")
        if (
            min(bits) < 1
            or max(bits) > 10
            or sum(bits) + has_k != 32
            or (version == "5.0" and has_k)
            or not entries
            or max(entries) >= 1 << bits[0]
        ):
            raise LuaError("invalid instruction layout or opcode ordinal")
        op, a, b, c = bits
        return cls(version, entries, op, a, b, c, has_k)


TABLES = {version: OpcodeTable.standard(version) for version in NAMES}
