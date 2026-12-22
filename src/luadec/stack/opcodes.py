"""Historical stack instruction encodings. See docs/research.md for the references."""

from __future__ import annotations

# Each early program encodes its jump distances in *bytes*. The 2.4 compiler
# emits revision 0x23. Lua 3.0 retained 0x25 and added STOREMAP at the end.
EARLY = [
    *"PUSHNIL PUSH0 PUSH1 PUSH2 PUSHBYTE PUSHWORD PUSHFLOAT PUSHSTRING PUSHFUNCTION".split(),
    *(f"PUSHLOCAL{n}" for n in range(10)),
    "PUSHLOCAL",
    "PUSHGLOBAL",
    "PUSHINDEXED",
    "PUSHSELF",
    *(f"STORELOCAL{n}" for n in range(10)),
    *"""STORELOCAL STOREGLOBAL STOREINDEXED0 STOREINDEXED STORELIST0 STORELIST
    STORERECORD ADJUST0 ADJUST CREATEARRAY EQOP LTOP LEOP GTOP GEOP ADDOP SUBOP
    MULTOP DIVOP POWOP CONCOP MINUSOP NOTOP ONTJMP ONFJMP JMP UPJMP IFFJMP IFFUPJMP
    POP CALLFUNC RETCODE0 RETCODE SETLINE VARARGS STOREMAP""".split(),
]
EARLY_BYTE = set(
    "PUSHBYTE PUSHLOCAL STORELOCAL STOREINDEXED STORELIST0 ADJUST RETCODE VARARGS STOREMAP".split()
)
EARLY_WORD = set("PUSHWORD CREATEARRAY ONTJMP ONFJMP JMP UPJMP IFFJMP IFFUPJMP SETLINE".split())
EARLY_REFS = {"PUSHSTRING": b"S", "PUSHSELF": b"S", "PUSHGLOBAL": b"V", "STOREGLOBAL": b"V"}
RELATIVE = set("ONTJMP ONFJMP JMP UPJMP IFFJMP IFTUPJMP IFFUPJMP".split())


# 3.1 packs frequent small operands into the opcode. 3.2 removes those forms
# and places the wide variant before the short one.
def _forms(name: str, count: int, wide: bool = False) -> list[str]:
    return [name, *(f"{name}{i}" for i in range(count)), *([name + "W"] if wide else [])]


def _pair(group: str, *, wide_first: bool = False) -> list[str]:
    return [
        n + suffix for n in group.split() for suffix in (("W", "") if wide_first else ("", "W"))
    ]


_ARITH = "LTOP LEOP GTOP GEOP ADDOP SUBOP MULTOP DIVOP POWOP CONCOP MINUSOP NOTOP".split()
_BRANCH = "ONTJMP ONFJMP JMP IFFJMP IFTUPJMP IFFUPJMP CLOSURE"

V31 = [
    "ENDCODE",
    *_forms("PUSHNIL", 1),
    *_forms("PUSHNUMBER", 3, True),
    *_forms("PUSHCONSTANT", 8, True),
    *_forms("PUSHUPVALUE", 2),
    *_forms("PUSHLOCAL", 8),
    *_forms("GETGLOBAL", 8, True),
    "GETTABLE",
    *_forms("GETDOTTED", 8, True),
    *_forms("PUSHSELF", 8, True),
    *_forms("CREATEARRAY", 2, True),
    *_forms("SETLOCAL", 8),
    *_forms("SETGLOBAL", 8, True),
    "SETTABLE0",
    "SETTABLE",
    "SETLIST",
    "SETLIST0",
    "SETLISTW",
    "SETMAP",
    "SETMAP0",
    "EQOP",
    "NEQOP",
    *_ARITH,
    *_pair(_BRANCH),
    "CALLFUNC",
    "CALLFUNC0",
    "CALLFUNC1",
    "RETCODE",
    "SETLINE",
    "SETLINEW",
    "POP",
    "POP0",
    "POP1",
]
V32 = [
    "ENDCODE",
    "RETCODE",
    "CALL",
    "TAILCALL",
    "PUSHNIL",
    "POP",
    *_pair("PUSHNUMBER PUSHNUMBERNEG PUSHCONSTANT", wide_first=True),
    "PUSHUPVALUE",
    "PUSHLOCAL",
    "GETGLOBALW",
    "GETGLOBAL",
    "GETTABLE",
    *_pair("GETDOTTED PUSHSELF CREATEARRAY", wide_first=True),
    "SETLOCAL",
    "SETGLOBALW",
    "SETGLOBAL",
    "SETTABLEPOP",
    "SETTABLE",
    "SETLISTW",
    "SETLIST",
    "SETMAP",
    "NEQOP",
    "EQOP",
    *_ARITH,
    *_pair(_BRANCH + " SETLINE LONGARG", wide_first=True),
    "CHECKSTACK",
]
NO_ARGS = {"ENDCODE", "GETTABLE", "SETTABLEPOP", "SETTABLE0", "EQOP", "NEQOP", "NOP", *_ARITH}
TWO_ARGS = {"CALL", "TAILCALL", "CALLFUNC", "SETLIST", "CLOSURE"}
POOL3 = {"PUSHCONSTANT", "GETGLOBAL", "SETGLOBAL", "GETDOTTED", "PUSHSELF", "CLOSURE"}

V40 = """END RETURN CALL TAILCALL PUSHNIL POP PUSHINT PUSHSTRING PUSHNUM PUSHNEGNUM
PUSHUPVALUE GETLOCAL GETGLOBAL GETTABLE GETDOTTED GETINDEXED PUSHSELF CREATETABLE
SETLOCAL SETGLOBAL SETTABLE SETLIST SETMAP ADD ADDI SUB MULT DIV POW CONCAT MINUS NOT
JMPNE JMPEQ JMPLT JMPLE JMPGT JMPGE JMPT JMPF JMPONT JMPONF JMP PUSHNILJMP FORPREP
FORLOOP LFORPREP LFORLOOP CLOSURE""".split()
AB4 = {"CALL", "TAILCALL", "SETTABLE", "SETLIST", "CLOSURE"}
NONE4 = set("END GETTABLE ADD SUB MULT DIV POW MINUS NOT PUSHNILJMP".split())
STR4 = {"PUSHSTRING", "GETGLOBAL", "GETDOTTED", "PUSHSELF", "SETGLOBAL"}
NUM4 = {"PUSHNUM", "PUSHNEGNUM"}
