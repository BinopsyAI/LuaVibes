"""Canonical numeric operands in the notation used by each release's luac."""

from ..opcodes import Instruction
from ..opcodes.tables import TESTS, UNARY


def operands(i: Instruction) -> str:
    n, a, b, c, k = i.name, i.a, i.b, i.c, i.k
    if not i.known or i.mode == "raw":
        return f"0x{i.word:08x}"
    if i.version == "5.0":
        if i.mode == "ABC":
            return f"{a} {b} {c}"
        return f"{a} {i.sbx if i.mode == 'AsBx' else i.bx}"
    if i.mode == "Ax":
        return str(i.ax if i.modern else -1 - i.ax)
    if i.mode == "sJ":
        return str(i.sj)
    if i.mode == "AsBx":
        if n == "JMP" and i.version == "5.1":
            return str(i.sbx)
        return f"{a} {i.sbx}"
    if i.mode == "ABx":
        if n == "LOADKX":
            return str(a)
        bx = -1 - i.bx if not i.modern and n in ("LOADK", "GETGLOBAL", "SETGLOBAL") else i.bx
        return f"{a} {bx}"
    if n == "RETURN0":
        return ""
    if n in ("CLOSE", "TBC", "RETURN1", "VARARGPREP", "LOADFALSE", "LFALSESKIP", "LOADTRUE"):
        return str(a)
    if not i.modern:
        b, c = (255 - x if x >= 256 else x for x in (b, c))
        if n in ("RETURN", "VARARG"):
            return f"{a} {b}"
        if n in ("TFORLOOP", "TFORCALL") or (n == "TEST" and i.version != "5.1"):
            return f"{a} {c}"
    if n in UNARY or n in ("MOVE", "LOADNIL", "GETUPVAL", "SETUPVAL"):
        return f"{a} {b}"
    if not i.modern:
        return f"{a} {b} {c}"
    if n == "CONCAT":
        return f"{a} {b}"
    if n == "TFORCALL" or (n == "VARARG" and i.version == "5.4"):
        return f"{a} {c}"
    if n == "TEST":
        return f"{a} {k}"
    if n in TESTS:
        return f"{a} {i.sb if n.endswith('I') else b} {k}"
    if n in ("MMBINI", "MMBINK"):
        return f"{a} {i.sb if n == 'MMBINI' else b} {c} {k}"
    if n in ("ADDI", "SHRI", "SHLI"):
        return f"{a} {b} {i.sc}"
    with_flag = n in ("SELF", "SETTABLE", "SETTABUP", "SETI", "SETFIELD", "TAILCALL", "RETURN")
    if i.version == "5.5" and n in ("SETLIST", "NEWTABLE", "VARARG"):
        with_flag = True
    return f"{a} {b} {c}" + ("k" if k and with_flag else "")
