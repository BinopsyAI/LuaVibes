"""Translate LuaJIT dumps to the 5.1 register semantics used by LuaDec's IR.

The intermediate words are never written as a runnable chunk. Preserve the
native dump for disassembly and use a separate PC map for lifted statements.
"""

from __future__ import annotations

import math
import struct
from dataclasses import replace

from ..chunk.prototype import Chunk, Constant, Local, Prototype
from ..errors import ReconstructionError
from ..opcodes.tables import TABLES
from .opcodes import PRIMITIVES, Op, check, decode
from .reader import BITOPS, FR2, CData, Child, JitPrototype, Table

# These ordinals exist only in the internal lowered IR. Raw 5.1 retains
# its stock table and still reports unknown ordinals in this range.
_BITS = {
    "BNOT": "BNOT",
    "BAND": "BAND",
    "BOR": "BOR",
    "BXOR": "BXOR",
    "BSHL": "SHL",
    "BSHR": "SHR",
    "BSAR": "SAR",
}
_51 = TABLES["5.1"]
IR_TABLE = replace(
    _51,
    entries={
        **_51.entries,
        **{len(_51.entries) + i: (name, "ABC") for i, name in enumerate(_BITS.values())},
    },
)
ORD = {name: n for n, (name, _) in IR_TABLE.entries.items()}
CMP = {"ISLT": ("LT", 1), "ISGE": ("LT", 0), "ISLE": ("LE", 1), "ISGT": ("LE", 0)}


class Lowerer:
    def __init__(self, chunk: Chunk, p: JitPrototype):
        self.original = p
        self.chunk = chunk
        self.p = Prototype(
            p.source,
            p.line_defined,
            p.last_line,
            p.params,
            p.flags & 2,
            p.stack,
            upvalues=p.upvalues,
            call_gap=int(bool(chunk.header.dump_flags & FR2)),
        )
        self.indices: dict[tuple[type, object], int] = {}
        self.relocs: list[tuple[int, int]] = []
        self.pcmap: list[int] = []
        self.line = 0
        self.pc = 0
        self.temp = p.stack

    def fail(self, msg: str) -> None:
        raise ReconstructionError(f"LuaJIT pc {self.pc + 1}: {msg}")

    def emit(self, name: str, a: int = 0, b: int = 0, c: int = 0, *, bx: int | None = None) -> None:
        if not (0 <= a <= 255 and 0 <= b < 512 and 0 <= c < 512):
            self.fail(f"{name} operand exceeds normalized frame")
        if bx is None:
            bx = (b << 9) | c
        if not 0 <= bx < 1 << 18:
            self.fail("constant pool exceeds normalized index range")
        self.p.native_pcs.append(self.pc)
        self.p.code.append(ORD[name] | (a << 6) | (bx << 14))
        if self.original.lines:
            self.p.lines.append(self.line)

    def jump(self, name: str, dest: int | None, a: int = 0) -> None:
        if dest is None or not 0 <= dest < len(self.original.code):
            self.fail("jump target outside prototype")
            return
        self.relocs.append((len(self.p.code), dest))
        self.emit(name, a)

    def slot(self) -> int:
        slot = self.temp
        self.temp += 1
        if self.temp > 255:
            self.fail("no temporary slot left")
        self.p.stack = max(self.p.stack, self.temp)
        return slot

    def const(self, c: Constant) -> int:
        key = (type(c), struct.pack("<d", c) if isinstance(c, float) else c)
        if key not in self.indices:
            self.indices[key] = len(self.p.constants)
            self.p.constants.append(c)
        return self.indices[key]

    def rk(self, c: Constant) -> int:
        idx = self.const(c)
        if idx < 256:
            return 256 + idx
        tmp = self.slot()
        self.emit("LOADK", tmp, bx=idx)
        return tmp

    def value(self, i: Op) -> Constant:
        k = i.modes[2]
        if k == "str":
            item = self.original.objects[i.arg]
            if isinstance(item, bytes):
                return item
        if k == "pri":
            return PRIMITIVES[i.arg]
        if k == "num":
            return self.original.constants[i.arg]
        if k == "lit":
            return i.arg
        raise ReconstructionError(f"{i.name} has no scalar operand")

    def cdata(self, c: CData) -> str:
        value = c.bits[0] | (c.bits[1] << 32)
        if c.kind == "uint64":
            return f"{value}ULL"
        if c.kind == "int64":
            return f"{value - (1 << 64) if value >> 63 else value}LL"
        imag = struct.unpack("<d", struct.pack("<II", *c.bits[2:]))[0]
        if value or not math.isfinite(imag):
            self.fail("non-literal complex FFI constant")
        return f"{imag!r}i"

    def lower(self, i: Op) -> None:
        n, a, b, c, d = i.name, i.a, i.b, i.c, i.d
        if n in _BITS and self.chunk.header.dump_flags & BITOPS:
            if n == "BNOT":
                self.emit("BNOT", a, d)
            else:
                self.emit(_BITS[n], a, b, c)
        elif n in ("MOV", "NOT", "UNM", "LEN"):
            self.emit("MOVE" if n == "MOV" else n, a, d)
        elif n == "KNIL":
            self.emit("LOADNIL", a, d)
        elif n == "KSHORT":
            self.emit("LOADK", a, bx=self.const(d - 65536 if d >= 32768 else d))
        elif n in ("KPRI", "KSTR", "KNUM"):
            self.emit("LOADK", a, bx=self.const(self.value(i)))
        elif n == "KCDATA":
            item = self.original.objects[d]
            if not isinstance(item, CData):
                raise ReconstructionError("bad FFI operand")
            idx = len(self.p.constants)
            self.p.extended_literals[idx] = self.cdata(item)
            self.p.constants.append(None)
            self.emit("LOADK", a, bx=idx)
        elif n in ("TNEW", "TDUP"):
            if n == "TDUP":
                obj = self.original.objects[d]
                if not isinstance(obj, Table):
                    raise ReconstructionError("bad template operand")
                self.p.templates[len(self.p.code)] = list(obj.entries())
            self.emit("NEWTABLE", a)
        elif n == "TSETM":
            val = self.value(i)
            if not isinstance(val, (float, int)) or not 2**52 < val < 2**53:
                self.fail("invalid TSETM base")
                return
            self.p.list_offsets[len(self.p.code)] = int(val) - 2**52 - 1
            self.emit("SETLIST", a - 1, 0, 1)
        elif n.startswith(("TGET", "TSET")) and n[-1] != "R":
            key = c if n[-1] == "V" else self.rk(self.value(i))
            if n.startswith("TGET"):
                self.emit("GETTABLE", a, b, key)
            else:
                self.emit("SETTABLE", b, key, a)
        elif n in ("GGET", "GSET"):
            self.emit("GETGLOBAL" if n == "GGET" else "SETGLOBAL", a, bx=self.const(self.value(i)))
        elif n == "UGET":
            self.emit("GETUPVAL", a, d)
        elif n.startswith("USET"):
            if n != "USETV":
                d = self.slot()
                self.emit("LOADK", d, bx=self.const(self.value(i)))
            self.emit("SETUPVAL", d, a)
        elif n == "FNEW":
            child = self.original.objects[d]
            if not isinstance(child, Child):
                raise ReconstructionError("bad closure operand")
            self.emit("CLOSURE", a, bx=child.index)
            for uv in self.p.children[child.index].upvalues:
                self.emit("MOVE" if uv.instack else "GETUPVAL", 0, uv.index or 0)
        elif n == "UCLO":
            # A return or tail call closes the frame itself. Keeping a
            # separate CLOSE here can split an open result list from RETM.
            terminal = i.target is not None and self.code[i.target].name in (
                "RET",
                "RET0",
                "RET1",
                "RETM",
                "CALLT",
                "CALLMT",
            )
            if not terminal:
                self.emit("CLOSE", a)
            if i.target != i.pc + 1:
                self.jump("JMP", i.target)
        elif n in ("CALL", "CALLM", "CALLMT", "CALLT"):
            self.emit(
                "TAILCALL" if n.endswith("T") else "CALL",
                a,
                0 if "M" in n else i.arg,
                0 if n.endswith("T") else b,
            )
        elif n == "VARG":
            self.emit("VARARG", a, b)
        elif n in ("RET", "RET0", "RET1", "RETM"):
            self.emit("RETURN", a, {"RET0": 1, "RET1": 2, "RETM": 0}.get(n, d))
        elif n in ("LOOP", "ILOOP"):
            # A trace hotness marker. Its jump field describes the region, not a transfer.
            return
        elif n in ("JMP", "ISNEXT", "ITERL", "IITERL"):
            self.jump("JMP", i.target)
        elif n in ("ITERC", "ITERN"):
            self.emit("TFORLOOP", a - 3, 0, b - 1)
        elif n in ("FORI", "JFORI"):
            self.jump("FORPREP", i.target - 1 if i.target is not None else None, a)
        elif n in ("FORL", "IFORL"):
            self.jump("FORLOOP", i.target, a)
        elif n in ("IST", "ISF"):
            self.emit("TEST", d, 0, int(n == "IST"))
        elif n in ("ISTC", "ISFC"):
            self.emit("TESTSET", a, d, int(n == "ISTC"))
        elif n in CMP:
            op, positive = CMP[n]
            self.emit(op, positive, a, d)
        elif n.startswith(("ISEQ", "ISNE")):
            right = d if n[-1] == "V" else self.rk(self.value(i))
            self.emit("EQ", int(n.startswith("ISEQ")), a, right)
        elif n in ("CAT", "POW"):
            self.emit("CONCAT" if n == "CAT" else n, a, b, c)
        elif n.endswith(("VN", "NV", "VV")):
            val = c if n.endswith("VV") else self.rk(self.value(i))
            left, right = (val, b) if n.endswith("NV") else (b, val)
            self.emit(n[:3], a, left, right)
        else:
            self.fail(f"unsupported instruction {n}")

    def run(self) -> Prototype:
        p = self.p
        for child in self.original.children:
            if not isinstance(child, JitPrototype):
                raise ReconstructionError("invalid child prototype")
            p.children.append(Lowerer(self.chunk, child).run())
        self.code = list(decode(self.original, self.chunk.version))
        # LuaJIT can discover captures after compiling an early return.
        # Its writer replaces that return with UCLO and appends a copy at
        # the end. Reconnect this copy to its producer, including open calls.
        terminal = {"RET", "RET0", "RET1", "RETM", "CALLT", "CALLMT"}
        first_child = next((i.pc for i in self.code if i.name == "FNEW"), len(self.code))
        branches = {i.target for i in self.code if i.name != "UCLO"}
        fixups = {}
        for ins in self.code[:first_child]:
            target = ins.target
            if (
                ins.name == "UCLO"
                and ins.a == 0
                and target is not None
                and first_child < target < len(self.code)
                and target not in branches
                and self.code[target].name in terminal
                and self.code[target - 1].name in terminal
            ):
                fixups[ins.pc] = target
        p.native_copies = fixups.copy()
        copies = set(fixups.values())
        for i in self.code:
            self.pc = i.pc
            check(self.original, i)
            self.temp = self.original.stack
            self.pcmap.append(len(p.code))
            self.line = self.original.lines[i.pc] if self.original.lines else 0
            if i.pc in fixups:
                self.lower(replace(self.code[fixups[i.pc]], pc=i.pc))
            elif i.pc not in copies:
                self.lower(i)
        self.pcmap.append(len(p.code))
        for pc, target in self.relocs:
            bx = self.pcmap[target] - pc - 1 + 131071
            if not 0 <= bx < 1 << 18:
                self.fail("branch exceeds normalized range")
            p.code[pc] |= bx << 14
        for v in self.original.locals:
            p.locals.append(Local(v.name, self.pcmap[v.start], self.pcmap[v.end]))
        return p


def lower(chunk: Chunk) -> Chunk:
    if not isinstance(chunk.main, JitPrototype):
        raise ReconstructionError("expected a LuaJIT chunk")
    proto = Lowerer(chunk, chunk.main).run()
    return Chunk(
        replace(chunk.header, version="5.1", variant="normalized"),
        proto,
        chunk.offset,
        chunk.length,
    )
